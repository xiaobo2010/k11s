from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import stat
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

from app.config import Settings
from app.db import ApiKeyRecord, ContainerRecord, Database, SsoUserRecord, _UNSET, parse_iso
from app.errors import GatewayError
from app.gpu import GpuArbiter, GpuLease, compute_effective_timeout
from app.host import parse_proc_meminfo
from app.models import (
    CONTAINER_ACTIVE_RESOURCE_STATES,
    ContainerBatchItemResult,
    ContainerBatchRequest,
    ContainerBatchResponse,
    ContainerCreateRequest,
    ContainerErrorOut,
    ContainerImageOut,
    ContainerLogsOut,
    ContainerPatchRequest,
)
from app.security import safe_resolve_under, safe_rmtree_no_follow, write_secret_file

logger = logging.getLogger("gpu_gateway")

_PULL_POLICY_FLAG_MAP = {
    "never": "never",
    "if-not-present": "missing",
    "always": "always",
}


def is_image_allowed(image: str, allowlist: tuple[str, ...]) -> bool:
    if not allowlist:
        return False
    for pattern in allowlist:
        if pattern.endswith("*"):
            prefix = pattern[:-1]
            if image.startswith(prefix):
                return True
        elif image == pattern:
            return True
    return False


def measure_directory_bytes_no_follow(root: Path) -> int:
    """Recursively measure regular file bytes under root via lstat without following symlinks."""
    if not root.exists() and not root.is_symlink():
        return 0
    if root.is_symlink():
        raise GatewayError(403, "forbidden", "拒绝访问符号链接卷目录")

    total = 0
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        for name in filenames:
            p = dp / name
            try:
                st = os.lstat(p)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(st.st_mode):
                total += st.st_size
    return total


def default_host_capacity_provider() -> dict[str, Any] | None:
    try:
        cores = os.cpu_count()
        meminfo_text = Path("/proc/meminfo").read_text(encoding="utf-8")
        mem = parse_proc_meminfo(meminfo_text)
        if cores is None or cores <= 0 or mem is None:
            return None
        total_mib = int(mem.get("total_mib", 0))
        if total_mib <= 0:
            return None
        return {"cpu_cores": float(cores), "memory_mib": total_mib}
    except Exception:
        return None


@dataclass(frozen=True)
class ContainerVolumeMount:
    host_dir: Path
    mount_path: str
    read_only: bool = False


@dataclass(frozen=True)
class ContainerRunSpec:
    container_id: str
    key_id: str
    container_name: str
    image: str
    command: list[str]
    args: list[str]
    working_dir: str | None
    volumes: list[ContainerVolumeMount]
    env_file: Path | None
    cpu_cores: float
    memory_mib: int
    gpu_mode: str
    pids_limit: int
    shm_size_mib: int
    network_mode: str
    pull_policy: str
    ports: list[int] = field(default_factory=list)
    run_user: str = ""


@dataclass(frozen=True)
class ManagedDockerContainer:
    id: str
    name: str
    state: str
    exit_code: int | None = None
    labels: dict[str, str] = field(default_factory=dict)


class ContainerRuntime(Protocol):
    async def run_detached(self, spec: ContainerRunSpec) -> str: ...

    async def stop(self, container_name: str, *, timeout: int = 10) -> None: ...

    async def remove(self, container_name: str, *, force: bool = True) -> None: ...

    async def list_managed(self) -> list[ManagedDockerContainer]: ...

    async def ensure_network(self, network_name: str) -> None: ...

    async def published_ports(self, container_name: str, container_ports: list[int]) -> dict[int, int]: ...

    async def logs(self, container_name: str, *, tail: int = 200, timestamps: bool = False) -> str: ...

    async def list_images(self) -> list[dict[str, str]]: ...

    async def pull_image(self, image: str) -> None: ...


class DockerRuntime:
    def __init__(self, docker_bin: str = "docker", *, cmd_timeout_seconds: float = 30.0) -> None:
        self.docker_bin = docker_bin
        self.cmd_timeout_seconds = cmd_timeout_seconds

    def build_run_args(self, spec: ContainerRunSpec) -> list[str]:
        pull_flag = _PULL_POLICY_FLAG_MAP.get(spec.pull_policy, "never")
        argv: list[str] = [
            self.docker_bin,
            "run",
            "-d",
            "--name",
            spec.container_name,
            "--label",
            "managed_by=gpu-gateway",
            "--label",
            f"gw_container_id={spec.container_id}",
            "--label",
            f"gw_key_id={spec.key_id}",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--network",
            spec.network_mode,
            "--cpus",
            f"{spec.cpu_cores:g}",
            "--memory",
            f"{spec.memory_mib}m",
            "--memory-swap",
            f"{spec.memory_mib}m",
            "--pids-limit",
            str(spec.pids_limit),
            "--shm-size",
            f"{spec.shm_size_mib}m",
            "--log-driver",
            "json-file",
            "--log-opt",
            "max-size=10m",
            "--log-opt",
            "max-file=3",
            f"--pull={pull_flag}",
        ]
        if spec.gpu_mode in ("exclusive", "shared"):
            argv.extend(["--gpus", "all"])
        for port in spec.ports:
            argv.extend(["--publish", f"127.0.0.1::{int(port)}/tcp"])
        if spec.run_user:
            argv.extend(["--user", spec.run_user])
        if spec.working_dir:
            argv.extend(["-w", spec.working_dir])
        for vol in spec.volumes:
            mount_spec = (
                f"{vol.host_dir}:{vol.mount_path}:ro"
                if vol.read_only
                else f"{vol.host_dir}:{vol.mount_path}"
            )
            argv.extend(["-v", mount_spec])
        if spec.env_file is not None:
            argv.extend(["--env-file", str(spec.env_file)])
        argv.append(spec.image)
        argv.extend(spec.command)
        argv.extend(spec.args)
        return argv

    async def _exec(self, argv: list[str], *, timeout: float | None = None) -> tuple[int, str, str]:
        effective_timeout = timeout if timeout is not None else self.cmd_timeout_seconds
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            logger.warning("Docker command launch failed (%s): %s", argv[0], type(exc).__name__)
            raise GatewayError(502, "container_runtime_error", "容器运行时不可用") from exc

        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=effective_timeout)
        except asyncio.TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise GatewayError(502, "container_runtime_error", "容器运行时操作超时") from exc

        return (
            proc.returncode or 0,
            stdout_b.decode("utf-8", errors="replace").strip(),
            stderr_b.decode("utf-8", errors="replace").strip(),
        )

    async def run_detached(self, spec: ContainerRunSpec) -> str:
        argv = self.build_run_args(spec)
        pull_timeout = max(self.cmd_timeout_seconds, 180.0) if spec.pull_policy != "never" else self.cmd_timeout_seconds
        rc, stdout, stderr = await self._exec(argv, timeout=pull_timeout)
        if rc != 0:
            logger.warning("docker run failed for %s (rc=%s)", spec.container_id, rc)
            raise GatewayError(502, "container_runtime_error", _sanitize_docker_error("容器启动失败", stderr))
        return stdout.splitlines()[0].strip() if stdout else spec.container_name

    async def stop(self, container_name: str, *, timeout: int = 10) -> None:
        rc, _, stderr = await self._exec(
            [self.docker_bin, "stop", "-t", str(timeout), container_name],
            timeout=max(self.cmd_timeout_seconds, float(timeout) + 15.0),
        )
        if rc != 0 and "no such container" not in stderr.lower():
            logger.warning("docker stop failed for %s (rc=%s)", container_name, rc)
            raise GatewayError(502, "container_runtime_error", _sanitize_docker_error("容器停止失败", stderr))

    async def remove(self, container_name: str, *, force: bool = True) -> None:
        argv = [self.docker_bin, "rm"]
        if force:
            argv.append("-f")
        argv.append(container_name)
        rc, _, stderr = await self._exec(argv)
        if rc != 0 and "no such container" not in stderr.lower():
            logger.warning("docker rm failed for %s (rc=%s)", container_name, rc)
            raise GatewayError(502, "container_runtime_error", _sanitize_docker_error("容器清理失败", stderr))

    async def list_managed(self) -> list[ManagedDockerContainer]:
        rc, stdout, stderr = await self._exec(
            [
                self.docker_bin,
                "ps",
                "-a",
                "--filter",
                "label=managed_by=gpu-gateway",
                "--format",
                '{{.ID}}\t{{.Names}}\t{{.State}}\t{{.Label "gw_container_id"}}\t{{.Label "gw_key_id"}}',
            ]
        )
        if rc != 0:
            logger.warning("docker ps failed (rc=%s)", rc)
            raise GatewayError(502, "container_runtime_error", _sanitize_docker_error("查询容器列表失败", stderr))
        results: list[ManagedDockerContainer] = []
        for raw_line in stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split("\t")
            cid = parts[0] if len(parts) > 0 else ""
            cname = parts[1] if len(parts) > 1 else ""
            cstate = (parts[2] if len(parts) > 2 else "").lower()
            gw_cid = parts[3] if len(parts) > 3 else ""
            gw_kid = parts[4] if len(parts) > 4 else ""
            labels: dict[str, str] = {"managed_by": "gpu-gateway"}
            if gw_cid:
                labels["gw_container_id"] = gw_cid
            if gw_kid:
                labels["gw_key_id"] = gw_kid
            results.append(ManagedDockerContainer(id=cid, name=cname, state=cstate, labels=labels))
        return results

    async def ensure_network(self, network_name: str) -> None:
        rc, _, _ = await self._exec([self.docker_bin, "network", "inspect", network_name])
        if rc == 0:
            return
        rc2, _, stderr2 = await self._exec(
            [
                self.docker_bin,
                "network",
                "create",
                "--driver",
                "bridge",
                "--opt",
                "com.docker.network.bridge.enable_icc=false",
                network_name,
            ]
        )
        if rc2 != 0 and "already exists" not in stderr2.lower():
            logger.warning("docker network create failed for %s (rc=%s)", network_name, rc2)
            raise GatewayError(
                502,
                "container_runtime_error",
                _sanitize_docker_error("创建容器端口网络失败", stderr2),
            )

    async def published_ports(self, container_name: str, container_ports: list[int]) -> dict[int, int]:
        mapping: dict[int, int] = {}
        for port in container_ports:
            rc, stdout, _ = await self._exec(
                [self.docker_bin, "port", container_name, f"{int(port)}/tcp"]
            )
            if rc != 0 or not stdout:
                continue
            for raw_line in stdout.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                host, sep, port_str = line.rpartition(":")
                if not sep or host not in ("127.0.0.1", "localhost"):
                    continue
                try:
                    mapping[int(port)] = int(port_str)
                    break
                except ValueError:
                    continue
        return mapping

    async def logs(self, container_name: str, *, tail: int = 200, timestamps: bool = False) -> str:
        argv = [self.docker_bin, "logs", "--tail", str(int(tail))]
        if timestamps:
            argv.append("--timestamps")
        argv.append(container_name)
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except OSError as exc:
            logger.warning("Docker logs command launch failed (%s): %s", argv[0], type(exc).__name__)
            raise GatewayError(502, "container_runtime_error", "容器运行时不可用") from exc

        try:
            out_b, _ = await asyncio.wait_for(proc.communicate(), timeout=self.cmd_timeout_seconds)
        except asyncio.TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise GatewayError(502, "container_runtime_error", "获取容器日志超时") from exc

        text = out_b.decode("utf-8", errors="replace")
        if (proc.returncode or 0) != 0:
            logger.warning("docker logs failed for %s (rc=%s)", container_name, proc.returncode)
            raise GatewayError(
                502,
                "container_runtime_error",
                _sanitize_docker_error("获取容器日志失败", text),
            )
        return text

    async def list_images(self) -> list[dict[str, str]]:
        rc, stdout, stderr = await self._exec(
            [self.docker_bin, "images", "--format", "{{.Repository}}:{{.Tag}}\t{{.ID}}\t{{.Size}}"]
        )
        if rc != 0:
            logger.warning("docker images failed (rc=%s)", rc)
            raise GatewayError(
                502,
                "container_runtime_error",
                _sanitize_docker_error("查询镜像列表失败", stderr),
            )
        items: list[dict[str, str]] = []
        for raw_line in stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split("\t")
            repo_tag = parts[0].strip() if len(parts) > 0 else ""
            if not repo_tag or repo_tag == "<none>:<none>" or repo_tag.startswith("<none>:"):
                continue
            items.append(
                {
                    "image": repo_tag,
                    "id": parts[1].strip() if len(parts) > 1 else "",
                    "size": parts[2].strip() if len(parts) > 2 else "",
                }
            )
        return items

    async def pull_image(self, image: str) -> None:
        rc, _, stderr = await self._exec(
            [self.docker_bin, "pull", image],
            timeout=600.0,
        )
        if rc != 0:
            logger.warning("docker pull failed for %s (rc=%s)", image, rc)
            raise GatewayError(
                502,
                "container_runtime_error",
                _sanitize_docker_error("拉取镜像失败", stderr),
            )


_DOCKER_ERR_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_DOCKER_ERR_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/@\s]+@")
_DOCKER_ERR_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(?:[A-Za-z0-9_\-]{32,}|eyJ[A-Za-z0-9_\-.]{20,})")


def _sanitize_docker_error(prefix: str, stderr: str) -> str:
    if not stderr:
        return prefix
    first_line = _DOCKER_ERR_CTRL_RE.sub(" ", stderr.splitlines()[0]).strip()
    first_line = re.sub(r"\s+", " ", first_line)
    first_line = _DOCKER_ERR_CRED_RE.sub(r"\1***@", first_line)
    first_line = _DOCKER_ERR_TOKEN_RE.sub("[redacted]", first_line)
    if len(first_line) > 160:
        first_line = first_line[:160] + "..."
    return f"{prefix}: {first_line}"


class ContainerManager:
    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        arbiter: GpuArbiter,
        runtime: ContainerRuntime | None = None,
        host_capacity_provider: Callable[[], dict[str, Any] | None] | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.arbiter = arbiter
        self.runtime: ContainerRuntime = runtime or DockerRuntime(settings.container_docker_bin)
        self.host_capacity_provider = host_capacity_provider or default_host_capacity_provider
        self.now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._op_lock = asyncio.Lock()
        self._leases: dict[str, GpuLease] = {}
        self._lease_started_wall: dict[str, datetime] = {}
        self._reconcile_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._startup_reconcile_failed = False

    async def start(self) -> None:
        if not self.settings.container_enabled:
            return
        self.settings.container_volumes_dir.mkdir(parents=True, exist_ok=True)
        self.settings.container_runtime_dir.mkdir(parents=True, exist_ok=True)
        self._stop_event.clear()
        self._startup_reconcile_failed = False
        try:
            await self.reconcile_startup()
        except Exception as exc:
            self._startup_reconcile_failed = True
            logger.warning("容器启动对账失败，将在后台重试对账并暂停新的 GPU 容器启动: %s", exc)
        if self._reconcile_task is None:
            self._reconcile_task = asyncio.create_task(self._reconcile_loop(), name="container-reconcile-loop")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._reconcile_task is not None:
            self._reconcile_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reconcile_task
            self._reconcile_task = None

    async def _reconcile_loop(self) -> None:
        while not self._stop_event.is_set():
            interval = (
                1.0
                if self._startup_reconcile_failed
                else self.settings.container_reconcile_interval_seconds
            )
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass
            if self._stop_event.is_set():
                break
            try:
                await self.reconcile_once()
            except Exception:
                logger.exception("容器后台对账异常")

    def _ensure_enabled(self) -> None:
        if not self.settings.container_enabled:
            raise GatewayError(503, "containers_disabled", "容器托管功能未启用")

    def _validate_image(self, image: str) -> None:
        if not is_image_allowed(image, self.settings.container_image_allowlist):
            raise GatewayError(400, "image_not_allowed", f"镜像不在允许白名单内: {image}")

    def _validate_ports(self, ports: list[Any]) -> None:
        if ports and not self.settings.container_ports_enabled:
            raise GatewayError(503, "ports_disabled", "容器端口发布功能未启用")

    def _validate_gpu_config(self, gpu_mode: str, vram_budget_mib: int | None) -> None:
        if gpu_mode == "shared":
            if not self.settings.container_shared_gpu_enabled:
                raise GatewayError(503, "shared_gpu_disabled", "共享 GPU 模式未启用")
            if vram_budget_mib is None or vram_budget_mib < 256:
                raise GatewayError(422, "validation_error", "shared 模式必须提供 vram_budget_mib（>= 256）")
            if vram_budget_mib > self.settings.container_shared_vram_budget_mib:
                raise GatewayError(
                    422,
                    "validation_error",
                    f"vram_budget_mib 不能超过共享 GPU 总预算 {self.settings.container_shared_vram_budget_mib}",
                )

    def _validate_max_runtime(self, requested: int | None) -> int:
        val = self.settings.container_default_max_runtime_seconds if requested is None else requested
        if val > self.settings.container_max_runtime_seconds:
            raise GatewayError(
                422,
                "validation_error",
                f"max_runtime_seconds 不能超过系统上限 {self.settings.container_max_runtime_seconds}",
            )
        return val

    def _container_limits(self, key: ApiKeyRecord) -> dict[str, Any]:
        return {
            "container_max_running": (
                key.container_max_running
                if key.container_max_running is not None
                else self.settings.container_max_running_per_key
            ),
            "container_max_total": (
                key.container_max_total
                if key.container_max_total is not None
                else self.settings.container_default_max_total_per_key
            ),
            "container_max_cpu_cores": (
                key.container_max_cpu_cores
                if key.container_max_cpu_cores is not None
                else self.settings.container_default_cpu_cores_per_key
            ),
            "container_max_memory_mib": (
                key.container_max_memory_mib
                if key.container_max_memory_mib is not None
                else self.settings.container_default_memory_mib_per_key
            ),
        }

    def _profile_defaults(self, profile: str) -> tuple[int, int]:
        if profile == "production":
            return (
                self.settings.container_production_idle_sleep_seconds,
                self.settings.container_production_destroy_after_seconds,
            )
        return (
            self.settings.container_test_idle_sleep_seconds,
            self.settings.container_test_destroy_after_seconds,
        )

    def _resolve_lifecycle_policy(
        self,
        *,
        profile: str,
        persistent: bool | None,
        auto_sleep_seconds: int | None,
        destroy_after_seconds: int | None,
    ) -> tuple[bool, int, int]:
        default_sleep, default_destroy = self._profile_defaults(profile)
        resolved_persistent = (profile == "production") if persistent is None else bool(persistent)
        resolved_sleep = default_sleep if auto_sleep_seconds is None else int(auto_sleep_seconds)
        resolved_destroy = default_destroy if destroy_after_seconds is None else int(destroy_after_seconds)
        if resolved_persistent:
            resolved_destroy = 0
        return resolved_persistent, resolved_sleep, resolved_destroy

    def get_quota_summary(self, key: ApiKeyRecord) -> dict[str, Any]:
        limits = self._container_limits(key)
        usage = self.db.get_container_quota_usage(key.id)
        return {
            "key_id": key.id,
            "limits": {
                **limits,
                "gpu_seconds_limit": key.gpu_seconds_limit,
            },
            "usage": {
                **usage,
                "gpu_seconds_used": key.gpu_seconds_used,
                "gpu_seconds_remaining": key.remaining_gpu_seconds(),
            },
        }

    def _audit(
        self,
        *,
        actor_type: str,
        actor_id: str,
        action: str,
        target_id: str,
        result: str,
        detail: dict[str, Any] | None = None,
    ) -> None:
        self.db.record_audit_event(
            actor_type=actor_type,
            actor_id=actor_id,
            action=action,
            target_type="container",
            target_id=target_id,
            result=result,
            detail=detail,
            now=self.now_fn(),
        )

    def ensure_access(
        self,
        container_id: str,
        key: ApiKeyRecord,
        *,
        action: str = "container.access",
    ) -> ContainerRecord:
        rec = self.db.get_container(container_id)
        if rec is None:
            raise GatewayError(404, "not_found", "容器不存在")
        if not key.has_scope("admin") and rec.key_id != key.id:
            self._audit(
                actor_type="api_key",
                actor_id=key.id,
                action=action,
                target_id=container_id,
                result="error",
                detail={"code": "forbidden", "reason": "not_owner"},
            )
            raise GatewayError(404, "not_found", "容器不存在")
        return rec

    def ensure_sso_access(
        self,
        container_id: str,
        user: SsoUserRecord,
        *,
        action: str = "container.access",
    ) -> ContainerRecord:
        rec = self.db.get_container(container_id)
        if rec is None:
            raise GatewayError(404, "not_found", "容器不存在")
        owner_key = self.db.get_key_by_id(rec.key_id)
        is_owner = owner_key is not None and owner_key.owner_id == user.id
        if not user.is_admin and not is_owner:
            self._audit(
                actor_type="sso",
                actor_id=user.id,
                action=action,
                target_id=container_id,
                result="error",
                detail={"code": "forbidden", "reason": "not_owner"},
            )
            raise GatewayError(404, "not_found", "容器不存在")
        if not user.is_admin:
            if owner_key is None or not (
                owner_key.has_scope("containers") or owner_key.has_scope("admin")
            ):
                self._audit(
                    actor_type="sso",
                    actor_id=user.id,
                    action=action,
                    target_id=container_id,
                    result="error",
                    detail={"code": "insufficient_scope"},
                )
                raise GatewayError(403, "insufficient_scope", "关联 API Key 缺少 containers 权限")
        return rec

    def register_container(
        self,
        body: ContainerCreateRequest,
        key: ApiKeyRecord,
        *,
        audit_actor: tuple[str, str] | None = None,
    ) -> ContainerRecord:
        self._ensure_enabled()
        self._validate_image(body.image)
        self._validate_ports(body.ports)
        self._validate_gpu_config(body.gpu_mode, body.vram_budget_mib)
        max_runtime = self._validate_max_runtime(body.max_runtime_seconds)
        actor_type, actor_id = audit_actor or ("api_key", key.id)
        limits = self._container_limits(key)
        usage = self.db.get_container_quota_usage(key.id)
        if usage["total_containers"] >= limits["container_max_total"]:
            raise GatewayError(
                409,
                "container_quota_exceeded",
                f"当前 Key 容器总数配额已达上限（{limits['container_max_total']}）",
            )
        if body.cpu_cores > limits["container_max_cpu_cores"] + 1e-9:
            raise GatewayError(
                409,
                "container_quota_exceeded",
                f"容器 CPU 核数超过当前 Key 配额（{limits['container_max_cpu_cores']}）",
            )
        if body.memory_mib > limits["container_max_memory_mib"]:
            raise GatewayError(
                409,
                "container_quota_exceeded",
                f"容器内存超过当前 Key 配额（{limits['container_max_memory_mib']} MiB）",
            )
        persistent, auto_sleep_seconds, destroy_after_seconds = self._resolve_lifecycle_policy(
            profile=body.profile,
            persistent=body.persistent,
            auto_sleep_seconds=body.auto_sleep_seconds,
            destroy_after_seconds=body.destroy_after_seconds,
        )

        rec = self.db.create_container(
            name=body.name,
            key_id=key.id,
            owner_id=key.owner_id,
            image=body.image,
            command=list(body.command),
            args=list(body.args),
            working_dir=body.working_dir,
            env=dict(body.env),
            volumes=[v.model_dump() for v in body.volumes],
            ports=[p.model_dump() for p in body.ports],
            cpu_cores=body.cpu_cores,
            memory_mib=body.memory_mib,
            gpu_mode=body.gpu_mode,
            vram_budget_mib=body.vram_budget_mib,
            pids_limit=body.pids_limit,
            shm_size_mib=body.shm_size_mib,
            max_runtime_seconds=max_runtime,
            profile=body.profile,
            persistent=persistent,
            auto_sleep_seconds=auto_sleep_seconds,
            destroy_after_seconds=destroy_after_seconds,
            now=self.now_fn(),
        )
        self._audit(
            actor_type=actor_type,
            actor_id=actor_id,
            action="container.register",
            target_id=rec.id,
            result="ok",
            detail={
                "name": rec.name,
                "image": rec.image,
                "gpu_mode": rec.gpu_mode,
                "profile": rec.profile,
                "persistent": rec.persistent,
            },
        )
        return rec

    async def update_container(
        self,
        container_id: str,
        body: ContainerPatchRequest,
        key: ApiKeyRecord,
        *,
        audit_actor: tuple[str, str] | None = None,
    ) -> ContainerRecord:
        self._ensure_enabled()
        actor_type, actor_id = audit_actor or ("api_key", key.id)
        async with self._op_lock:
            rec = self.ensure_access(container_id, key, action="container.update")
            if rec.actual_state == "destroyed" or rec.desired_state == "destroyed":
                raise GatewayError(409, "container_destroyed", "容器已销毁，无法修改")
            if rec.actual_state in CONTAINER_ACTIVE_RESOURCE_STATES:
                raise GatewayError(409, "container_running", "容器运行或过渡中，无法修改配置")

            if body.image is not None:
                self._validate_image(body.image)
            if body.ports is not None:
                self._validate_ports(body.ports)
            max_runtime = (
                self._validate_max_runtime(body.max_runtime_seconds)
                if body.max_runtime_seconds is not None
                else None
            )

            working_dir_arg: Any = _UNSET
            if body.clear_working_dir:
                working_dir_arg = None
            elif body.working_dir is not None:
                working_dir_arg = body.working_dir

            vram_arg: Any = _UNSET
            if body.clear_vram_budget:
                vram_arg = None
            elif body.vram_budget_mib is not None:
                vram_arg = body.vram_budget_mib

            next_gpu_mode = body.gpu_mode if body.gpu_mode is not None else rec.gpu_mode
            next_vram = rec.vram_budget_mib if vram_arg is _UNSET else vram_arg
            if (
                body.gpu_mode is not None
                or body.vram_budget_mib is not None
                or body.clear_vram_budget
            ):
                self._validate_gpu_config(next_gpu_mode, next_vram)

            limits = self._container_limits(key)
            next_cpu_cores = body.cpu_cores if body.cpu_cores is not None else rec.cpu_cores
            next_memory_mib = body.memory_mib if body.memory_mib is not None else rec.memory_mib
            if next_cpu_cores > limits["container_max_cpu_cores"] + 1e-9:
                raise GatewayError(
                    409,
                    "container_quota_exceeded",
                    f"容器 CPU 核数超过当前 Key 配额（{limits['container_max_cpu_cores']}）",
                )
            if next_memory_mib > limits["container_max_memory_mib"]:
                raise GatewayError(
                    409,
                    "container_quota_exceeded",
                    f"容器内存超过当前 Key 配额（{limits['container_max_memory_mib']} MiB）",
                )

            next_profile = body.profile if body.profile is not None else rec.profile
            next_persistent = body.persistent if body.persistent is not None else rec.persistent
            default_sleep, default_destroy = self._profile_defaults(next_profile)
            if body.clear_auto_sleep_seconds:
                next_auto_sleep = default_sleep
            elif body.auto_sleep_seconds is not None:
                next_auto_sleep = body.auto_sleep_seconds
            else:
                next_auto_sleep = rec.auto_sleep_seconds
            if body.clear_destroy_after_seconds:
                next_destroy = default_destroy
            elif body.destroy_after_seconds is not None:
                next_destroy = body.destroy_after_seconds
            else:
                next_destroy = rec.destroy_after_seconds
            if next_persistent:
                next_destroy = 0

            updated = self.db.update_container_spec(
                container_id,
                name=body.name,
                image=body.image,
                command=body.command,
                args=body.args,
                working_dir=working_dir_arg,
                env=body.env,
                volumes=[v.model_dump() for v in body.volumes] if body.volumes is not None else None,
                ports=[p.model_dump() for p in body.ports] if body.ports is not None else None,
                cpu_cores=body.cpu_cores,
                memory_mib=body.memory_mib,
                gpu_mode=body.gpu_mode,
                vram_budget_mib=vram_arg,
                pids_limit=body.pids_limit,
                shm_size_mib=body.shm_size_mib,
                max_runtime_seconds=max_runtime,
                profile=next_profile,
                persistent=next_persistent,
                auto_sleep_seconds=next_auto_sleep,
                destroy_after_seconds=next_destroy,
                now=self.now_fn(),
            )
            assert updated is not None
            self._audit(
                actor_type=actor_type,
                actor_id=actor_id,
                action="container.update",
                target_id=updated.id,
                result="ok",
                detail={"fields": sorted(body.model_fields_set)},
            )
            return updated

    def _prepare_volume_mounts(self, rec: ContainerRecord) -> list[ContainerVolumeMount]:
        mounts: list[ContainerVolumeMount] = []
        if not rec.volumes:
            return mounts
        self.settings.container_volumes_dir.mkdir(parents=True, exist_ok=True)
        for vol in rec.volumes:
            vol_name = str(vol["name"])
            host_dir = safe_resolve_under(self.settings.container_volumes_dir, f"{rec.id}/{vol_name}")
            host_dir.mkdir(parents=True, exist_ok=True)
            mounts.append(
                ContainerVolumeMount(
                    host_dir=host_dir.resolve(),
                    mount_path=str(vol["mount_path"]),
                    read_only=bool(vol.get("read_only", False)),
                )
            )
        return mounts

    def _prepare_env_file(self, rec: ContainerRecord) -> Path | None:
        if not rec.env:
            return None
        self.settings.container_runtime_dir.mkdir(parents=True, exist_ok=True)
        env_path = safe_resolve_under(self.settings.container_runtime_dir, f"{rec.id}/env")
        lines = [f"{k}={rec.env[k]}" for k in sorted(rec.env.keys())]
        write_secret_file(env_path, "\n".join(lines) + "\n")
        return env_path.resolve()

    def _cleanup_runtime_dir_best_effort(self, container_id: str) -> None:
        rt_dir = self.settings.container_runtime_dir / container_id
        if not rt_dir.exists() and not rt_dir.is_symlink():
            return
        try:
            safe_rmtree_no_follow(rt_dir, self.settings.container_runtime_dir)
        except Exception:
            logger.warning("清理容器临时运行目录失败: %s", container_id)

    def _cleanup_volumes_dir(self, container_id: str) -> None:
        vol_dir = self.settings.container_volumes_dir / container_id
        if not vol_dir.exists() and not vol_dir.is_symlink():
            return
        safe_rmtree_no_follow(vol_dir, self.settings.container_volumes_dir)

    def _lease_elapsed_seconds(self, container_id: str, lease: GpuLease) -> float:
        mono_elapsed = max(0.0, time.monotonic() - lease.acquired_mono)
        wall_start = self._lease_started_wall.get(container_id)
        if wall_start is None:
            return mono_elapsed
        wall_elapsed = max(0.0, (self.now_fn() - wall_start).total_seconds())
        return max(mono_elapsed, wall_elapsed)

    def _release_lease(self, container_id: str, *, status: str, bill: bool) -> None:
        lease = self._leases.pop(container_id, None)
        elapsed_override = self._lease_elapsed_seconds(container_id, lease) if lease is not None else None
        self._lease_started_wall.pop(container_id, None)
        if lease is not None:
            lease.release(status=status, bill=bill, now=self.now_fn(), elapsed_override=elapsed_override)

    def _is_volume_quota_exceeded(self, container_id: str) -> bool:
        quota_mib = self.settings.container_volume_quota_mib
        if quota_mib <= 0:
            return False
        vol_root = self.settings.container_volumes_dir / container_id
        used_bytes = measure_directory_bytes_no_follow(vol_root)
        return used_bytes > quota_mib * 1024 * 1024

    async def start_container(
        self,
        container_id: str,
        key: ApiKeyRecord,
        *,
        audit_actor: tuple[str, str] | None = None,
    ) -> ContainerRecord:
        self._ensure_enabled()
        actor_type, actor_id = audit_actor or ("api_key", key.id)
        async with self._op_lock:
            return await self._start_container_locked(container_id, key, actor_type=actor_type, actor_id=actor_id)

    async def _start_container_locked(
        self,
        container_id: str,
        key: ApiKeyRecord,
        *,
        actor_type: str,
        actor_id: str,
    ) -> ContainerRecord:
        rec = self.ensure_access(container_id, key, action="container.start")
        if rec.actual_state == "destroyed" or rec.desired_state == "destroyed":
            raise GatewayError(409, "container_destroyed", "容器已销毁，无法启动")
        if rec.actual_state == "running":
            return rec
        if rec.actual_state in ("creating", "starting", "stopping", "destroying"):
            raise GatewayError(409, "conflict", f"容器当前处于 {rec.actual_state} 状态，无法启动")

        self._validate_image(rec.image)
        self._validate_ports(rec.ports)
        self._validate_gpu_config(rec.gpu_mode, rec.vram_budget_mib)
        if rec.max_runtime_seconds > self.settings.container_max_runtime_seconds:
            raise GatewayError(422, "validation_error", "容器 max_runtime_seconds 超出当前系统上限")

        owner_key = self.db.get_key_by_id(rec.key_id)
        if owner_key is None or owner_key.is_revoked:
            raise GatewayError(401, "key_revoked", "容器关联的 API Key 已被吊销")
        if not owner_key.enabled:
            raise GatewayError(403, "key_disabled", "容器关联的 API Key 已被禁用")

        limits = self._container_limits(owner_key)
        key_quota_usage = self.db.get_container_quota_usage(rec.key_id)
        if key_quota_usage["running_containers"] >= limits["container_max_running"]:
            raise GatewayError(409, "container_limit_exceeded", "当前 Key 运行中容器数量已达上限")

        cap = self.host_capacity_provider()
        if not isinstance(cap, dict):
            raise GatewayError(503, "host_capacity_unavailable", "无法获取宿主机容量信息")
        try:
            host_cpu = float(cap["cpu_cores"])
            host_mem = int(cap["memory_mib"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GatewayError(503, "host_capacity_unavailable", "宿主机容量信息格式无效") from exc
        if host_cpu <= 0 or host_mem <= 0:
            raise GatewayError(503, "host_capacity_unavailable", "宿主机容量信息无效")

        used_cpu, used_mem, _ = self.db.get_container_resource_usage()
        if (
            used_cpu + rec.cpu_cores + self.settings.container_host_cpu_reserve_cores > host_cpu + 1e-9
            or used_mem + rec.memory_mib + self.settings.container_host_memory_reserve_mib > host_mem
        ):
            raise GatewayError(409, "insufficient_resources", "宿主机可用 CPU 或内存资源不足")

        if key_quota_usage["active_cpu_cores"] + rec.cpu_cores > limits["container_max_cpu_cores"] + 1e-9:
            raise GatewayError(
                409,
                "container_quota_exceeded",
                f"当前 Key 运行中容器 CPU 配额不足（上限 {limits['container_max_cpu_cores']} 核）",
            )
        if key_quota_usage["active_memory_mib"] + rec.memory_mib > limits["container_max_memory_mib"]:
            raise GatewayError(
                409,
                "container_quota_exceeded",
                f"当前 Key 运行中容器内存配额不足（上限 {limits['container_max_memory_mib']} MiB）",
            )

        if self._is_volume_quota_exceeded(rec.id):
            raise GatewayError(409, "volume_quota_exceeded", "容器受管卷容量超出限制")

        container_ports = [int(p["container_port"]) for p in rec.ports]
        network_mode = (
            self.settings.container_port_network
            if container_ports
            else self.settings.container_network_mode
        )
        if container_ports:
            await self.runtime.ensure_network(network_mode)

        if rec.gpu_mode != "none" and self._startup_reconcile_failed:
            raise GatewayError(503, "container_runtime_unavailable", "容器运行时对账尚未完成，暂不能启动 GPU 容器")
        if rec.gpu_mode != "none":
            remaining = owner_key.remaining_gpu_seconds()
            if remaining is not None and remaining < 1:
                raise GatewayError(402, "quota_exceeded", "剩余 GPU 配额不足 1 秒")
            effective_runtime = compute_effective_timeout(
                requested_timeout=rec.max_runtime_seconds,
                max_call_seconds=owner_key.max_call_seconds,
                remaining_gpu_seconds=remaining,
            )
            if rec.gpu_mode == "exclusive":
                lease = self.arbiter.try_acquire(kind="container", key_id=owner_key.id, job_id=None)
            else:
                lease = self.arbiter.try_acquire_shared(
                    kind="container",
                    key_id=owner_key.id,
                    job_id=None,
                    vram_budget_mib=int(rec.vram_budget_mib or 0),
                    budget_mib=self.settings.container_shared_vram_budget_mib,
                )
        else:
            effective_runtime = rec.max_runtime_seconds
            lease = None

        now = self.now_fn()
        self.db.update_container_state(
            rec.id,
            desired_state="running",
            actual_state="starting",
            effective_max_runtime_seconds=effective_runtime,
            now=now,
        )

        lease_handed_off = False
        container_launched = False
        try:
            mounts = self._prepare_volume_mounts(rec)
            env_file = self._prepare_env_file(rec)
            run_spec = ContainerRunSpec(
                container_id=rec.id,
                key_id=rec.key_id,
                container_name=rec.container_name,
                image=rec.image,
                command=list(rec.command),
                args=list(rec.args),
                working_dir=rec.working_dir,
                volumes=mounts,
                env_file=env_file,
                cpu_cores=rec.cpu_cores,
                memory_mib=rec.memory_mib,
                gpu_mode=rec.gpu_mode,
                pids_limit=rec.pids_limit,
                shm_size_mib=rec.shm_size_mib,
                network_mode=network_mode,
                pull_policy=self.settings.container_pull_policy,
                ports=container_ports,
                run_user=self.settings.container_run_user,
            )
            await self.runtime.run_detached(run_spec)
            container_launched = True
            started_ts = self.now_fn()
            if lease is not None:
                self._leases[rec.id] = lease
                self._lease_started_wall[rec.id] = started_ts
                lease_handed_off = True

            assigned_ports: list[dict[str, Any]] = []
            if container_ports:
                try:
                    port_map = await self.runtime.published_ports(rec.container_name, container_ports)
                    assigned_ports = [
                        {
                            "container_port": p,
                            "host_ip": "127.0.0.1",
                            "host_port": int(port_map[p]),
                        }
                        for p in container_ports
                        if p in port_map
                    ]
                except Exception as exc:
                    logger.warning("查询容器发布端口失败 (%s): %s", rec.id, exc)

            started = self.db.update_container_state(
                rec.id,
                desired_state="running",
                actual_state="running",
                effective_max_runtime_seconds=effective_runtime,
                started_at=started_ts.isoformat(timespec="seconds"),
                stopped_at=None,
                last_error_code=None,
                last_error_message=None,
                last_exit_code=None,
                assigned_ports=assigned_ports,
                last_active_at=started_ts.isoformat(timespec="seconds"),
                last_stop_reason=None,
                now=started_ts,
            )
        except BaseException as exc:
            if container_launched or isinstance(exc, asyncio.CancelledError):
                with contextlib.suppress(Exception):
                    await self.runtime.stop(rec.container_name)
                with contextlib.suppress(Exception):
                    await self.runtime.remove(rec.container_name, force=True)
            if lease is not None:
                if lease_handed_off:
                    self._release_lease(rec.id, status="failed", bill=False)
                else:
                    lease.release(status="failed", bill=False)
            self._cleanup_runtime_dir_best_effort(rec.id)
            err_code = exc.code if isinstance(exc, GatewayError) else "container_runtime_error"
            if isinstance(exc, GatewayError):
                err_msg = exc.message
            elif isinstance(exc, asyncio.CancelledError):
                err_msg = "容器启动已取消"
            else:
                err_msg = "容器启动失败"
            err_ts = self.now_fn()
            self.db.update_container_state(
                rec.id,
                desired_state="stopped",
                actual_state="failed",
                stopped_at=err_ts.isoformat(timespec="seconds"),
                last_error_code=err_code,
                last_error_message=err_msg,
                assigned_ports=[],
                now=err_ts,
            )
            self._audit(
                actor_type=actor_type,
                actor_id=actor_id,
                action="container.start",
                target_id=rec.id,
                result="error",
                detail={"code": err_code},
            )
            if isinstance(exc, (GatewayError, asyncio.CancelledError)):
                raise
            if not isinstance(exc, Exception):
                raise
            raise GatewayError(502, "container_runtime_error", "容器启动失败") from exc

        assert started is not None
        self._audit(
            actor_type=actor_type,
            actor_id=actor_id,
            action="container.start",
            target_id=started.id,
            result="ok",
            detail={"gpu_mode": started.gpu_mode, "effective_max_runtime_seconds": effective_runtime},
        )
        return started

    async def stop_container(
        self,
        container_id: str,
        key: ApiKeyRecord,
        *,
        audit_actor: tuple[str, str] | None = None,
    ) -> ContainerRecord:
        self._ensure_enabled()
        actor_type, actor_id = audit_actor or ("api_key", key.id)
        async with self._op_lock:
            return await self._stop_container_locked(
                container_id,
                key,
                actor_type=actor_type,
                actor_id=actor_id,
            )

    async def _stop_container_locked(
        self,
        container_id: str,
        key: ApiKeyRecord,
        *,
        actor_type: str,
        actor_id: str,
    ) -> ContainerRecord:
        rec = self.ensure_access(container_id, key, action="container.stop")
        if rec.actual_state == "destroyed" or rec.desired_state == "destroyed":
            raise GatewayError(409, "container_destroyed", "容器已销毁")
        if rec.actual_state in ("stopped", "exited", "failed", "missing") and rec.desired_state == "stopped":
            return rec

        await self._perform_stop_and_remove(
            rec,
            final_actual_state="stopped",
            final_desired_state="stopped",
            lease_status="stopped",
            error_code=rec.last_error_code,
            error_message=rec.last_error_message,
        )
        updated = self.db.get_container(rec.id)
        assert updated is not None
        self._audit(
            actor_type=actor_type,
            actor_id=actor_id,
            action="container.stop",
            target_id=updated.id,
            result="ok",
        )
        return updated

    async def _perform_stop_and_remove(
        self,
        rec: ContainerRecord,
        *,
        final_actual_state: str,
        final_desired_state: str,
        lease_status: str,
        error_code: str | None = None,
        error_message: str | None = None,
        exit_code: int | None = None,
        stop_reason: str | None = None,
    ) -> None:
        self.db.update_container_state(
            rec.id,
            desired_state=final_desired_state,
            actual_state="stopping",
            now=self.now_fn(),
        )
        try:
            with contextlib.suppress(GatewayError):
                await self.runtime.stop(rec.container_name)
            with contextlib.suppress(GatewayError):
                await self.runtime.remove(rec.container_name, force=True)
        finally:
            self._release_lease(rec.id, status=lease_status, bill=True)
            self._cleanup_runtime_dir_best_effort(rec.id)

        now = self.now_fn()
        self.db.update_container_state(
            rec.id,
            desired_state=final_desired_state,
            actual_state=final_actual_state,
            stopped_at=now.isoformat(timespec="seconds"),
            last_error_code=error_code,
            last_error_message=error_message,
            last_exit_code=exit_code,
            assigned_ports=[],
            last_stop_reason=stop_reason,
            now=now,
        )

    async def destroy_container(
        self,
        container_id: str,
        key: ApiKeyRecord,
        *,
        remove_volumes: bool = False,
        audit_actor: tuple[str, str] | None = None,
    ) -> ContainerRecord:
        self._ensure_enabled()
        actor_type, actor_id = audit_actor or ("api_key", key.id)
        async with self._op_lock:
            return await self._destroy_container_locked(
                container_id,
                key,
                remove_volumes=remove_volumes,
                actor_type=actor_type,
                actor_id=actor_id,
            )

    async def _destroy_container_locked(
        self,
        container_id: str,
        key: ApiKeyRecord,
        *,
        remove_volumes: bool,
        actor_type: str,
        actor_id: str,
    ) -> ContainerRecord:
        rec = self.ensure_access(container_id, key, action="container.destroy")
        if rec.actual_state == "destroyed" and rec.desired_state == "destroyed":
            if remove_volumes:
                self._cleanup_volumes_dir(rec.id)
            return rec

        if rec.actual_state in CONTAINER_ACTIVE_RESOURCE_STATES or rec.desired_state == "running":
            await self._perform_stop_and_remove(
                rec,
                final_actual_state="destroyed",
                final_desired_state="destroyed",
                lease_status="stopped",
                error_code=rec.last_error_code,
                error_message=rec.last_error_message,
            )
        else:
            with contextlib.suppress(GatewayError):
                await self.runtime.remove(rec.container_name, force=True)
            self._release_lease(rec.id, status="stopped", bill=True)
            self._cleanup_runtime_dir_best_effort(rec.id)
            now = self.now_fn()
            self.db.update_container_state(
                rec.id,
                desired_state="destroyed",
                actual_state="destroyed",
                stopped_at=rec.stopped_at or now.isoformat(timespec="seconds"),
                assigned_ports=[],
                now=now,
            )

        if remove_volumes:
            self._cleanup_volumes_dir(rec.id)

        updated = self.db.get_container(rec.id)
        assert updated is not None
        self._audit(
            actor_type=actor_type,
            actor_id=actor_id,
            action="container.destroy",
            target_id=updated.id,
            result="ok",
            detail={"remove_volumes": remove_volumes},
        )
        return updated

    async def restart_container(
        self,
        container_id: str,
        key: ApiKeyRecord,
        *,
        audit_actor: tuple[str, str] | None = None,
    ) -> ContainerRecord:
        self._ensure_enabled()
        actor_type, actor_id = audit_actor or ("api_key", key.id)
        async with self._op_lock:
            rec = self.ensure_access(container_id, key, action="container.restart")
            if rec.actual_state == "destroyed" or rec.desired_state == "destroyed":
                raise GatewayError(409, "container_destroyed", "容器已销毁，无法重启")
            if rec.actual_state in CONTAINER_ACTIVE_RESOURCE_STATES or rec.desired_state == "running":
                await self._stop_container_locked(
                    container_id,
                    key,
                    actor_type=actor_type,
                    actor_id=actor_id,
                )
            return await self._start_container_locked(
                container_id,
                key,
                actor_type=actor_type,
                actor_id=actor_id,
            )

    def touch_container(self, rec: ContainerRecord, *, audit_actor: tuple[str, str] | None = None) -> ContainerRecord:
        if rec.actual_state == "destroyed" or rec.desired_state == "destroyed":
            raise GatewayError(409, "container_destroyed", "容器已销毁")
        now = self.now_fn()
        updated = self.db.update_container_state(
            rec.id,
            last_active_at=now.isoformat(timespec="seconds"),
            now=now,
        )
        assert updated is not None
        return updated

    async def heartbeat_container(
        self,
        container_id: str,
        key: ApiKeyRecord,
        *,
        audit_actor: tuple[str, str] | None = None,
    ) -> ContainerRecord:
        self._ensure_enabled()
        rec = self.ensure_access(container_id, key, action="container.heartbeat")
        if rec.actual_state != "running":
            raise GatewayError(409, "container_not_running", "容器未运行")
        return self.touch_container(rec, audit_actor=audit_actor)

    def mark_active_best_effort(self, container_id: str) -> None:
        if not self.settings.container_enabled:
            return
        try:
            rec = self.db.get_container(container_id)
            if rec is not None and rec.actual_state == "running":
                now = self.now_fn()
                self.db.update_container_state(
                    rec.id,
                    last_active_at=now.isoformat(timespec="seconds"),
                    now=now,
                )
        except Exception:
            logger.debug("更新容器活跃时间失败: %s", container_id, exc_info=True)

    async def batch_action(self, body: ContainerBatchRequest, key: ApiKeyRecord) -> ContainerBatchResponse:
        self._ensure_enabled()
        results: list[ContainerBatchItemResult] = []
        all_ok = True
        for cid in body.container_ids:
            try:
                if body.action == "start":
                    rec = await self.start_container(cid, key)
                elif body.action == "stop":
                    rec = await self.stop_container(cid, key)
                elif body.action == "destroy":
                    rec = await self.destroy_container(cid, key, remove_volumes=body.remove_volumes)
                else:
                    rec = await self.restart_container(cid, key)
                results.append(
                    ContainerBatchItemResult(
                        container_id=cid,
                        ok=True,
                        container=rec.to_container_out(),
                    )
                )
            except GatewayError as exc:
                all_ok = False
                results.append(
                    ContainerBatchItemResult(
                        container_id=cid,
                        ok=False,
                        error=ContainerErrorOut(code=exc.code, message=exc.message),
                    )
                )
                if not body.best_effort:
                    break
        self._audit(
            actor_type="api_key",
            actor_id=key.id,
            action=f"container.batch.{body.action}",
            target_id=",".join(body.container_ids[:10]),
            result="ok" if all_ok else "error",
            detail={"count": len(body.container_ids), "processed": len(results), "best_effort": body.best_effort},
        )
        return ContainerBatchResponse(ok=all_ok, results=results)

    async def batch_action_sso(self, body: ContainerBatchRequest, user: SsoUserRecord) -> ContainerBatchResponse:
        self._ensure_enabled()
        results: list[ContainerBatchItemResult] = []
        all_ok = True
        audit_actor = ("sso", user.id)
        for cid in body.container_ids:
            try:
                rec_existing = self.ensure_sso_access(cid, user, action=f"container.{body.action}")
                key = self.db.get_key_by_id(rec_existing.key_id)
                if key is None:
                    raise GatewayError(404, "not_found", "关联 API Key 不存在")
                if body.action == "start":
                    rec = await self.start_container(cid, key, audit_actor=audit_actor)
                elif body.action == "stop":
                    rec = await self.stop_container(cid, key, audit_actor=audit_actor)
                elif body.action == "destroy":
                    rec = await self.destroy_container(
                        cid, key, remove_volumes=body.remove_volumes, audit_actor=audit_actor
                    )
                else:
                    rec = await self.restart_container(cid, key, audit_actor=audit_actor)
                results.append(
                    ContainerBatchItemResult(
                        container_id=cid,
                        ok=True,
                        container=rec.to_container_out(),
                    )
                )
            except GatewayError as exc:
                all_ok = False
                results.append(
                    ContainerBatchItemResult(
                        container_id=cid,
                        ok=False,
                        error=ContainerErrorOut(code=exc.code, message=exc.message),
                    )
                )
                if not body.best_effort:
                    break
        self._audit(
            actor_type="sso",
            actor_id=user.id,
            action=f"container.batch.{body.action}",
            target_id=",".join(body.container_ids[:10]),
            result="ok" if all_ok else "error",
            detail={"count": len(body.container_ids), "processed": len(results), "best_effort": body.best_effort},
        )
        return ContainerBatchResponse(ok=all_ok, results=results)

    async def get_logs_for_record(
        self,
        rec: ContainerRecord,
        *,
        tail: int = 200,
        timestamps: bool = False,
    ) -> ContainerLogsOut:
        self._ensure_enabled()
        if rec.actual_state != "running":
            raise GatewayError(409, "container_not_running", "容器未运行，无法获取日志")
        raw_text = await self.runtime.logs(rec.container_name, tail=tail, timestamps=timestamps)
        raw_bytes = raw_text.encode("utf-8", errors="replace")
        max_bytes = 256 * 1024
        truncated = False
        if len(raw_bytes) > max_bytes:
            truncated = True
            text = raw_bytes[-max_bytes:].decode("utf-8", errors="ignore")
        else:
            text = raw_text
        return ContainerLogsOut(
            container_id=rec.id,
            container_name=rec.container_name,
            tail=tail,
            timestamps=timestamps,
            truncated=truncated,
            text=text,
        )

    async def list_images(self) -> list[ContainerImageOut]:
        self._ensure_enabled()
        raw_items = await self.runtime.list_images()
        return [
            ContainerImageOut(
                image=item["image"],
                id=item.get("id", ""),
                size=item.get("size", ""),
                allowed=is_image_allowed(item["image"], self.settings.container_image_allowlist),
            )
            for item in raw_items
        ]

    async def pull_image(self, image: str, *, actor_type: str, actor_id: str) -> str:
        self._ensure_enabled()
        if not self.settings.container_image_pull_enabled:
            raise GatewayError(503, "image_pull_disabled", "镜像拉取功能未启用")
        self._validate_image(image)
        await self.runtime.pull_image(image)
        self.db.record_audit_event(
            actor_type=actor_type,
            actor_id=actor_id,
            action="container.image_pull",
            target_type="image",
            target_id=image,
            result="ok",
            detail={"image": image},
            now=self.now_fn(),
        )
        return image

    async def reconcile_startup(self) -> None:
        if not self.settings.container_enabled:
            return
        async with self._op_lock:
            managed = await self.runtime.list_managed()
            by_name = {m.name: m for m in managed}
            handled_names: set[str] = set()
            now = self.now_fn()
            now_iso = now.isoformat(timespec="seconds")

            for rec in self.db.list_all_non_destroyed_containers():
                try:
                    if rec.actual_state == "running" and rec.gpu_mode != "none":
                        if rec.container_name in by_name:
                            with contextlib.suppress(Exception):
                                await self.runtime.stop(rec.container_name)
                            with contextlib.suppress(Exception):
                                await self.runtime.remove(rec.container_name, force=True)
                            handled_names.add(rec.container_name)
                        self._cleanup_runtime_dir_best_effort(rec.id)
                        self.db.update_container_state(
                            rec.id,
                            desired_state="stopped",
                            actual_state="stopped",
                            stopped_at=now_iso,
                            last_error_code="gateway_restarted",
                            last_error_message="网关重启导致 GPU 容器停止",
                            assigned_ports=[],
                            now=now,
                        )
                        self._audit(
                            actor_type="system",
                            actor_id="reconciler",
                            action="container.reconcile_startup_stop",
                            target_id=rec.id,
                            result="ok",
                            detail={"reason": "gateway_restarted", "gpu_mode": rec.gpu_mode},
                        )
                    elif rec.actual_state == "running" and rec.gpu_mode == "none":
                        m = by_name.get(rec.container_name)
                        if m is not None and m.state == "running":
                            handled_names.add(rec.container_name)
                            if rec.ports:
                                try:
                                    container_ports = [int(p["container_port"]) for p in rec.ports]
                                    port_map = await self.runtime.published_ports(rec.container_name, container_ports)
                                    assigned = [
                                        {
                                            "container_port": p,
                                            "host_ip": "127.0.0.1",
                                            "host_port": int(port_map[p]),
                                        }
                                        for p in container_ports
                                        if p in port_map
                                    ]
                                    self.db.update_container_state(rec.id, assigned_ports=assigned, now=now)
                                except Exception as exc:
                                    logger.warning("启动对账查询容器端口失败 (%s): %s", rec.id, exc)
                        else:
                            if m is not None:
                                with contextlib.suppress(Exception):
                                    await self.runtime.remove(rec.container_name, force=True)
                                handled_names.add(rec.container_name)
                            self._cleanup_runtime_dir_best_effort(rec.id)
                            err_code = "container_missing" if m is None else "container_exited"
                            self.db.update_container_state(
                                rec.id,
                                desired_state="stopped",
                                actual_state="stopped",
                                stopped_at=now_iso,
                                last_error_code=err_code,
                                last_error_message="网关启动对账发现容器已不在运行",
                                last_exit_code=m.exit_code if m is not None else None,
                                assigned_ports=[],
                                now=now,
                            )
                            self._audit(
                                actor_type="system",
                                actor_id="reconciler",
                                action="container.reconcile_missing",
                                target_id=rec.id,
                                result="ok",
                                detail={"code": err_code},
                            )
                    elif rec.actual_state in ("creating", "starting", "stopping", "destroying"):
                        if rec.container_name in by_name:
                            with contextlib.suppress(Exception):
                                await self.runtime.stop(rec.container_name)
                            with contextlib.suppress(Exception):
                                await self.runtime.remove(rec.container_name, force=True)
                            handled_names.add(rec.container_name)
                        self._cleanup_runtime_dir_best_effort(rec.id)
                        if rec.actual_state == "destroying":
                            self.db.update_container_state(
                                rec.id,
                                desired_state="destroyed",
                                actual_state="destroyed",
                                stopped_at=rec.stopped_at or now_iso,
                                assigned_ports=[],
                                now=now,
                            )
                        else:
                            self.db.update_container_state(
                                rec.id,
                                desired_state="stopped",
                                actual_state="stopped",
                                stopped_at=now_iso,
                                last_error_code="gateway_restarted",
                                last_error_message="网关重启清理残留过渡状态容器",
                                assigned_ports=[],
                                now=now,
                            )
                        self._audit(
                            actor_type="system",
                            actor_id="reconciler",
                            action="container.reconcile_cleanup",
                            target_id=rec.id,
                            result="ok",
                            detail={"previous_state": rec.actual_state},
                        )
                except Exception as exc:
                    logger.warning("启动对账处理容器 %s 失败: %s", rec.id, exc)

            for m in managed:
                if m.name not in handled_names:
                    try:
                        with contextlib.suppress(Exception):
                            await self.runtime.remove(m.name, force=True)
                        target_id = m.labels.get("gw_container_id") or m.name
                        self._audit(
                            actor_type="system",
                            actor_id="reconciler",
                            action="container.orphan_removed",
                            target_id=target_id,
                            result="ok",
                            detail={"container_name": m.name},
                        )
                    except Exception as exc:
                        logger.warning("启动对账清理孤儿容器 %s 失败: %s", m.name, exc)

            if self.settings.container_idempotency_ttl_seconds > 0:
                self.db.cleanup_expired_idempotency_keys(now=now)

    async def check_expirations(self) -> None:
        if not self.settings.container_enabled:
            return
        async with self._op_lock:
            await self._check_expirations_locked()

    async def _auto_destroy_locked(
        self,
        rec: ContainerRecord,
        *,
        reason: str,
        detail: dict[str, Any] | None = None,
    ) -> None:
        if rec.actual_state in CONTAINER_ACTIVE_RESOURCE_STATES or rec.actual_state == "running":
            await self._perform_stop_and_remove(
                rec,
                final_actual_state="destroyed",
                final_desired_state="destroyed",
                lease_status="stopped",
                stop_reason="auto_destroy",
            )
        else:
            with contextlib.suppress(GatewayError):
                await self.runtime.remove(rec.container_name, force=True)
            self._release_lease(rec.id, status="stopped", bill=True)
            self._cleanup_runtime_dir_best_effort(rec.id)
            now = self.now_fn()
            self.db.update_container_state(
                rec.id,
                desired_state="destroyed",
                actual_state="destroyed",
                stopped_at=rec.stopped_at or now.isoformat(timespec="seconds"),
                assigned_ports=[],
                last_stop_reason="auto_destroy",
                now=now,
            )
        self._cleanup_volumes_dir(rec.id)
        self._audit(
            actor_type="system",
            actor_id="reconciler",
            action="container.auto_destroy",
            target_id=rec.id,
            result="ok",
            detail={"reason": reason, **(detail or {})},
        )

    async def _check_expirations_locked(self) -> None:
        now = self.now_fn()
        for rec in self.db.list_all_non_destroyed_containers():
            if rec.actual_state == "running":
                key = self.db.get_key_by_id(rec.key_id)
                if key is None or key.is_revoked:
                    await self._perform_stop_and_remove(
                        rec,
                        final_actual_state="stopped",
                        final_desired_state="stopped",
                        lease_status="canceled",
                        error_code="key_revoked",
                        error_message="关联 API Key 已吊销",
                        stop_reason="key_revoked",
                    )
                    self._audit(
                        actor_type="system",
                        actor_id="reconciler",
                        action="container.key_revoked_stopped",
                        target_id=rec.id,
                        result="ok",
                    )
                    continue

                if not key.enabled:
                    await self._perform_stop_and_remove(
                        rec,
                        final_actual_state="stopped",
                        final_desired_state="stopped",
                        lease_status="canceled",
                        error_code="key_disabled",
                        error_message="关联 API Key 已禁用",
                        stop_reason="key_disabled",
                    )
                    self._audit(
                        actor_type="system",
                        actor_id="reconciler",
                        action="container.key_disabled_stopped",
                        target_id=rec.id,
                        result="ok",
                    )
                    continue

                if rec.gpu_mode != "none":
                    lease = self._leases.get(rec.id)
                    if lease is not None:
                        lease.bill_progress(
                            status="partial",
                            now=now,
                            elapsed_override=self._lease_elapsed_seconds(rec.id, lease),
                        )
                        fresh_key = self.db.get_key_by_id(rec.key_id)
                        rem = fresh_key.remaining_gpu_seconds() if fresh_key is not None else 0
                        if rem is not None and rem <= 0:
                            await self._perform_stop_and_remove(
                                rec,
                                final_actual_state="stopped",
                                final_desired_state="stopped",
                                lease_status="quota_exceeded",
                                error_code="quota_exceeded",
                                error_message="GPU 配额已耗尽，容器已自动停止",
                                stop_reason="quota_exceeded",
                            )
                            self._audit(
                                actor_type="system",
                                actor_id="reconciler",
                                action="container.quota_exceeded_stopped",
                                target_id=rec.id,
                                result="ok",
                            )
                            continue

                started_dt = parse_iso(rec.started_at)
                limit_seconds = rec.effective_max_runtime_seconds or rec.max_runtime_seconds
                if started_dt is not None and now >= started_dt + timedelta(seconds=limit_seconds):
                    await self._perform_stop_and_remove(
                        rec,
                        final_actual_state="stopped",
                        final_desired_state="stopped",
                        lease_status="timed_out",
                        error_code="max_runtime_exceeded",
                        error_message="容器运行达到最大时长上限，已自动停止",
                        stop_reason="max_runtime_exceeded",
                    )
                    self._audit(
                        actor_type="system",
                        actor_id="reconciler",
                        action="container.timeout_stopped",
                        target_id=rec.id,
                        result="ok",
                        detail={"limit_seconds": limit_seconds},
                    )
                    continue

                try:
                    vol_exceeded = self._is_volume_quota_exceeded(rec.id)
                except GatewayError:
                    vol_exceeded = False
                if vol_exceeded:
                    await self._perform_stop_and_remove(
                        rec,
                        final_actual_state="stopped",
                        final_desired_state="stopped",
                        lease_status="failed",
                        error_code="volume_quota_exceeded",
                        error_message="容器受管卷容量超出限制，已自动停止",
                        stop_reason="volume_quota_exceeded",
                    )
                    self._audit(
                        actor_type="system",
                        actor_id="reconciler",
                        action="container.volume_quota_exceeded_stopped",
                        target_id=rec.id,
                        result="ok",
                    )
                    continue

                last_active_dt = (
                    parse_iso(rec.last_active_at)
                    or parse_iso(rec.started_at)
                    or parse_iso(rec.created_at)
                )
                if last_active_dt is not None:
                    idle_seconds = max(0.0, (now - last_active_dt).total_seconds())
                    destroy_seconds = 0 if rec.persistent else int(rec.destroy_after_seconds)
                    sleep_seconds = int(rec.auto_sleep_seconds)
                    if (
                        destroy_seconds > 0
                        and (sleep_seconds <= 0 or destroy_seconds <= sleep_seconds)
                        and idle_seconds >= destroy_seconds
                    ):
                        await self._auto_destroy_locked(
                            rec,
                            reason="idle_destroy",
                            detail={
                                "idle_seconds": int(idle_seconds),
                                "destroy_after_seconds": destroy_seconds,
                                "profile": rec.profile,
                            },
                        )
                        continue
                    if sleep_seconds > 0 and idle_seconds >= sleep_seconds:
                        await self._perform_stop_and_remove(
                            rec,
                            final_actual_state="stopped",
                            final_desired_state="stopped",
                            lease_status="stopped",
                            stop_reason="idle_sleep",
                        )
                        self._audit(
                            actor_type="system",
                            actor_id="reconciler",
                            action="container.auto_sleep",
                            target_id=rec.id,
                            result="ok",
                            detail={
                                "idle_seconds": int(idle_seconds),
                                "auto_sleep_seconds": sleep_seconds,
                                "profile": rec.profile,
                                "persistent": rec.persistent,
                            },
                        )
                        continue

            elif rec.actual_state in ("stopped", "exited", "failed", "missing"):
                if rec.desired_state != "stopped" or rec.persistent:
                    continue
                destroy_seconds = int(rec.destroy_after_seconds)
                if destroy_seconds <= 0:
                    continue
                ref_dt = (
                    parse_iso(rec.stopped_at)
                    or parse_iso(rec.updated_at)
                    or parse_iso(rec.created_at)
                )
                if ref_dt is None:
                    continue
                stopped_seconds = max(0.0, (now - ref_dt).total_seconds())
                if stopped_seconds >= destroy_seconds:
                    await self._auto_destroy_locked(
                        rec,
                        reason="stopped_destroy",
                        detail={
                            "stopped_seconds": int(stopped_seconds),
                            "destroy_after_seconds": destroy_seconds,
                            "profile": rec.profile,
                        },
                    )

    async def cleanup_expired_volumes(self) -> int:
        if not self.settings.container_enabled:
            return 0
        async with self._op_lock:
            return self._cleanup_expired_volumes_locked()

    def _cleanup_expired_volumes_locked(self) -> int:
        retention_days = self.settings.container_volume_retention_days
        if retention_days <= 0:
            return 0
        cutoff = self.now_fn() - timedelta(days=retention_days)
        removed_count = 0
        for rec in self.db.list_destroyed_containers():
            ref_dt = parse_iso(rec.stopped_at) or parse_iso(rec.updated_at)
            if ref_dt is None or ref_dt >= cutoff:
                continue
            vol_dir = self.settings.container_volumes_dir / rec.id
            if not vol_dir.exists() and not vol_dir.is_symlink():
                continue
            try:
                safe_rmtree_no_follow(vol_dir, self.settings.container_volumes_dir)
                self._audit(
                    actor_type="system",
                    actor_id="reconciler",
                    action="container.volumes_retention_removed",
                    target_id=rec.id,
                    result="ok",
                )
                removed_count += 1
            except Exception as exc:
                logger.warning("清理过期容器卷目录 %s 失败: %s", rec.id, exc)
        return removed_count

    async def reconcile_once(self) -> None:
        if not self.settings.container_enabled:
            return
        async with self._op_lock:
            await self._check_expirations_locked()
            managed = await self.runtime.list_managed()
            by_name = {m.name: m for m in managed}
            active_names: set[str] = set()
            now = self.now_fn()
            now_iso = now.isoformat(timespec="seconds")

            for rec in self.db.list_all_non_destroyed_containers():
                if rec.actual_state != "running":
                    continue
                m = by_name.get(rec.container_name)
                if m is not None and m.state == "running":
                    if rec.gpu_mode != "none" and rec.id not in self._leases:
                        with contextlib.suppress(GatewayError):
                            await self.runtime.stop(rec.container_name)
                        with contextlib.suppress(GatewayError):
                            await self.runtime.remove(rec.container_name, force=True)
                        self._cleanup_runtime_dir_best_effort(rec.id)
                        self.db.update_container_state(
                            rec.id,
                            desired_state="stopped",
                            actual_state="stopped",
                            stopped_at=now_iso,
                            last_error_code="gpu_lease_lost",
                            last_error_message="对账发现 GPU 容器缺少租约，已停止",
                            assigned_ports=[],
                            now=now,
                        )
                        self._audit(
                            actor_type="system",
                            actor_id="reconciler",
                            action="container.reconcile_gpu_lease_lost",
                            target_id=rec.id,
                            result="ok",
                        )
                        continue
                    active_names.add(rec.container_name)
                else:
                    if m is not None:
                        with contextlib.suppress(GatewayError):
                            await self.runtime.remove(rec.container_name, force=True)
                        active_names.add(rec.container_name)
                    self._release_lease(rec.id, status="failed", bill=True)
                    self._cleanup_runtime_dir_best_effort(rec.id)
                    err_code = "container_missing" if m is None else "container_exited"
                    self.db.update_container_state(
                        rec.id,
                        desired_state="stopped",
                        actual_state="stopped",
                        stopped_at=now_iso,
                        last_error_code=err_code,
                        last_error_message="对账发现容器已停止或丢失",
                        last_exit_code=m.exit_code if m is not None else None,
                        assigned_ports=[],
                        now=now,
                    )
                    self._audit(
                        actor_type="system",
                        actor_id="reconciler",
                        action="container.reconcile_stopped",
                        target_id=rec.id,
                        result="ok",
                        detail={"code": err_code},
                    )

            for m in managed:
                if m.name not in active_names:
                    with contextlib.suppress(GatewayError):
                        await self.runtime.remove(m.name, force=True)
                    target_id = m.labels.get("gw_container_id") or m.name
                    self._audit(
                        actor_type="system",
                        actor_id="reconciler",
                        action="container.orphan_removed",
                        target_id=target_id,
                        result="ok",
                        detail={"container_name": m.name},
                    )

            self._cleanup_expired_volumes_locked()
            if self.settings.container_idempotency_ttl_seconds > 0:
                self.db.cleanup_expired_idempotency_keys(now=now)
            self._startup_reconcile_failed = False
