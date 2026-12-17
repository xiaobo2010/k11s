from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

import httpx

from app.config import Settings

logger = logging.getLogger("gpu_gateway")

ALLOWED_ACTIONS = {"start", "stop", "is-active"}
_SERVICE_NAME_RE = re.compile(r"^[A-Za-z0-9_.@-]{1,128}$")


def _validate_service_name(service: str) -> None:
    if not _SERVICE_NAME_RE.match(service) or ".." in service:
        raise ValueError(f"Unsupported service: {service}")


class SystemdController:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def systemctl(self, action: str, service: str, timeout: float = 30.0) -> tuple[int, str, str]:
        if action not in ALLOWED_ACTIONS:
            raise ValueError(f"Unsupported systemctl action: {action}")
        _validate_service_name(service)
        allowed = {"comfyui.service", "ollama.service", self.settings.ollama_service_name}
        if service not in allowed:
            raise ValueError(f"Unsupported service: {service}")

        cmd: list[str]
        if self.settings.use_sudo_systemctl and action in ("start", "stop"):
            cmd = ["sudo", "-n", "/usr/bin/systemctl", action, service]
        else:
            cmd = ["/usr/bin/systemctl", action, service]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return 124, "", "systemctl 执行超时"
        return (
            proc.returncode or 0,
            stdout_b.decode("utf-8", errors="replace").strip(),
            stderr_b.decode("utf-8", errors="replace").strip(),
        )

    async def start_service(self, service: str) -> None:
        rc, _, stderr = await self.systemctl("start", service)
        if rc != 0:
            raise RuntimeError(f"启动 {service} 失败 (rc={rc}): {stderr}")

    async def stop_service(self, service: str) -> None:
        rc, _, stderr = await self.systemctl("stop", service)
        if rc != 0:
            logger.warning("停止 %s 失败 (rc=%s): %s", service, rc, stderr)


async def get_gpu_stats_best_effort() -> list[dict[str, Any]] | None:
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=2.5)
    except Exception:
        return None
    if proc.returncode != 0:
        return None

    gpus: list[dict[str, Any]] = []
    for line in stdout_b.decode("utf-8", errors="replace").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            gpus.append(
                {
                    "name": parts[0],
                    "memory_used_mib": int(float(parts[1])),
                    "memory_total_mib": int(float(parts[2])),
                    "utilization_percent": int(float(parts[3])),
                    "temperature_c": int(float(parts[4])),
                }
            )
        except ValueError:
            continue
    return gpus


async def probe_backends_health(settings: Settings) -> dict[str, Any]:
    async def _probe(url: str) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                resp = await client.get(url)
                return {"reachable": resp.status_code < 500, "status_code": resp.status_code}
        except Exception:
            return {"reachable": False}

    comfy_status, ollama_status = await asyncio.gather(
        _probe(f"{settings.comfyui_url}/system_stats"),
        _probe(f"{settings.ollama_url}/api/version"),
    )
    return {"comfyui": comfy_status, "ollama": ollama_status}
