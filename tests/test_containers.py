from __future__ import annotations

import asyncio
import hashlib
import json
import os
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import load_settings, reset_settings_cache
from app.containers import ContainerRunSpec, DockerRuntime, ManagedDockerContainer
from app.db import Database
from app.errors import GatewayError
from app.main import create_app
from tests.conftest import make_key


class FakeContainerRuntime:
    def __init__(self) -> None:
        self.run_specs: list[ContainerRunSpec] = []
        self.run_argvs: list[list[str]] = []
        self.stop_calls: list[str] = []
        self.remove_calls: list[str] = []
        self.managed: dict[str, ManagedDockerContainer] = {}
        self.fail_next_run: bool = False
        self.captured_env_files: dict[str, str] = {}
        self.ensured_networks: list[str] = []
        self.port_mappings: dict[str, dict[int, int]] = {}
        self.log_outputs: dict[str, str] = {}
        self.log_calls: list[dict[str, object]] = []
        self.fail_next_logs: bool = False
        self.images_list: list[dict[str, str]] = []
        self.pulled_images: list[str] = []
        self.fail_next_pull: bool = False
        self._next_port: int = 49100
        self._argv_builder = DockerRuntime("docker")

    async def run_detached(self, spec: ContainerRunSpec) -> str:
        argv = self._argv_builder.build_run_args(spec)
        self.run_specs.append(spec)
        self.run_argvs.append(argv)
        if spec.env_file is not None and spec.env_file.is_file():
            self.captured_env_files[spec.container_id] = spec.env_file.read_text(encoding="utf-8")
        if self.fail_next_run:
            self.fail_next_run = False
            raise GatewayError(502, "container_runtime_error", "容器启动失败: simulated error")
        if spec.ports and spec.container_name not in self.port_mappings:
            assigned: dict[int, int] = {}
            for p in spec.ports:
                self._next_port += 1
                assigned[int(p)] = self._next_port
            self.port_mappings[spec.container_name] = assigned
        self.managed[spec.container_name] = ManagedDockerContainer(
            id=f"dock_{spec.container_id}",
            name=spec.container_name,
            state="running",
            labels={"managed_by": "gpu-gateway", "gw_container_id": spec.container_id, "gw_key_id": spec.key_id},
        )
        return f"dock_{spec.container_id}"

    async def stop(self, container_name: str, *, timeout: int = 10) -> None:
        self.stop_calls.append(container_name)
        if container_name in self.managed:
            cur = self.managed[container_name]
            self.managed[container_name] = ManagedDockerContainer(
                id=cur.id,
                name=cur.name,
                state="exited",
                exit_code=0,
                labels=cur.labels,
            )

    async def remove(self, container_name: str, *, force: bool = True) -> None:
        self.remove_calls.append(container_name)
        self.managed.pop(container_name, None)
        self.port_mappings.pop(container_name, None)

    async def list_managed(self) -> list[ManagedDockerContainer]:
        return list(self.managed.values())

    async def ensure_network(self, network_name: str) -> None:
        self.ensured_networks.append(network_name)

    async def published_ports(self, container_name: str, container_ports: list[int]) -> dict[int, int]:
        mapping = self.port_mappings.get(container_name, {})
        return {int(p): int(mapping[int(p)]) for p in container_ports if int(p) in mapping}

    async def logs(self, container_name: str, *, tail: int = 200, timestamps: bool = False) -> str:
        self.log_calls.append({"container_name": container_name, "tail": tail, "timestamps": timestamps})
        if self.fail_next_logs:
            self.fail_next_logs = False
            raise GatewayError(502, "container_runtime_error", "获取容器日志失败")
        return self.log_outputs.get(container_name, "")

    async def list_images(self) -> list[dict[str, str]]:
        return list(self.images_list)

    async def pull_image(self, image: str) -> None:
        if self.fail_next_pull:
            self.fail_next_pull = False
            raise GatewayError(502, "container_runtime_error", "拉取镜像失败")
        self.pulled_images.append(image)


def _create_container_app(
    monkeypatch: pytest.MonkeyPatch,
    *,
    allowlist: str = "alpine:3.20,ghcr.io/org/*",
    cpu_cores: float = 8.0,
    memory_mib: int = 16384,
    cpu_reserve: float = 2.0,
    mem_reserve: int = 4096,
    max_per_key: int = 5,
    run_user: str = "",
    capacity_none: bool = False,
):
    monkeypatch.setenv("CONTAINER_ENABLED", "true")
    monkeypatch.setenv("CONTAINER_IMAGE_ALLOWLIST", allowlist)
    monkeypatch.setenv("CONTAINER_HOST_CPU_RESERVE_CORES", str(cpu_reserve))
    monkeypatch.setenv("CONTAINER_HOST_MEMORY_RESERVE_MIB", str(mem_reserve))
    monkeypatch.setenv("CONTAINER_MAX_RUNNING_PER_KEY", str(max_per_key))
    monkeypatch.setenv("CONTAINER_RUN_USER", run_user)
    reset_settings_cache()
    cfg = load_settings()
    fake = FakeContainerRuntime()
    cap_fn = (lambda: None) if capacity_none else (lambda: {"cpu_cores": cpu_cores, "memory_mib": memory_mib})
    app = create_app(cfg, container_runtime=fake, host_capacity_provider=cap_fn)
    return app, fake, cfg


def test_containers_disabled_and_permissions(temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Default CONTAINER_ENABLED=false -> 503 containers_disabled & manager is None
    reset_settings_cache()
    default_cfg = load_settings()
    assert default_cfg.container_enabled is False
    disabled_app = create_app(default_cfg)
    assert disabled_app.state.container_manager is None

    with TestClient(disabled_app) as tc:
        db: Database = tc.app.state.db
        _, adm_tok = make_key(db, name="adm", scopes=["admin"])
        _, ct_tok = make_key(db, name="ct", scopes=["containers"])
        assert tc.get("/v1/containers", headers={"Authorization": f"Bearer {ct_tok}"}).status_code == 503
        assert (
            tc.get("/v1/containers", headers={"Authorization": f"Bearer {ct_tok}"}).json()["error"]["code"]
            == "containers_disabled"
        )
        assert (
            tc.post(
                "/v1/containers",
                headers={"Authorization": f"Bearer {ct_tok}"},
                json={"name": "c1", "image": "alpine:3.20"},
            ).status_code
            == 503
        )
        assert tc.get("/v1/admin/containers", headers={"Authorization": f"Bearer {adm_tok}"}).status_code == 503
        assert tc.get("/v1/admin/audit", headers={"Authorization": f"Bearer {adm_tok}"}).status_code == 503

    # Enabled: check scopes, cross-key 404 isolation, and SSO scope boundaries
    app, _, _ = _create_container_app(monkeypatch)
    with TestClient(app) as tc:
        db = tc.app.state.db
        _, no_scope_tok = make_key(db, name="blender-only", scopes=["blender"])
        _, tok_a = make_key(db, name="ct-a", scopes=["containers"])
        _, tok_b = make_key(db, name="ct-b", scopes=["containers"])
        _, tok_adm = make_key(db, name="adm", scopes=["admin"])

        h_no = {"Authorization": f"Bearer {no_scope_tok}"}
        h_a = {"Authorization": f"Bearer {tok_a}"}
        h_b = {"Authorization": f"Bearer {tok_b}"}
        h_adm = {"Authorization": f"Bearer {tok_adm}"}

        assert tc.get("/v1/containers", headers=h_no).status_code == 403
        assert tc.get("/v1/containers", headers=h_no).json()["error"]["code"] == "insufficient_scope"

        created = tc.post("/v1/containers", headers=h_a, json={"name": "box-a", "image": "alpine:3.20"})
        assert created.status_code == 201
        cid = created.json()["id"]

        # Non-admin cannot view all=true or touch another key's container (404)
        assert tc.get("/v1/containers?all=true", headers=h_b).status_code == 403
        assert tc.get(f"/v1/containers/{cid}", headers=h_b).status_code == 404
        assert tc.patch(f"/v1/containers/{cid}", headers=h_b, json={"name": "hijack"}).status_code == 404
        assert tc.post(f"/v1/containers/{cid}/start", headers=h_b).status_code == 404
        assert tc.post(f"/v1/containers/{cid}/stop", headers=h_b).status_code == 404
        assert tc.post(f"/v1/containers/{cid}/destroy", headers=h_b).status_code == 404

        # Admin can view all and fetch any container
        assert tc.get("/v1/containers?all=true", headers=h_adm).json()["total"] == 1
        assert tc.get(f"/v1/containers/{cid}", headers=h_adm).status_code == 200

        # Non-admin SSO user still cannot self-create a key with containers scope
        h_sso_user = {
            "X-Authentik-Uid": "u-ct-1",
            "X-Authentik-Username": "user1",
            "X-Authentik-Groups": "family",
        }
        _, seed_tok = make_key(db, name="seed", scopes=["blender"])
        assert tc.post("/v1/sso/keys/bind", headers=h_sso_user, json={"api_key": seed_tok}).status_code == 200
        assert (
            tc.post(
                "/v1/sso/keys",
                headers=h_sso_user,
                json={"name": "want-ct", "scopes": ["containers"]},
            ).status_code
            == 403
        )

        # Admin SSO user can grant containers scope
        h_sso_adm = {
            "X-Authentik-Uid": "u-ct-adm",
            "X-Authentik-Username": "adm1",
            "X-Authentik-Groups": "admins",
        }
        granted = tc.post(
            "/v1/sso/admin/keys",
            headers=h_sso_adm,
            json={"name": "granted-ct", "scopes": ["containers"], "owner_id": "u-ct-1"},
        )
        assert granted.status_code == 201
        assert granted.json()["scopes"] == ["containers"]

        # Admin UI includes containers scope checkbox
        html = tc.get("/admin").text
        assert 'value="containers"' in html


def test_container_registration_validation_and_patch(temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Empty allowlist denies all images
    app_empty, fake_empty, _ = _create_container_app(monkeypatch, allowlist="")
    with TestClient(app_empty) as tc:
        db: Database = tc.app.state.db
        _, tok = make_key(db, name="k", scopes=["containers"])
        r = tc.post(
            "/v1/containers",
            headers={"Authorization": f"Bearer {tok}"},
            json={"name": "c", "image": "alpine:3.20"},
        )
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "image_not_allowed"
        assert fake_empty.run_specs == []

    app, fake, _ = _create_container_app(monkeypatch, allowlist="alpine:3.20, ghcr.io/myorg/*")
    with TestClient(app) as tc:
        db = tc.app.state.db
        _, tok1 = make_key(db, name="k1", scopes=["containers"])
        _, tok2 = make_key(db, name="k2", scopes=["containers"])
        h1 = {"Authorization": f"Bearer {tok1}"}
        h2 = {"Authorization": f"Bearer {tok2}"}

        # Disallowed image
        assert tc.post("/v1/containers", headers=h1, json={"name": "c", "image": "ubuntu:24.04"}).status_code == 400

        # Invalid field validations
        bad_payloads = [
            {"name": "c", "image": "--privileged"},
            {"name": "c", "image": "-v"},
            {"name": "c", "image": "alpine:3.20", "cpu_cores": 0.01},
            {"name": "c", "image": "alpine:3.20", "memory_mib": 16},
            {"name": "c", "image": "alpine:3.20", "volumes": [{"name": "v1", "mount_path": "/etc"}]},
            {"name": "c", "image": "alpine:3.20", "volumes": [{"name": "v1", "mount_path": "/etc/ssl"}]},
            {"name": "c", "image": "alpine:3.20", "volumes": [{"name": "v1", "mount_path": "/var/run/docker.sock"}]},
            {"name": "c", "image": "alpine:3.20", "volumes": [{"name": "v1", "mount_path": "/"}]},
            {"name": "c", "image": "alpine:3.20", "env": {"1BAD": "x"}},
            {"name": "c", "image": "alpine:3.20", "env": {"OK": "bad\nline"}},
            {"name": "c", "image": "alpine:3.20", "command": ["echo\nhi"]},
            {"name": "c", "image": "alpine:3.20", "working_dir": "relative/path"},
            {"name": "c", "image": "alpine:3.20", "working_dir": "/work/../etc"},
            {"name": "c", "image": "alpine:3.20", "extra_field": 123},
        ]
        for payload in bad_payloads:
            assert tc.post("/v1/containers", headers=h1, json=payload).status_code == 422

        # Register with prefix-matched image & secret env
        created = tc.post(
            "/v1/containers",
            headers=h1,
            json={
                "name": "worker-1",
                "image": "ghcr.io/myorg/runner:latest",
                "command": ["python3"],
                "args": ["-u", "run.py"],
                "working_dir": "/workspace",
                "env": {"API_SECRET": "super-secret-value", "MODE": "test"},
                "volumes": [{"name": "data", "mount_path": "/workspace", "read_only": False}],
                "cpu_cores": 1.5,
                "memory_mib": 1024,
                "vram_budget_mib": 4096,
            },
        )
        assert created.status_code == 201
        cdata = created.json()
        assert cdata["env_keys"] == ["API_SECRET", "MODE"]
        assert "super-secret-value" not in created.text
        assert "env" not in cdata
        assert fake.run_specs == []

        # Duplicate name under same key -> 409; same name under different key -> 201
        dup = tc.post("/v1/containers", headers=h1, json={"name": "worker-1", "image": "alpine:3.20"})
        assert dup.status_code == 409
        assert dup.json()["error"]["code"] == "container_name_exists"
        assert tc.post("/v1/containers", headers=h2, json={"name": "worker-1", "image": "alpine:3.20"}).status_code == 201

        # Patch stopped container
        patched = tc.patch(
            f"/v1/containers/{cdata['id']}",
            headers=h1,
            json={"name": "worker-renamed", "image": "alpine:3.20", "clear_vram_budget": True},
        )
        assert patched.status_code == 200
        assert patched.json()["name"] == "worker-renamed"
        assert patched.json()["image"] == "alpine:3.20"
        assert patched.json()["vram_budget_mib"] is None
        assert tc.patch(f"/v1/containers/{cdata['id']}", headers=h1, json={"image": "--privileged"}).status_code == 422

        # Cannot patch while running
        assert tc.post(f"/v1/containers/{cdata['id']}/start", headers=h1).status_code == 200
        running_patch = tc.patch(f"/v1/containers/{cdata['id']}", headers=h1, json={"name": "nope"})
        assert running_patch.status_code == 409
        assert running_patch.json()["error"]["code"] == "container_running"


def test_container_lifecycle_docker_argv_volumes_symlinks_and_audit(
    temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, fake, cfg = _create_container_app(monkeypatch, run_user="1000:1000")
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, tok = make_key(db, name="k", scopes=["containers"])
        _, adm_tok = make_key(db, name="adm", scopes=["admin"])
        h = {"Authorization": f"Bearer {tok}"}
        h_adm = {"Authorization": f"Bearer {adm_tok}"}

        created = tc.post(
            "/v1/containers",
            headers=h,
            json={
                "name": "sec-test",
                "image": "alpine:3.20",
                "command": ["sh", "-c"],
                "args": ["sleep 60"],
                "working_dir": "/workspace",
                "env": {"MY_SECRET": "top-secret-42"},
                "volumes": [{"name": "work", "mount_path": "/workspace", "read_only": True}],
                "cpu_cores": 1.5,
                "memory_mib": 1024,
                "pids_limit": 256,
                "shm_size_mib": 128,
            },
        )
        assert created.status_code == 201
        cid = created.json()["id"]

        started = tc.post(f"/v1/containers/{cid}/start", headers=h)
        assert started.status_code == 200
        assert started.json()["actual_state"] == "running"
        assert len(fake.run_argvs) == 1

        argv = fake.run_argvs[0]
        assert "managed_by=gpu-gateway" in argv
        assert f"gw_container_id={cid}" in argv
        assert "--cap-drop=ALL" in argv
        assert "--security-opt=no-new-privileges" in argv
        assert "--network" in argv and argv[argv.index("--network") + 1] == "none"
        assert "--cpus" in argv and argv[argv.index("--cpus") + 1] == "1.5"
        assert "--memory" in argv and argv[argv.index("--memory") + 1] == "1024m"
        assert "--memory-swap" in argv and argv[argv.index("--memory-swap") + 1] == "1024m"
        assert "--pids-limit" in argv and argv[argv.index("--pids-limit") + 1] == "256"
        assert "--shm-size" in argv and argv[argv.index("--shm-size") + 1] == "128m"
        assert "--pull=never" in argv
        assert "--user" in argv and argv[argv.index("--user") + 1] == "1000:1000"
        assert "--env-file" in argv
        assert "top-secret-42" not in " ".join(argv)
        assert "MY_SECRET=top-secret-42" in fake.captured_env_files[cid]

        env_file_path = Path(argv[argv.index("--env-file") + 1])
        assert stat.S_IMODE(os.stat(env_file_path).st_mode) == 0o600

        vol_host_dir = cfg.container_volumes_dir / cid / "work"
        assert vol_host_dir.is_dir()
        assert f"{vol_host_dir.resolve()}:/workspace:ro" in argv

        # Start is idempotent
        assert tc.post(f"/v1/containers/{cid}/start", headers=h).status_code == 200
        assert len(fake.run_argvs) == 1

        # Stop cleans runtime env dir and stops/removes container
        stopped = tc.post(f"/v1/containers/{cid}/stop", headers=h)
        assert stopped.status_code == 200
        assert stopped.json()["actual_state"] == "stopped"
        assert not (cfg.container_runtime_dir / cid).exists()
        assert tc.post(f"/v1/containers/{cid}/stop", headers=h).status_code == 200

        # Destroy with remove_volumes=false preserves volume data; create outside file + symlink inside volume
        (vol_host_dir / "output.txt").write_text("keep-me", encoding="utf-8")
        outside = cfg.data_dir / "do_not_delete.txt"
        outside.write_text("safe", encoding="utf-8")
        os.symlink(outside, vol_host_dir / "bad_link.txt")

        destroyed_keep = tc.post(f"/v1/containers/{cid}/destroy", headers=h, json={"remove_volumes": False})
        assert destroyed_keep.status_code == 200
        assert destroyed_keep.json()["actual_state"] == "destroyed"
        assert (vol_host_dir / "output.txt").is_file()

        # Destroy again with remove_volumes=true removes volume safely without following symlink
        destroyed_rm = tc.post(f"/v1/containers/{cid}/destroy", headers=h, json={"remove_volumes": True})
        assert destroyed_rm.status_code == 200
        assert not (cfg.container_volumes_dir / cid).exists()
        assert outside.read_text(encoding="utf-8") == "safe"

        # Destroyed container rejects start/stop/patch with 409 container_destroyed
        assert tc.post(f"/v1/containers/{cid}/start", headers=h).json()["error"]["code"] == "container_destroyed"
        assert tc.post(f"/v1/containers/{cid}/stop", headers=h).json()["error"]["code"] == "container_destroyed"
        assert tc.patch(f"/v1/containers/{cid}", headers=h, json={"name": "x"}).json()["error"]["code"] == "container_destroyed"

        # Audit log & admin container listing
        aud = tc.get(f"/v1/admin/audit?target_id={cid}", headers=h_adm)
        assert aud.status_code == 200
        actions = {e["action"] for e in aud.json()["items"]}
        assert {"container.register", "container.start", "container.stop", "container.destroy"}.issubset(actions)
        assert "top-secret-42" not in aud.text

        adm_list = tc.get("/v1/admin/containers", headers=h_adm)
        assert adm_list.status_code == 200
        assert adm_list.json()["total"] == 1


def test_container_cpu_ram_limits_and_per_key_limit(temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, _, _ = _create_container_app(
        monkeypatch,
        cpu_cores=6.0,
        memory_mib=6144,
        cpu_reserve=2.0,
        mem_reserve=4096,
        max_per_key=2,
    )
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, tok = make_key(db, name="k", scopes=["containers"])
        h = {"Authorization": f"Bearer {tok}"}

        c1 = tc.post(
            "/v1/containers",
            headers=h,
            json={"name": "c1", "image": "alpine:3.20", "cpu_cores": 3.0, "memory_mib": 1536},
        ).json()["id"]
        c2 = tc.post(
            "/v1/containers",
            headers=h,
            json={"name": "c2", "image": "alpine:3.20", "cpu_cores": 2.0, "memory_mib": 512},
        ).json()["id"]
        c3 = tc.post(
            "/v1/containers",
            headers=h,
            json={"name": "c3", "image": "alpine:3.20", "cpu_cores": 1.0, "memory_mib": 1024},
        ).json()["id"]

        assert tc.post(f"/v1/containers/{c1}/start", headers=h).status_code == 200
        # Exceeds CPU (3+2+2 > 6)
        r_cpu = tc.post(f"/v1/containers/{c2}/start", headers=h)
        assert r_cpu.status_code == 409
        assert r_cpu.json()["error"]["code"] == "insufficient_resources"
        # Exceeds RAM (1536+1024+4096 > 6144)
        r_ram = tc.post(f"/v1/containers/{c3}/start", headers=h)
        assert r_ram.status_code == 409
        assert r_ram.json()["error"]["code"] == "insufficient_resources"

        # Stop c1 frees resources so c2 can start
        assert tc.post(f"/v1/containers/{c1}/stop", headers=h).status_code == 200
        assert tc.post(f"/v1/containers/{c2}/start", headers=h).status_code == 200
        assert tc.post(f"/v1/containers/{c2}/stop", headers=h).status_code == 200

        # Test per-key limit (max_per_key=2) with small containers
        s1 = tc.post("/v1/containers", headers=h, json={"name": "s1", "image": "alpine:3.20", "cpu_cores": 0.5, "memory_mib": 128}).json()["id"]
        s2 = tc.post("/v1/containers", headers=h, json={"name": "s2", "image": "alpine:3.20", "cpu_cores": 0.5, "memory_mib": 128}).json()["id"]
        s3 = tc.post("/v1/containers", headers=h, json={"name": "s3", "image": "alpine:3.20", "cpu_cores": 0.5, "memory_mib": 128}).json()["id"]
        assert tc.post(f"/v1/containers/{s1}/start", headers=h).status_code == 200
        assert tc.post(f"/v1/containers/{s2}/start", headers=h).status_code == 200
        r_lim = tc.post(f"/v1/containers/{s3}/start", headers=h)
        assert r_lim.status_code == 409
        assert r_lim.json()["error"]["code"] == "container_limit_exceeded"

    # Unavailable host capacity -> 503 host_capacity_unavailable
    app_nocap, _, _ = _create_container_app(monkeypatch, capacity_none=True)
    with TestClient(app_nocap) as tc:
        db = tc.app.state.db
        _, tok = make_key(db, name="k", scopes=["containers"])
        h = {"Authorization": f"Bearer {tok}"}
        cid = tc.post("/v1/containers", headers=h, json={"name": "x", "image": "alpine:3.20"}).json()["id"]
        r_nocap = tc.post(f"/v1/containers/{cid}/start", headers=h)
        assert r_nocap.status_code == 503
        assert r_nocap.json()["error"]["code"] == "host_capacity_unavailable"


def test_container_gpu_exclusive_arbiter_billing_and_non_gpu_coexistence(
    temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, fake, _ = _create_container_app(monkeypatch)
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        key_rec, tok = make_key(
            db,
            name="gpu-ct",
            scopes=["containers"],
            gpu_seconds_limit=100,
            max_call_seconds=60,
        )
        h = {"Authorization": f"Bearer {tok}"}

        ct_gpu = tc.post(
            "/v1/containers",
            headers=h,
            json={"name": "gpu-box", "image": "alpine:3.20", "gpu_mode": "exclusive", "max_runtime_seconds": 300},
        ).json()["id"]
        ct_cpu = tc.post(
            "/v1/containers",
            headers=h,
            json={"name": "cpu-box", "image": "alpine:3.20", "gpu_mode": "none"},
        ).json()["id"]

        # Simulate GPU held by another workload (e.g., Blender)
        other_lease = tc.app.state.arbiter.try_acquire(kind="blender", key_id=key_rec.id, job_id="bl_1")
        busy_resp = tc.post(f"/v1/containers/{ct_gpu}/start", headers=h)
        assert busy_resp.status_code == 503
        assert busy_resp.json()["error"]["code"] == "gpu_busy"
        assert busy_resp.headers.get("retry-after") == "5"
        assert fake.run_specs == []

        # Non-GPU container can start concurrently without GPU lease and bills 0 GPU
        assert tc.post(f"/v1/containers/{ct_cpu}/start", headers=h).status_code == 200
        assert tc.post(f"/v1/containers/{ct_cpu}/stop", headers=h).status_code == 200
        assert db.get_key_by_id(key_rec.id).gpu_seconds_used == 0

        other_lease.release(status="succeeded", bill=False)

        # If docker run fails, lease must be released without billing
        fake.fail_next_run = True
        fail_resp = tc.post(f"/v1/containers/{ct_gpu}/start", headers=h)
        assert fail_resp.status_code == 502
        assert not tc.app.state.arbiter.is_busy
        assert db.get_key_by_id(key_rec.id).gpu_seconds_used == 0

        # Successful start acquires lease, computes effective_max_runtime_seconds=min(300, 60, 100)=60, passes --gpus all
        ok_resp = tc.post(f"/v1/containers/{ct_gpu}/start", headers=h)
        assert ok_resp.status_code == 200
        assert ok_resp.json()["effective_max_runtime_seconds"] == 60
        assert "--gpus" in fake.run_argvs[-1]
        assert tc.app.state.arbiter.is_busy

        # Stop bills GPU usage and writes usage_events with kind='container'
        assert tc.post(f"/v1/containers/{ct_gpu}/stop", headers=h).status_code == 200
        assert not tc.app.state.arbiter.is_busy
        assert db.get_key_by_id(key_rec.id).gpu_seconds_used >= 1
        summary = db.get_usage_summary()
        assert "container" in summary["by_kind"]

        # Exhausted quota rejects start with 402 quota_exceeded
        db.add_key_gpu_usage(key_rec.id, 1000)
        q_resp = tc.post(f"/v1/containers/{ct_gpu}/start", headers=h)
        assert q_resp.status_code == 402
        assert q_resp.json()["error"]["code"] == "quota_exceeded"


def test_container_batch_actions(temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, _, _ = _create_container_app(monkeypatch)
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, tok_a = make_key(db, name="a", scopes=["containers"])
        _, tok_b = make_key(db, name="b", scopes=["containers"])
        h_a = {"Authorization": f"Bearer {tok_a}"}
        h_b = {"Authorization": f"Bearer {tok_b}"}

        c1 = tc.post("/v1/containers", headers=h_a, json={"name": "b1", "image": "alpine:3.20"}).json()["id"]
        c2 = tc.post("/v1/containers", headers=h_a, json={"name": "b2", "image": "alpine:3.20"}).json()["id"]
        cb = tc.post("/v1/containers", headers=h_b, json={"name": "other", "image": "alpine:3.20"}).json()["id"]

        b_start = tc.post(
            "/v1/containers/batch",
            headers=h_a,
            json={"action": "start", "container_ids": [c1, c2], "best_effort": True},
        )
        assert b_start.status_code == 200
        assert b_start.json()["ok"] is True
        assert all(item["ok"] and item["container"]["actual_state"] == "running" for item in b_start.json()["results"])

        b_restart = tc.post(
            "/v1/containers/batch",
            headers=h_a,
            json={"action": "restart", "container_ids": [c1], "best_effort": True},
        )
        assert b_restart.status_code == 200
        assert b_restart.json()["results"][0]["container"]["actual_state"] == "running"

        # best_effort=True continues past inaccessible/missing items
        b_partial = tc.post(
            "/v1/containers/batch",
            headers=h_a,
            json={"action": "stop", "container_ids": [c1, cb, c2], "best_effort": True},
        )
        assert b_partial.status_code == 200
        assert b_partial.json()["ok"] is False
        res = b_partial.json()["results"]
        assert len(res) == 3
        assert res[0]["ok"] is True
        assert res[1]["ok"] is False and res[1]["error"]["code"] == "not_found"
        assert res[2]["ok"] is True

        # best_effort=False aborts at first failure
        b_abort = tc.post(
            "/v1/containers/batch",
            headers=h_a,
            json={"action": "destroy", "container_ids": [c1, "ct_missing", c2], "best_effort": False},
        )
        assert b_abort.status_code == 200
        assert b_abort.json()["ok"] is False
        assert len(b_abort.json()["results"]) == 2
        assert tc.get(f"/v1/containers/{c2}", headers=h_a).json()["actual_state"] != "destroyed"


def test_container_idempotency_key_lifecycle_and_errors(
    temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTAINER_ENABLED", "true")
    monkeypatch.setenv("CONTAINER_IMAGE_ALLOWLIST", "alpine:3.20")
    monkeypatch.setenv("CONTAINER_IDEMPOTENCY_TTL_SECONDS", "60")
    reset_settings_cache()
    cfg = load_settings()
    clock = [datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)]
    fake = FakeContainerRuntime()
    app = create_app(
        cfg,
        container_runtime=fake,
        host_capacity_provider=lambda: {"cpu_cores": 8.0, "memory_mib": 16384},
        now_fn=lambda: clock[0],
    )

    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        key_a, tok_a = make_key(db, name="idem-a", scopes=["containers"])
        _, tok_b = make_key(db, name="idem-b", scopes=["containers"])
        h_a = {"Authorization": f"Bearer {tok_a}"}
        h_b = {"Authorization": f"Bearer {tok_b}"}

        # 1. Invalid Idempotency-Key format -> 400
        for bad_idem in ("", "bad key!", "x" * 129):
            r_bad = tc.post(
                "/v1/containers",
                headers={**h_a, "Idempotency-Key": bad_idem},
                json={"name": "bad", "image": "alpine:3.20"},
            )
            assert r_bad.status_code == 400
            assert r_bad.json()["error"]["code"] == "invalid_request"

        # 2. Register with Idempotency-Key -> 201, replay -> 201 + Idempotent-Replayed: true
        reg_body = {"name": "idem-box", "image": "alpine:3.20", "env": {"SECRET": "never-leak-this"}}
        r1 = tc.post(
            "/v1/containers",
            headers={**h_a, "Idempotency-Key": "reg-001"},
            json=reg_body,
        )
        assert r1.status_code == 201
        assert "idempotent-replayed" not in {k.lower() for k in r1.headers}
        cid = r1.json()["id"]

        # Verify env plaintext never stored in idempotency_keys table
        conn = db._get_conn()
        row = conn.execute(
            "SELECT * FROM idempotency_keys WHERE key_id = ? AND idempotency_key = ?",
            (key_a.id, "reg-001"),
        ).fetchone()
        assert row is not None
        assert "never-leak-this" not in (row["response_json"] or "")

        # Same body (with different key order) replays 201
        r1_replay = tc.post(
            "/v1/containers",
            headers={**h_a, "Idempotency-Key": "reg-001", "Content-Type": "application/json"},
            content=json.dumps({"env": {"SECRET": "never-leak-this"}, "image": "alpine:3.20", "name": "idem-box"}),
        )
        assert r1_replay.status_code == 201
        assert r1_replay.headers.get("Idempotent-Replayed") == "true"
        assert r1_replay.json()["id"] == cid

        # Conflict when payload differs
        r1_conflict = tc.post(
            "/v1/containers",
            headers={**h_a, "Idempotency-Key": "reg-001"},
            json={"name": "idem-box-other", "image": "alpine:3.20"},
        )
        assert r1_conflict.status_code == 409
        assert r1_conflict.json()["error"]["code"] == "idempotency_key_conflict"

        # Different API key using same Idempotency-Key works independently
        r_b = tc.post(
            "/v1/containers",
            headers={**h_b, "Idempotency-Key": "reg-001"},
            json={"name": "idem-box", "image": "alpine:3.20"},
        )
        assert r_b.status_code == 201
        assert r_b.json()["id"] != cid

        # 3. PATCH idempotency
        p1 = tc.patch(
            f"/v1/containers/{cid}",
            headers={**h_a, "Idempotency-Key": "patch-001"},
            json={"name": "idem-renamed"},
        )
        assert p1.status_code == 200
        p2 = tc.patch(
            f"/v1/containers/{cid}",
            headers={**h_a, "Idempotency-Key": "patch-001"},
            json={"name": "idem-renamed"},
        )
        assert p2.status_code == 200
        assert p2.headers.get("Idempotent-Replayed") == "true"
        assert p2.json()["name"] == "idem-renamed"

        # 4. Failed execution deletes pending record so retry with same Idempotency-Key succeeds
        fake.fail_next_run = True
        s_fail = tc.post(f"/v1/containers/{cid}/start", headers={**h_a, "Idempotency-Key": "start-001"})
        assert s_fail.status_code == 502
        s_ok = tc.post(f"/v1/containers/{cid}/start", headers={**h_a, "Idempotency-Key": "start-001"})
        assert s_ok.status_code == 200
        assert s_ok.json()["actual_state"] == "running"
        assert len(fake.run_specs) == 2  # 1 failed + 1 succeeded

        s_replay = tc.post(f"/v1/containers/{cid}/start", headers={**h_a, "Idempotency-Key": "start-001"})
        assert s_replay.status_code == 200
        assert s_replay.headers.get("Idempotent-Replayed") == "true"
        assert len(fake.run_specs) == 2

        # 5. Stop, batch, and destroy (empty body) support idempotency
        st1 = tc.post(f"/v1/containers/{cid}/stop", headers={**h_a, "Idempotency-Key": "stop-001"})
        assert st1.status_code == 200
        st2 = tc.post(f"/v1/containers/{cid}/stop", headers={**h_a, "Idempotency-Key": "stop-001"})
        assert st2.status_code == 200
        assert st2.headers.get("Idempotent-Replayed") == "true"

        ba1 = tc.post(
            "/v1/containers/batch",
            headers={**h_a, "Idempotency-Key": "batch-001"},
            json={"action": "start", "container_ids": [cid], "best_effort": True},
        )
        assert ba1.status_code == 200
        ba2 = tc.post(
            "/v1/containers/batch",
            headers={**h_a, "Idempotency-Key": "batch-001"},
            json={"action": "start", "container_ids": [cid], "best_effort": True},
        )
        assert ba2.status_code == 200
        assert ba2.headers.get("Idempotent-Replayed") == "true"

        ds1 = tc.post(f"/v1/containers/{cid}/destroy", headers={**h_a, "Idempotency-Key": "destroy-001"})
        assert ds1.status_code == 200
        assert ds1.json()["actual_state"] == "destroyed"
        ds2 = tc.post(f"/v1/containers/{cid}/destroy", headers={**h_a, "Idempotency-Key": "destroy-001"})
        assert ds2.status_code == 200
        assert ds2.headers.get("Idempotent-Replayed") == "true"

        # 6. Simulated pending concurrent request -> 409 idempotency_in_progress + Retry-After: 1
        canon = json.dumps(
            {"method": "POST", "path": "/v1/containers", "body": {"name": "conc", "image": "alpine:3.20"}},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        req_hash = hashlib.sha256(canon.encode("utf-8")).hexdigest()
        outcome, _ = db.begin_idempotency(
            key_id=key_a.id,
            idempotency_key="pending-001",
            method="POST",
            path="/v1/containers",
            request_hash=req_hash,
            ttl_seconds=60,
            now=clock[0],
        )
        assert outcome == "acquired"
        r_prog = tc.post(
            "/v1/containers",
            headers={**h_a, "Idempotency-Key": "pending-001"},
            json={"name": "conc", "image": "alpine:3.20"},
        )
        assert r_prog.status_code == 409
        assert r_prog.json()["error"]["code"] == "idempotency_in_progress"
        assert r_prog.headers.get("retry-after") == "1"

        # 7. TTL expiration cleans up & allows reusing the same Idempotency-Key as a new request
        clock[0] = clock[0] + timedelta(seconds=65)
        asyncio.run(tc.app.state.container_manager.reconcile_once())
        assert db.cleanup_expired_idempotency_keys(now=clock[0]) == 0
        r_after_ttl = tc.post(
            "/v1/containers",
            headers={**h_a, "Idempotency-Key": "reg-001"},
            json={"name": "idem-fresh-after-ttl", "image": "alpine:3.20"},
        )
        assert r_after_ttl.status_code == 201
        assert "idempotent-replayed" not in {k.lower() for k in r_after_ttl.headers}

    # 8. TTL <= 0 disables TTL cleanup while preserving idempotency
    monkeypatch.setenv("CONTAINER_IDEMPOTENCY_TTL_SECONDS", "0")
    reset_settings_cache()
    cfg_nottl = load_settings()
    app_nottl = create_app(
        cfg_nottl,
        container_runtime=FakeContainerRuntime(),
        host_capacity_provider=lambda: {"cpu_cores": 8.0, "memory_mib": 16384},
        now_fn=lambda: clock[0],
    )
    with TestClient(app_nottl) as tc:
        db2: Database = tc.app.state.db
        _, tok2 = make_key(db2, name="k-nottl", scopes=["containers"])
        h2 = {"Authorization": f"Bearer {tok2}"}
        x1 = tc.post("/v1/containers", headers={**h2, "Idempotency-Key": "forever-1"}, json={"name": "f1", "image": "alpine:3.20"})
        assert x1.status_code == 201
        clock[0] = clock[0] + timedelta(days=30)
        asyncio.run(tc.app.state.container_manager.reconcile_once())
        x2 = tc.post("/v1/containers", headers={**h2, "Idempotency-Key": "forever-1"}, json={"name": "f1", "image": "alpine:3.20"})
        assert x2.status_code == 201
        assert x2.headers.get("Idempotent-Replayed") == "true"


def test_container_volume_quota_prestart_rejection(
    temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTAINER_ENABLED", "true")
    monkeypatch.setenv("CONTAINER_IMAGE_ALLOWLIST", "alpine:3.20")
    monkeypatch.setenv("CONTAINER_VOLUME_QUOTA_MIB", "1")
    reset_settings_cache()
    cfg = load_settings()
    fake = FakeContainerRuntime()
    app = create_app(
        cfg,
        container_runtime=fake,
        host_capacity_provider=lambda: {"cpu_cores": 8.0, "memory_mib": 16384},
    )

    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, tok = make_key(db, name="vq", scopes=["containers"])
        h = {"Authorization": f"Bearer {tok}"}

        c = tc.post(
            "/v1/containers",
            headers=h,
            json={
                "name": "vq-box",
                "image": "alpine:3.20",
                "volumes": [{"name": "data", "mount_path": "/data"}],
            },
        ).json()
        cid = c["id"]
        vol_dir = cfg.container_volumes_dir / cid / "data"
        vol_dir.mkdir(parents=True, exist_ok=True)

        # Symlink pointing to a huge outside file must NOT inflate volume measurement
        outside_huge = cfg.data_dir / "huge_outside.bin"
        outside_huge.write_bytes(b"x" * (2 * 1024 * 1024))
        os.symlink(outside_huge, vol_dir / "link.bin")
        (vol_dir / "small.bin").write_bytes(b"a" * 1024)

        ok_start = tc.post(f"/v1/containers/{cid}/start", headers=h)
        assert ok_start.status_code == 200
        assert tc.post(f"/v1/containers/{cid}/stop", headers=h).status_code == 200

        # Regular files exceeding 1 MiB -> 409 volume_quota_exceeded before docker run
        (vol_dir / "big.bin").write_bytes(b"b" * (1024 * 1024 + 1))
        before_runs = len(fake.run_specs)
        bad_start = tc.post(f"/v1/containers/{cid}/start", headers=h)
        assert bad_start.status_code == 409
        assert bad_start.json()["error"]["code"] == "volume_quota_exceeded"
        assert len(fake.run_specs) == before_runs
