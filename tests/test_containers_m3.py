from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import load_settings, reset_settings_cache
from app.containers import DockerRuntime
from app.db import Database
from app.main import create_app
from tests.conftest import make_key
from tests.test_containers import FakeContainerRuntime


def _sso_headers(uid: str, username: str, groups: str = "users") -> dict[str, str]:
    return {
        "X-Authentik-Uid": uid,
        "X-Authentik-Username": username,
        "X-Authentik-Email": f"{username}@example.com",
        "X-Authentik-Name": username.title(),
        "X-Authentik-Groups": groups,
    }


def _create_m3_app(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ports_enabled: bool = False,
    port_network: str = "gpugw-ports",
    image_pull_enabled: bool = False,
    shared_gpu_enabled: bool = False,
    shared_vram_budget_mib: int = 8192,
    allowlist: str = "alpine:3.20,ghcr.io/org/*",
    proxy_transport: httpx.AsyncBaseTransport | None = None,
    now_holder: list[datetime] | None = None,
):
    monkeypatch.setenv("CONTAINER_ENABLED", "true")
    monkeypatch.setenv("CONTAINER_IMAGE_ALLOWLIST", allowlist)
    monkeypatch.setenv("CONTAINER_PORTS_ENABLED", "true" if ports_enabled else "false")
    monkeypatch.setenv("CONTAINER_PORT_NETWORK", port_network)
    monkeypatch.setenv("CONTAINER_IMAGE_PULL_ENABLED", "true" if image_pull_enabled else "false")
    monkeypatch.setenv("CONTAINER_SHARED_GPU_ENABLED", "true" if shared_gpu_enabled else "false")
    monkeypatch.setenv("CONTAINER_SHARED_VRAM_BUDGET_MIB", str(shared_vram_budget_mib))
    monkeypatch.setenv("CONTAINER_HOST_CPU_RESERVE_CORES", "1.0")
    monkeypatch.setenv("CONTAINER_HOST_MEMORY_RESERVE_MIB", "1024")
    reset_settings_cache()
    cfg = load_settings()
    fake = FakeContainerRuntime()
    now_fn = (lambda: now_holder[0]) if now_holder is not None else None
    app = create_app(
        cfg,
        container_runtime=fake,
        container_proxy_transport=proxy_transport,
        host_capacity_provider=lambda: {"cpu_cores": 16.0, "memory_mib": 32768},
        now_fn=now_fn,
    )
    return app, fake, cfg


def test_ports_disabled_and_validation(temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, _, _ = _create_m3_app(monkeypatch, ports_enabled=False)
    with TestClient(app) as client:
        _, token = make_key(app.state.db, name="c-key", scopes=["containers"])
        headers = {"Authorization": f"Bearer {token}"}

        r = client.post(
            "/v1/containers",
            headers=headers,
            json={
                "name": "web-1",
                "image": "alpine:3.20",
                "ports": [{"container_port": 8080}],
            },
        )
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "ports_disabled"

        r_ok = client.post(
            "/v1/containers",
            headers=headers,
            json={"name": "web-1", "image": "alpine:3.20"},
        )
        assert r_ok.status_code == 201
        cid = r_ok.json()["id"]

        r_patch = client.patch(
            f"/v1/containers/{cid}",
            headers=headers,
            json={"ports": [{"container_port": 8080}]},
        )
        assert r_patch.status_code == 503
        assert r_patch.json()["error"]["code"] == "ports_disabled"

        # Invalid protocol / duplicate port / >5 ports
        r_dup = client.post(
            "/v1/containers",
            headers=headers,
            json={
                "name": "dup",
                "image": "alpine:3.20",
                "ports": [{"container_port": 80}, {"container_port": 80}],
            },
        )
        assert r_dup.status_code == 422

        r_udp = client.post(
            "/v1/containers",
            headers=headers,
            json={
                "name": "udp",
                "image": "alpine:3.20",
                "ports": [{"container_port": 80, "protocol": "udp"}],
            },
        )
        assert r_udp.status_code == 422

        r_many = client.post(
            "/v1/containers",
            headers=headers,
            json={
                "name": "many",
                "image": "alpine:3.20",
                "ports": [{"container_port": 8000 + i} for i in range(6)],
            },
        )
        assert r_many.status_code == 422


def test_container_ports_network_and_http_proxy(temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured_requests: list[dict[str, Any]] = []
    fail_proxy_next = [False]

    def handler(request: httpx.Request) -> httpx.Response:
        if fail_proxy_next[0]:
            fail_proxy_next[0] = False
            raise httpx.ConnectError("refused", request=request)
        captured_requests.append(
            {
                "method": request.method,
                "url": str(request.url),
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "body": request.content.decode("utf-8", errors="replace"),
            }
        )
        return httpx.Response(
            status_code=201,
            headers={
                "Content-Type": "application/json",
                "Location": "http://127.0.0.1:8080/items/42",
                "Connection": "close",
                "X-Upstream": "ok",
            },
            json={"echo": request.url.path, "query": request.url.query.decode("utf-8")},
        )

    transport = httpx.MockTransport(handler)
    app, fake, _ = _create_m3_app(monkeypatch, ports_enabled=True, proxy_transport=transport)

    with TestClient(app) as client:
        _, token_a = make_key(app.state.db, name="a", scopes=["containers"])
        _, token_b = make_key(app.state.db, name="b", scopes=["containers"])
        ha = {"Authorization": f"Bearer {token_a}"}
        hb = {"Authorization": f"Bearer {token_b}"}

        # Register portless container too, verify it keeps network_mode=none
        r_plain = client.post(
            "/v1/containers",
            headers=ha,
            json={"name": "plain-1", "image": "alpine:3.20"},
        )
        assert r_plain.status_code == 201
        assert client.post(f"/v1/containers/{r_plain.json()['id']}/start", headers=ha).status_code == 200
        assert "--network" in fake.run_argvs[-1]
        net_idx = fake.run_argvs[-1].index("--network")
        assert fake.run_argvs[-1][net_idx + 1] == "none"

        # Register & start container with published port
        r_reg = client.post(
            "/v1/containers",
            headers=ha,
            json={
                "name": "web-1",
                "image": "alpine:3.20",
                "ports": [{"container_port": 8080}],
            },
        )
        assert r_reg.status_code == 201
        cid = r_reg.json()["id"]
        assert r_reg.json()["assigned_ports"] == []

        # Proxy before start -> 409 container_not_running
        r_pre = client.get(f"/v1/containers/{cid}/proxy/8080/health", headers=ha)
        assert r_pre.status_code == 409
        assert r_pre.json()["error"]["code"] == "container_not_running"

        r_start = client.post(f"/v1/containers/{cid}/start", headers=ha)
        assert r_start.status_code == 200
        started = r_start.json()
        assert fake.ensured_networks == ["gpugw-ports"]
        assert len(started["assigned_ports"]) == 1
        host_port = started["assigned_ports"][0]["host_port"]
        assert started["assigned_ports"][0] == {
            "container_port": 8080,
            "host_ip": "127.0.0.1",
            "host_port": host_port,
        }

        argv = fake.run_argvs[-1]
        assert argv[argv.index("--network") + 1] == "gpugw-ports"
        pub_idx = argv.index("--publish")
        assert argv[pub_idx + 1] == "127.0.0.1::8080/tcp"
        assert pub_idx < argv.index("alpine:3.20")

        # Proxy POST without Idempotency-Key, verify header stripping and Location preserved
        r_proxy = client.post(
            f"/v1/containers/{cid}/proxy/8080/api/items?foo=bar",
            headers={
                **ha,
                "Cookie": "session=secret-cookie",
                "X-Authentik-Uid": "spoofed",
                "X-Authentik-Groups": "admins",
                "X-Gateway-SSO-Secret": "super-secret",
                "X-Custom-Header": "hello",
            },
            json={"name": "test"},
        )
        assert r_proxy.status_code == 201
        assert r_proxy.headers.get("location") == "http://127.0.0.1:8080/items/42"
        assert r_proxy.headers.get("x-upstream") == "ok"
        assert r_proxy.json() == {"echo": "/api/items", "query": "foo=bar"}
        assert len(captured_requests) == 1
        fwd = captured_requests[0]
        assert fwd["url"] == f"http://127.0.0.1:{host_port}/api/items?foo=bar"
        assert "authorization" not in fwd["headers"]
        assert "cookie" not in fwd["headers"]
        assert "x-authentik-uid" not in fwd["headers"]
        assert "x-authentik-groups" not in fwd["headers"]
        assert "x-gateway-sso-secret" not in fwd["headers"]
        assert fwd["headers"]["host"] == f"127.0.0.1:{host_port}"
        assert fwd["headers"]["x-custom-header"] == "hello"

        # Root proxy path without subpath
        r_root = client.get(f"/v1/containers/{cid}/proxy/8080", headers=ha)
        assert r_root.status_code == 201
        assert r_root.json()["echo"] == "/"

        # Unpublished port -> 404 port_not_published
        r_bad_port = client.get(f"/v1/containers/{cid}/proxy/9090", headers=ha)
        assert r_bad_port.status_code == 404
        assert r_bad_port.json()["error"]["code"] == "port_not_published"

        # Other key access -> 404
        r_other = client.get(f"/v1/containers/{cid}/proxy/8080", headers=hb)
        assert r_other.status_code == 404

        # Upstream connection error -> 502 container_proxy_error
        fail_proxy_next[0] = True
        r_err = client.get(f"/v1/containers/{cid}/proxy/8080/down", headers=ha)
        assert r_err.status_code == 502
        assert r_err.json()["error"]["code"] == "container_proxy_error"

        # Stop clears assigned_ports
        r_stop = client.post(f"/v1/containers/{cid}/stop", headers=ha)
        assert r_stop.status_code == 200
        assert r_stop.json()["assigned_ports"] == []


def test_docker_runtime_unit_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = DockerRuntime("docker")
    calls: list[list[str]] = []

    async def fake_exec(argv: list[str], *, timeout: float | None = None) -> tuple[int, str, str]:
        calls.append(argv)
        if argv[1:3] == ["network", "inspect"]:
            return 1, "", "Error: No such network"
        if argv[1:3] == ["network", "create"]:
            return 0, "net-id", ""
        if argv[1] == "port":
            if argv[3] == "8080/tcp":
                return 0, "127.0.0.1:49153\n", ""
            return 1, "", "No public port"
        if argv[1] == "images":
            return 0, "<none>:<none>\t111\t10MB\nalpine:3.20\tabc\t7.8MB\n", ""
        return 0, "", ""

    monkeypatch.setattr(runtime, "_exec", fake_exec)

    asyncio.run(runtime.ensure_network("gpugw-ports"))
    assert calls[0] == ["docker", "network", "inspect", "gpugw-ports"]
    assert calls[1] == [
        "docker",
        "network",
        "create",
        "--driver",
        "bridge",
        "--opt",
        "com.docker.network.bridge.enable_icc=false",
        "gpugw-ports",
    ]

    ports = asyncio.run(runtime.published_ports("gpugw-ct-1", [8080, 9090]))
    assert ports == {8080: 49153}

    images = asyncio.run(runtime.list_images())
    assert images == [{"image": "alpine:3.20", "id": "abc", "size": "7.8MB"}]


def test_container_logs_and_truncation(temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, fake, _ = _create_m3_app(monkeypatch)
    with TestClient(app) as client:
        _, token_a = make_key(app.state.db, name="a", scopes=["containers"])
        _, token_b = make_key(app.state.db, name="b", scopes=["containers"])
        ha = {"Authorization": f"Bearer {token_a}"}
        hb = {"Authorization": f"Bearer {token_b}"}

        r_reg = client.post("/v1/containers", headers=ha, json={"name": "log-c", "image": "alpine:3.20"})
        cid = r_reg.json()["id"]
        cname = r_reg.json()["container_name"]

        # Not running -> 409
        r_not_run = client.get(f"/v1/containers/{cid}/logs", headers=ha)
        assert r_not_run.status_code == 409
        assert r_not_run.json()["error"]["code"] == "container_not_running"

        assert client.post(f"/v1/containers/{cid}/start", headers=ha).status_code == 200
        fake.log_outputs[cname] = "line1\nline2\n"
        r_logs = client.get(f"/v1/containers/{cid}/logs?tail=50&timestamps=true", headers=ha)
        assert r_logs.status_code == 200
        data = r_logs.json()
        assert data["container_id"] == cid
        assert data["tail"] == 50
        assert data["timestamps"] is True
        assert data["truncated"] is False
        assert data["text"] == "line1\nline2\n"
        assert fake.log_calls[-1] == {"container_name": cname, "tail": 50, "timestamps": True}

        # Over 256 KiB truncates keeping tail
        big = ("A" * (300 * 1024)) + "TAIL_END"
        fake.log_outputs[cname] = big
        r_big = client.get(f"/v1/containers/{cid}/logs", headers=ha)
        assert r_big.status_code == 200
        assert r_big.json()["truncated"] is True
        assert len(r_big.json()["text"].encode("utf-8")) <= 256 * 1024
        assert r_big.json()["text"].endswith("TAIL_END")

        # Runtime failure -> 502
        fake.fail_next_logs = True
        assert client.get(f"/v1/containers/{cid}/logs", headers=ha).status_code == 502

        # Other user -> 404
        assert client.get(f"/v1/containers/{cid}/logs", headers=hb).status_code == 404


def test_admin_and_sso_images_and_audit(temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, fake, _ = _create_m3_app(monkeypatch, image_pull_enabled=False, allowlist="alpine:3.20,ghcr.io/org/*")
    fake.images_list = [
        {"image": "alpine:3.20", "id": "id1", "size": "7.8MB"},
        {"image": "untrusted:latest", "id": "id2", "size": "90MB"},
    ]

    with TestClient(app) as client:
        _, admin_tok = make_key(app.state.db, name="adm", scopes=["admin"])
        _, user_tok = make_key(app.state.db, name="usr", scopes=["containers"])
        h_adm = {"Authorization": f"Bearer {admin_tok}"}
        h_usr = {"Authorization": f"Bearer {user_tok}"}
        sso_adm = _sso_headers("uid-adm", "boss", "admins")
        sso_usr = _sso_headers("uid-usr", "alice", "users")

        # Non-admin denied
        assert client.get("/v1/admin/containers/images", headers=h_usr).status_code == 403
        assert client.get("/v1/sso/admin/containers/images", headers=sso_usr).status_code == 403
        assert client.get("/v1/sso/admin/containers", headers=sso_usr).status_code == 403
        assert client.get("/v1/sso/admin/audit", headers=sso_usr).status_code == 403

        # Image list allowed flags
        r_imgs = client.get("/v1/admin/containers/images", headers=h_adm)
        assert r_imgs.status_code == 200
        assert r_imgs.json()["items"] == [
            {"image": "alpine:3.20", "id": "id1", "size": "7.8MB", "allowed": True},
            {"image": "untrusted:latest", "id": "id2", "size": "90MB", "allowed": False},
        ]
        r_sso_imgs = client.get("/v1/sso/admin/containers/images", headers=sso_adm)
        assert r_sso_imgs.status_code == 200
        assert len(r_sso_imgs.json()["items"]) == 2

        # Pull disabled -> 503 image_pull_disabled
        r_dis = client.post(
            "/v1/admin/containers/images/pull",
            headers=h_adm,
            json={"image": "alpine:3.20"},
        )
        assert r_dis.status_code == 503
        assert r_dis.json()["error"]["code"] == "image_pull_disabled"

    # Enable pull and test allowlist + pull + audit
    app2, fake2, _ = _create_m3_app(monkeypatch, image_pull_enabled=True, allowlist="alpine:3.20,ghcr.io/org/*")
    with TestClient(app2) as client:
        _, admin_tok = make_key(app2.state.db, name="adm", scopes=["admin"])
        h_adm = {"Authorization": f"Bearer {admin_tok}"}
        sso_adm = _sso_headers("uid-adm", "boss", "admins")

        r_bad = client.post(
            "/v1/sso/admin/containers/images/pull",
            headers=sso_adm,
            json={"image": "ubuntu:24.04"},
        )
        assert r_bad.status_code == 400
        assert r_bad.json()["error"]["code"] == "image_not_allowed"
        assert fake2.pulled_images == []

        r_ok1 = client.post(
            "/v1/admin/containers/images/pull",
            headers=h_adm,
            json={"image": "ghcr.io/org/runner:v2"},
        )
        assert r_ok1.status_code == 200
        assert r_ok1.json() == {"ok": True, "image": "ghcr.io/org/runner:v2"}

        r_ok2 = client.post(
            "/v1/sso/admin/containers/images/pull",
            headers=sso_adm,
            json={"image": "alpine:3.20"},
        )
        assert r_ok2.status_code == 200
        assert fake2.pulled_images == ["ghcr.io/org/runner:v2", "alpine:3.20"]

        r_audit = client.get("/v1/sso/admin/audit?action=container.image_pull", headers=sso_adm)
        assert r_audit.status_code == 200
        events = r_audit.json()["items"]
        assert len(events) == 2
        assert {e["actor_type"] for e in events} == {"api_key", "sso"}

        r_all_ct = client.get("/v1/sso/admin/containers", headers=sso_adm)
        assert r_all_ct.status_code == 200
        assert r_all_ct.json()["total"] == 0


def test_shared_gpu_mode_and_arbitration(temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app_off, _, _ = _create_m3_app(monkeypatch, shared_gpu_enabled=False)
    with TestClient(app_off) as client:
        _, tok = make_key(app_off.state.db, name="k", scopes=["containers"])
        r_off = client.post(
            "/v1/containers",
            headers={"Authorization": f"Bearer {tok}"},
            json={"name": "s1", "image": "alpine:3.20", "gpu_mode": "shared", "vram_budget_mib": 2048},
        )
        assert r_off.status_code == 503
        assert r_off.json()["error"]["code"] == "shared_gpu_disabled"

    now_holder = [datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)]
    app, fake, _ = _create_m3_app(
        monkeypatch,
        shared_gpu_enabled=True,
        shared_vram_budget_mib=8192,
        now_holder=now_holder,
    )
    with TestClient(app) as client:
        k1, tok1 = make_key(
            app.state.db,
            name="k1",
            scopes=["containers", "blender"],
            gpu_seconds_limit=30,
            max_call_seconds=1800,
        )
        k2, tok2 = make_key(app.state.db, name="k2", scopes=["containers"], gpu_seconds_limit=3600)
        h1 = {"Authorization": f"Bearer {tok1}"}
        h2 = {"Authorization": f"Bearer {tok2}"}

        # Missing / low / over-budget vram_budget_mib rejected
        assert (
            client.post("/v1/containers", headers=h1, json={"name": "bad1", "image": "alpine:3.20", "gpu_mode": "shared"}).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/containers",
                headers=h1,
                json={"name": "bad2", "image": "alpine:3.20", "gpu_mode": "shared", "vram_budget_mib": 128},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/containers",
                headers=h1,
                json={"name": "bad3", "image": "alpine:3.20", "gpu_mode": "shared", "vram_budget_mib": 9000},
            ).status_code
            == 422
        )

        c1 = client.post(
            "/v1/containers",
            headers=h1,
            json={"name": "sh1", "image": "alpine:3.20", "gpu_mode": "shared", "vram_budget_mib": 4096},
        ).json()["id"]
        c2 = client.post(
            "/v1/containers",
            headers=h2,
            json={"name": "sh2", "image": "alpine:3.20", "gpu_mode": "shared", "vram_budget_mib": 4096},
        ).json()["id"]
        c3 = client.post(
            "/v1/containers",
            headers=h2,
            json={"name": "sh3", "image": "alpine:3.20", "gpu_mode": "shared", "vram_budget_mib": 1024},
        ).json()["id"]
        cex = client.post(
            "/v1/containers",
            headers=h2,
            json={"name": "ex1", "image": "alpine:3.20", "gpu_mode": "exclusive"},
        ).json()["id"]

        # Concurrent shared containers within budget succeed and inject --gpus all
        assert client.post(f"/v1/containers/{c1}/start", headers=h1).status_code == 200
        assert "--gpus" in fake.run_argvs[-1]
        assert client.post(f"/v1/containers/{c2}/start", headers=h2).status_code == 200
        snap = app.state.arbiter.snapshot_status()
        assert snap["busy"] is True
        assert snap["shared_vram_allocated_mib"] == 8192
        assert len(snap["shared_leases"]) == 2

        # Third shared exceeds budget -> 409 shared_vram_budget_exceeded
        r_over = client.post(f"/v1/containers/{c3}/start", headers=h2)
        assert r_over.status_code == 409
        assert r_over.json()["error"]["code"] == "shared_vram_budget_exceeded"

        # Exclusive container blocked by active shared -> 503 gpu_busy
        r_ex = client.post(f"/v1/containers/{cex}/start", headers=h2)
        assert r_ex.status_code == 503
        assert r_ex.json()["error"]["code"] == "gpu_busy"

        # Verify exclusive async acquire waits while shared leases exist, and blocks new shared (anti-starvation)
        async def _verify_wait_and_starvation() -> None:
            task = asyncio.create_task(app.state.arbiter.acquire(kind="blender", key_id=k1.id))
            await asyncio.sleep(0.02)
            assert not task.done()
            assert app.state.arbiter.waiting_count == 1
            # Anti-starvation: even if c2 stops leaving 4096 free, new shared refused while waiter exists
            await app.state.container_manager.stop_container(c2, app.state.db.get_key_by_id(k2.id))
            assert not task.done()
            with pytest.raises(Exception) as exc_info:
                app.state.arbiter.try_acquire_shared(
                    kind="container",
                    key_id=k2.id,
                    vram_budget_mib=1024,
                    budget_mib=8192,
                )
            assert getattr(exc_info.value, "code", None) == "gpu_busy"

            # Stop remaining c1 -> waiter wakes and acquires exclusive lease
            await app.state.container_manager.stop_container(c1, app.state.db.get_key_by_id(k1.id))
            ex_lease = await asyncio.wait_for(task, timeout=1.0)
            ex_lease.release(status="succeeded", bill=False)

        asyncio.run(_verify_wait_and_starvation())

        # Verify shared container progress billing + quota exhaustion auto-stop
        assert client.post(f"/v1/containers/{c1}/start", headers=h1).status_code == 200
        now_holder[0] = now_holder[0] + timedelta(seconds=35)
        asyncio.run(app.state.container_manager.check_expirations())
        c1_after = client.get(f"/v1/containers/{c1}", headers=h1).json()
        assert c1_after["actual_state"] == "stopped"
        assert c1_after["last_error_code"] == "quota_exceeded"
        assert app.state.arbiter.is_busy is False

        # Verify reconcile_startup stops running shared containers (gateway_restarted)
        assert client.post(f"/v1/containers/{c2}/start", headers=h2).status_code == 200
        app.state.container_manager._leases.clear()
        app.state.container_manager._lease_started_wall.clear()
        app.state.arbiter._shared_leases.clear()
        asyncio.run(app.state.container_manager.reconcile_startup())
        c2_after = client.get(f"/v1/containers/{c2}", headers=h2).json()
        assert c2_after["actual_state"] == "stopped"
        assert c2_after["last_error_code"] == "gateway_restarted"


def test_sso_containers_workflow_and_isolation(temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proxied: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        proxied.append({k.lower(): v for k, v in request.headers.items()})
        return httpx.Response(200, json={"ok": True, "path": request.url.path})

    app, fake, _ = _create_m3_app(
        monkeypatch,
        ports_enabled=True,
        shared_gpu_enabled=True,
        proxy_transport=httpx.MockTransport(handler),
    )

    with TestClient(app) as client:
        sso_a = _sso_headers("uid-a", "alice", "users")
        sso_b = _sso_headers("uid-b", "bob", "users")
        sso_adm = _sso_headers("uid-adm", "admin", "admins")

        # Register SSO users
        assert client.get("/v1/sso/me", headers=sso_a).status_code == 200
        assert client.get("/v1/sso/me", headers=sso_b).status_code == 200

        # Non-admin unbound -> 403 key_binding_required; admin unbound exempt
        r_unbound = client.get("/v1/sso/containers", headers=sso_a)
        assert r_unbound.status_code == 403
        assert r_unbound.json()["error"]["code"] == "key_binding_required"
        assert client.get("/v1/sso/containers", headers=sso_adm).status_code == 200

        # Create keys for A and B
        k_a_no_scope, tok_a_no_scope = make_key(app.state.db, name="a-render", scopes=["blender"])
        app.state.db.set_key_owner(k_a_no_scope.id, "uid-a")
        # No key with containers scope -> 403 insufficient_scope
        r_no_scope = client.post(
            "/v1/sso/containers",
            headers=sso_a,
            json={"name": "no-scope", "image": "alpine:3.20"},
        )
        assert r_no_scope.status_code == 403
        assert r_no_scope.json()["error"]["code"] == "insufficient_scope"

        # Single key with containers scope -> auto-selected when key_id omitted
        k_a1, _ = make_key(app.state.db, name="a-ct-1", scopes=["containers"])
        app.state.db.set_key_owner(k_a1.id, "uid-a")
        r_c1 = client.post(
            "/v1/sso/containers",
            headers=sso_a,
            json={
                "name": "a-ct-1-box",
                "image": "alpine:3.20",
                "ports": [{"container_port": 8080}],
            },
        )
        assert r_c1.status_code == 201
        cid1 = r_c1.json()["id"]
        assert r_c1.json()["key_id"] == k_a1.id

        # Second containers key for A -> omitting key_id yields 409 key_id_required
        k_a2, _ = make_key(app.state.db, name="a-ct-2", scopes=["containers"])
        app.state.db.set_key_owner(k_a2.id, "uid-a")
        r_ambig = client.post(
            "/v1/sso/containers",
            headers=sso_a,
            json={"name": "a-ct-2-box", "image": "alpine:3.20"},
        )
        assert r_ambig.status_code == 409
        assert r_ambig.json()["error"]["code"] == "key_id_required"

        # Explicit key_id succeeds; B's key_id returns 404
        k_b, _ = make_key(app.state.db, name="b-ct", scopes=["containers"])
        app.state.db.set_key_owner(k_b.id, "uid-b")
        assert (
            client.post(
                f"/v1/sso/containers?key_id={k_b.id}",
                headers=sso_a,
                json={"name": "steal", "image": "alpine:3.20"},
            ).status_code
            == 404
        )
        r_c2 = client.post(
            f"/v1/sso/containers?key_id={k_a2.id}",
            headers=sso_a,
            json={"name": "a-ct-2-box", "image": "alpine:3.20"},
        )
        assert r_c2.status_code == 201
        cid2 = r_c2.json()["id"]

        # Create B's container
        r_cb = client.post(
            "/v1/sso/containers",
            headers=sso_b,
            json={"name": "b-box", "image": "alpine:3.20"},
        )
        assert r_cb.status_code == 201
        cid_b = r_cb.json()["id"]

        # List shows only own containers for A; admin with all=true sees all 3
        r_list_a = client.get("/v1/sso/containers", headers=sso_a)
        assert r_list_a.status_code == 200
        assert {item["id"] for item in r_list_a.json()["items"]} == {cid1, cid2}
        assert client.get("/v1/sso/containers?all=true", headers=sso_a).status_code == 403
        r_list_adm = client.get("/v1/sso/containers?all=true", headers=sso_adm)
        assert r_list_adm.status_code == 200
        assert r_list_adm.json()["total"] == 3

        # Cross-key batch start for A (cid1 under k_a1, cid2 under k_a2)
        r_batch = client.post(
            "/v1/sso/containers/batch",
            headers=sso_a,
            json={"action": "start", "container_ids": [cid1, cid2], "best_effort": True},
        )
        assert r_batch.status_code == 200
        assert r_batch.json()["ok"] is True
        assert all(item["ok"] for item in r_batch.json()["results"])

        # Logs & proxy via SSO strip sensitive SSO headers
        cname1 = r_c1.json()["container_name"]
        fake.log_outputs[cname1] = "sso log ok"
        r_logs = client.get(f"/v1/sso/containers/{cid1}/logs", headers=sso_a)
        assert r_logs.status_code == 200
        assert r_logs.json()["text"] == "sso log ok"

        r_proxy = client.get(
            f"/v1/sso/containers/{cid1}/proxy/8080/ui",
            headers={**sso_a, "Cookie": "ak=secret", "X-Gateway-SSO-Secret": "s"},
        )
        assert r_proxy.status_code == 200
        assert r_proxy.json() == {"ok": True, "path": "/ui"}
        assert "x-authentik-uid" not in proxied[-1]
        assert "cookie" not in proxied[-1]
        assert "x-gateway-sso-secret" not in proxied[-1]

        # B cannot access A's containers anywhere
        assert client.get(f"/v1/sso/containers/{cid1}", headers=sso_b).status_code == 404
        assert client.patch(f"/v1/sso/containers/{cid1}", headers=sso_b, json={"name": "hack"}).status_code == 404
        assert client.post(f"/v1/sso/containers/{cid1}/stop", headers=sso_b).status_code == 404
        assert client.post(f"/v1/sso/containers/{cid1}/destroy", headers=sso_b).status_code == 404
        assert client.get(f"/v1/sso/containers/{cid1}/logs", headers=sso_b).status_code == 404
        assert client.get(f"/v1/sso/containers/{cid1}/proxy/8080/ui", headers=sso_b).status_code == 404
        r_b_batch = client.post(
            "/v1/sso/containers/batch",
            headers=sso_b,
            json={"action": "stop", "container_ids": [cid1], "best_effort": True},
        )
        assert r_b_batch.status_code == 200
        assert r_b_batch.json()["ok"] is False
        assert r_b_batch.json()["results"][0]["error"]["code"] == "not_found"

        # Non-admin non-owner cannot view sanitized shared_leases key_id in /v1/sso/overview
        # Make a shared container under B and inspect overview as A
        cid_sh = client.post(
            "/v1/sso/containers",
            headers=sso_b,
            json={"name": "b-sh", "image": "alpine:3.20", "gpu_mode": "shared", "vram_budget_mib": 1024},
        ).json()["id"]
        assert client.post(f"/v1/sso/containers/{cid_sh}/start", headers=sso_b).status_code == 200
        ov_a = client.get("/v1/sso/overview", headers=sso_a).json()
        assert len(ov_a["arbiter"]["shared_leases"]) == 1
        assert "key_id" not in ov_a["arbiter"]["shared_leases"][0]
        ov_adm = client.get("/v1/sso/overview", headers=sso_adm).json()
        assert ov_adm["arbiter"]["shared_leases"][0]["key_id"] == k_b.id

        # Admin can stop A's container via SSO
        assert client.post(f"/v1/sso/containers/{cid1}/stop", headers=sso_adm).status_code == 200

        # Audit shows sso actor_id for registration
        r_audit = client.get(f"/v1/sso/admin/audit?target_id={cid1}&action=container.register", headers=sso_adm)
        assert r_audit.status_code == 200
        assert r_audit.json()["items"][0]["actor_type"] == "sso"
        assert r_audit.json()["items"][0]["actor_id"] == "uid-a"


def test_containers_ports_columns_idempotent_migration(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_containers.db"
    db = Database(db_path)
    with db._lock:
        conn = db._get_conn()
        with conn:
            conn.executescript(
                """
                CREATE TABLE api_keys (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    key_prefix TEXT NOT NULL,
                    key_hash TEXT NOT NULL,
                    scopes TEXT NOT NULL,
                    gpu_seconds_limit INTEGER NULL,
                    gpu_seconds_used INTEGER NOT NULL DEFAULT 0,
                    max_call_seconds INTEGER NOT NULL,
                    max_queue_wait_seconds INTEGER NOT NULL,
                    max_upload_bytes INTEGER NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    last_used_at TEXT NULL,
                    revoked_at TEXT NULL
                );
                CREATE TABLE containers (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    key_id TEXT NOT NULL,
                    image TEXT NOT NULL,
                    command TEXT NOT NULL DEFAULT '[]',
                    args TEXT NOT NULL DEFAULT '[]',
                    working_dir TEXT NULL,
                    env TEXT NOT NULL DEFAULT '{}',
                    volumes TEXT NOT NULL DEFAULT '[]',
                    cpu_cores REAL NOT NULL,
                    memory_mib INTEGER NOT NULL,
                    gpu_mode TEXT NOT NULL,
                    vram_budget_mib INTEGER NULL,
                    pids_limit INTEGER NOT NULL,
                    shm_size_mib INTEGER NOT NULL,
                    max_runtime_seconds INTEGER NOT NULL,
                    effective_max_runtime_seconds INTEGER NULL,
                    desired_state TEXT NOT NULL,
                    actual_state TEXT NOT NULL,
                    container_name TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT NULL,
                    stopped_at TEXT NULL,
                    last_error_code TEXT NULL,
                    last_error_message TEXT NULL,
                    last_exit_code INTEGER NULL
                );
                INSERT INTO api_keys VALUES (
                    'key_old', 'old', 'gpuk_old', 'hash', '["containers"]',
                    3600, 0, 1800, 300, 1024, 1, '', '2026-01-01T00:00:00+00:00', NULL, NULL
                );
                INSERT INTO containers VALUES (
                    'ct_legacy00000001', 'legacy-box', 'key_old', 'alpine:3.20',
                    '[]', '[]', NULL, '{}', '[]', 1.0, 512, 'none', NULL, 128, 64, 3600,
                    NULL, 'stopped', 'stopped', 'gpugw-ct-ct_legacy00000001',
                    '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00',
                    NULL, NULL, NULL, NULL, NULL
                );
                """
            )
    db.init_schema()
    db.init_schema()
    rec = db.get_container("ct_legacy00000001")
    assert rec is not None
    assert rec.ports == []
    assert rec.assigned_ports == []
    assert rec.owner_id is None
    db.close()
