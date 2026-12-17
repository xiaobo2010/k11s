from __future__ import annotations

import json
import time

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database
from app.main import create_app
from tests.conftest import make_key


def test_comfyui_validation_success_and_error(settings: Settings, monkeypatch) -> None:
    calls: list[tuple[str, str]] = []
    systemd_actions: list[tuple[str, str]] = []
    ready_checks = {"n": 0}
    mode = {"behavior": "success"}

    async def fake_systemctl(self, action: str, service: str, timeout: float = 30.0):
        systemd_actions.append((action, service))
        return 0, "", ""

    from app.backends.systemd import SystemdController

    monkeypatch.setattr(SystemdController, "systemctl", fake_systemctl)

    async def comfy_handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/system_stats":
            ready_checks["n"] += 1
            if ready_checks["n"] == 1:
                raise httpx.ConnectError("not started yet")
            return httpx.Response(200, json={"system": {"ok": True}})
        if request.url.path == "/upload/image":
            return httpx.Response(200, json={"name": "ref.png"})
        if request.url.path == "/prompt":
            if mode["behavior"] == "node_error":
                return httpx.Response(200, json={"prompt_id": "p_err", "node_errors": {"3": "bad node"}})
            return httpx.Response(200, json={"prompt_id": "p_123"})
        if request.url.path == "/history/p_123":
            return httpx.Response(
                200,
                json={
                    "p_123": {
                        "status": {"completed": True, "status_str": "success"},
                        "outputs": {
                            "9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]},
                            "10": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]},
                        },
                    }
                },
            )
        if request.url.path == "/view":
            return httpx.Response(200, content=b"IMG_BYTES")
        if request.url.path == "/free":
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/interrupt":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    app = create_app(settings, comfyui_transport=httpx.MockTransport(comfy_handler))
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, scopes=["comfyui"], gpu_seconds_limit=300)
        headers = {"Authorization": f"Bearer {token}"}

        assert tc.post("/v1/comfyui/jobs", headers=headers, data={"workflow": "not json"}).status_code == 400
        assert tc.post("/v1/comfyui/jobs", headers=headers, data={"workflow": "{}"}).status_code == 400

        wf = {"3": {"class_type": "KSampler", "inputs": {}}}
        resp = tc.post(
            "/v1/comfyui/jobs",
            headers=headers,
            data={"workflow": json.dumps(wf)},
            files=[("files", ("ref.png", b"PNGDATA", "image/png"))],
        )
        assert resp.status_code == 202
        job_id = resp.json()["id"]

        for _ in range(60):
            job = tc.get(f"/v1/jobs/{job_id}", headers=headers).json()
            if job["status"] in ("succeeded", "failed", "canceled", "timed_out"):
                break
            time.sleep(0.03)

        assert job["status"] == "succeeded"
        assert job["prompt_id"] == "p_123"
        names = sorted(a["name"] for a in job["artifacts"])
        assert names == ["10_out.png", "out.png"]
        assert ("start", "comfyui.service") in systemd_actions
        assert ("stop", "comfyui.service") in systemd_actions
        assert ("POST", "/free") in calls

        mode["behavior"] = "node_error"
        resp2 = tc.post(
            "/v1/comfyui/jobs",
            headers=headers,
            data={"workflow": json.dumps(wf)},
        )
        job2_id = resp2.json()["id"]
        for _ in range(60):
            job2 = tc.get(f"/v1/jobs/{job2_id}", headers=headers).json()
            if job2["status"] in ("succeeded", "failed", "canceled", "timed_out"):
                break
            time.sleep(0.03)
        assert job2["status"] == "failed"
        assert job2["error"]["code"] == "comfyui_node_error"


def test_comfyui_streaming_download_partial_cleanup_and_path_safety(settings: Settings, monkeypatch) -> None:
    from app.backends.systemd import SystemdController

    async def fake_systemctl(self, action: str, service: str, timeout: float = 30.0):
        return 0, "", ""

    monkeypatch.setattr(SystemdController, "systemctl", fake_systemctl)

    mode = {"case": "bad_path"}

    async def comfy_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/system_stats":
            return httpx.Response(200, json={"system": {"ok": True}})
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": f"p_{mode['case']}"})
        if request.url.path.startswith("/history/"):
            pid = request.url.path.rsplit("/", 1)[-1]
            filename = "../escape.png" if mode["case"] == "bad_path" else "video.mp4"
            return httpx.Response(
                200,
                json={
                    pid: {
                        "status": {"completed": True, "status_str": "success"},
                        "outputs": {"9": {"videos": [{"filename": filename, "subfolder": "", "type": "output"}]}},
                    }
                },
            )
        if request.url.path == "/view":
            async def _broken_stream():
                yield b"PARTIAL_BYTES"
                raise httpx.ReadError("stream interrupted", request=request)

            return httpx.Response(200, content=_broken_stream())
        if request.url.path == "/free":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    app = create_app(settings, comfyui_transport=httpx.MockTransport(comfy_handler))
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, scopes=["comfyui"], gpu_seconds_limit=300)
        headers = {"Authorization": f"Bearer {token}"}
        wf = {"3": {"class_type": "KSampler", "inputs": {}}}

        r1 = tc.post("/v1/comfyui/jobs", headers=headers, data={"workflow": json.dumps(wf)})
        j1_id = r1.json()["id"]
        for _ in range(60):
            j1 = tc.get(f"/v1/jobs/{j1_id}", headers=headers).json()
            if j1["status"] in ("succeeded", "failed", "canceled", "timed_out"):
                break
            time.sleep(0.03)
        assert j1["status"] == "failed"
        assert j1["artifacts"] == []
        assert not (settings.jobs_dir / j1_id / "work" / "escape.png").exists()

        mode["case"] = "stream_err"
        r2 = tc.post("/v1/comfyui/jobs", headers=headers, data={"workflow": json.dumps(wf)})
        j2_id = r2.json()["id"]
        for _ in range(60):
            j2 = tc.get(f"/v1/jobs/{j2_id}", headers=headers).json()
            if j2["status"] in ("succeeded", "failed", "canceled", "timed_out"):
                break
            time.sleep(0.03)
        assert j2["status"] == "failed"
        assert j2["artifacts"] == []
        out_dir = settings.jobs_dir / j2_id / "work" / "output"
        assert list(out_dir.iterdir()) == []
