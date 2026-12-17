from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database
from app.main import create_app
from tests.conftest import make_key


def test_blender_param_validation_and_upload_limits(client: TestClient, settings: Settings) -> None:
    db: Database = client.app.state.db
    _, token = make_key(db, scopes=["blender"], max_upload_bytes=1024)
    headers = {"Authorization": f"Bearer {token}"}

    r_bad_ext = client.post(
        "/v1/blender/jobs",
        headers=headers,
        files={"blend": ("scene.txt", b"hello", "text/plain")},
    )
    assert r_bad_ext.status_code == 400

    r_empty = client.post(
        "/v1/blender/jobs",
        headers=headers,
        files={"blend": ("scene.blend", b"", "application/octet-stream")},
    )
    assert r_empty.status_code == 400

    r_too_big = client.post(
        "/v1/blender/jobs",
        headers=headers,
        files={"blend": ("scene.blend", b"x" * 2048, "application/octet-stream")},
    )
    assert r_too_big.status_code == 413
    assert list(settings.jobs_dir.iterdir()) == []

    r_unknown = client.post(
        "/v1/blender/jobs",
        headers=headers,
        files={"blend": ("scene.blend", b"BLENDER", "application/octet-stream")},
        data={"params": json.dumps({"evil": "rm -rf"})},
    )
    assert r_unknown.status_code == 422

    r_exr_encode = client.post(
        "/v1/blender/jobs",
        headers=headers,
        files={"blend": ("scene.blend", b"BLENDER", "application/octet-stream")},
        data={"params": json.dumps({"format": "OPEN_EXR", "encode": True})},
    )
    assert r_exr_encode.status_code == 422

    r_bad_frames = client.post(
        "/v1/blender/jobs",
        headers=headers,
        files={"blend": ("scene.blend", b"BLENDER", "application/octet-stream")},
        data={"params": json.dumps({"frames": "50-10"})},
    )
    assert r_bad_frames.status_code == 422


def test_blender_execution_and_encode_pipeline(settings: Settings, monkeypatch) -> None:
    recorded_cmds: list[list[str]] = []

    class FakeProc:
        def __init__(self, rc: int = 0) -> None:
            self.returncode = rc

        async def wait(self) -> int:
            return self.returncode

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):
        cmd = [str(a) for a in args]
        recorded_cmds.append(cmd)
        stdout_fh = kwargs.get("stdout")
        if cmd[0] == "docker" and cmd[1] == "run":
            work_mount = next(a for a in cmd if a.endswith(":/work"))
            work_path = Path(work_mount.split(":/work", 1)[0])
            assert (work_path / "scripts" / "render_setup.py").is_file()
            (work_path / "output" / "render_0001.png").write_bytes(b"PNG1")
            (work_path / "output" / "render_0002.png").write_bytes(b"PNG2")
            if stdout_fh:
                stdout_fh.write(b"[blender-render] done\n")
            return FakeProc(0)
        if cmd[0] == "ffmpeg":
            mp4_out = Path(cmd[-1])
            mp4_out.write_bytes(b"MP4DATA")
            if stdout_fh:
                stdout_fh.write(b"ffmpeg ok\n")
            return FakeProc(0)
        return FakeProc(0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    app = create_app(settings)
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        rec, token = make_key(db, scopes=["blender"], gpu_seconds_limit=200)
        headers = {"Authorization": f"Bearer {token}"}

        resp = tc.post(
            "/v1/blender/jobs",
            headers=headers,
            files={"blend": ("demo.blend", b"BLENDER-v300", "application/octet-stream")},
            data={
                "params": json.dumps(
                    {
                        "frames": "1-2",
                        "samples": 32,
                        "resolution": "1280x720",
                        "look": "AgX - Medium High Contrast",
                        "format": "PNG",
                        "encode": True,
                        "codec": "hevc",
                        "crf": 20,
                        "fps": 24,
                    }
                )
            },
        )
        assert resp.status_code == 202
        job_id = resp.json()["id"]

        for _ in range(50):
            st = tc.get(f"/v1/jobs/{job_id}", headers=headers).json()
            if st["status"] in ("succeeded", "failed", "timed_out", "canceled"):
                break
            time.sleep(0.03)

        assert st["status"] == "succeeded"
        assert st["gpu_seconds"] >= 1
        names = {a["name"] for a in st["artifacts"]}
        assert {"render_0001.png", "render_0002.png", "render.mp4", "render.log"}.issubset(names)

        dl = tc.get(f"/v1/jobs/{job_id}/artifacts/render.mp4", headers=headers)
        assert dl.status_code == 200
        assert dl.content == b"MP4DATA"

        docker_cmd = recorded_cmds[0]
        assert "--network" in docker_cmd and "none" in docker_cmd
        assert "--factory-startup" in docker_cmd
        assert "--disable-autoexec" in docker_cmd
        assert "-e" in docker_cmd and "BL_DEVICE=OPTIX" in docker_cmd
        assert "BL_SAMPLES=32" in docker_cmd

        ffmpeg_cmd = recorded_cmds[1]
        assert ffmpeg_cmd[0] == "ffmpeg"
        assert "hevc_nvenc" in ffmpeg_cmd


def test_blender_cancel_running_calls_docker_rm(settings: Settings, monkeypatch) -> None:
    recorded_cmds: list[list[str]] = []

    class SlowProc:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self._ev = asyncio.Event()

        async def wait(self) -> int:
            await self._ev.wait()
            return self.returncode or -9

        def kill(self) -> None:
            self.returncode = -9
            self._ev.set()

    class QuickProc:
        returncode = 0

        async def wait(self) -> int:
            return 0

    async def fake_exec(*args, **kwargs):
        cmd = [str(a) for a in args]
        recorded_cmds.append(cmd)
        if cmd[0] == "docker" and cmd[1] == "run":
            return SlowProc()
        return QuickProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    app = create_app(settings)
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, scopes=["blender"], gpu_seconds_limit=200)
        headers = {"Authorization": f"Bearer {token}"}

        resp = tc.post(
            "/v1/blender/jobs",
            headers=headers,
            files={"blend": ("slow.blend", b"BLENDER", "application/octet-stream")},
        )
        job_id = resp.json()["id"]

        for _ in range(50):
            if tc.get(f"/v1/jobs/{job_id}", headers=headers).json()["status"] == "running":
                break
            time.sleep(0.02)

        cancel = tc.post(f"/v1/jobs/{job_id}/cancel", headers=headers)
        assert cancel.status_code == 200
        assert cancel.json()["status"] == "canceled"
        assert any(c[:3] == ["docker", "rm", "-f"] for c in recorded_cmds)
