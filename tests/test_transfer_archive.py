from __future__ import annotations

import dataclasses
import io
import json
import tarfile
import time
import zipfile

import httpx
from fastapi.testclient import TestClient

from app.backends.blender import BackendResult
from app.config import Settings
from app.db import Database
from app.main import create_app
from tests.conftest import make_key


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _tar_gz_bytes(entries: dict[str, bytes], *, symlink: str | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        if symlink:
            link = tarfile.TarInfo(name=symlink)
            link.type = tarfile.SYMTYPE
            link.linkname = "/etc/passwd"
            tf.addfile(link)
    return buf.getvalue()


def _wait_terminal(tc: TestClient, job_id: str, headers: dict[str, str]) -> dict:
    for _ in range(80):
        job = tc.get(f"/v1/jobs/{job_id}", headers=headers).json()
        if job["status"] in ("succeeded", "failed", "canceled", "timed_out"):
            return job
        time.sleep(0.02)
    return job


def test_blender_archive_upload_extracts_scene_and_textures(settings: Settings) -> None:
    app = create_app(settings)

    async def fake_run_job(**kwargs):
        return BackendResult(status="succeeded", artifacts=[])

    app.state.blender_backend.run_job = fake_run_job
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, scopes=["blender"], gpu_seconds_limit=200)
        headers = {"Authorization": f"Bearer {token}"}

        payload = _zip_bytes(
            {
                "project/scene.blend": b"BLENDER-v300",
                "project/textures/tex.png": b"PNGDATA",
            }
        )
        resp = tc.post(
            "/v1/blender/jobs",
            headers=headers,
            files={"blend": ("project.zip", payload, "application/zip")},
        )
        assert resp.status_code == 202, resp.text
        job_id = resp.json()["id"]
        job = _wait_terminal(tc, job_id, headers)
        assert job["status"] == "succeeded"
        assert job["params_summary"]["archive_format"] == "zip"
        assert job["params_summary"]["blend_entry"] == "project/scene.blend"
        assert job["params_summary"]["extracted_files"] == 2

        input_dir = settings.jobs_dir / job_id / "work" / "input"
        assert (input_dir / "scene.blend").read_bytes() == b"BLENDER-v300"
        assert (input_dir / "textures" / "tex.png").read_bytes() == b"PNGDATA"
        assert not (settings.jobs_dir / job_id / "upload_archive.zip").exists()

        # tar.gz 同样支持
        tgz = _tar_gz_bytes({"scene.blend": b"TARBLEND", "tex.png": b"TEX"})
        resp2 = tc.post(
            "/v1/blender/jobs",
            headers=headers,
            files={"blend": ("scene.tar.gz", tgz, "application/gzip")},
        )
        assert resp2.status_code == 202, resp2.text
        job2_id = resp2.json()["id"]
        job2 = _wait_terminal(tc, job2_id, headers)
        assert job2["status"] == "succeeded"
        input_dir2 = settings.jobs_dir / job2_id / "work" / "input"
        assert (input_dir2 / "scene.blend").read_bytes() == b"TARBLEND"
        assert (input_dir2 / "tex.png").read_bytes() == b"TEX"


def test_blender_archive_rejects_unsafe_and_oversized_packages(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, scopes=["blender"], gpu_seconds_limit=200, max_upload_bytes=4096)
        headers = {"Authorization": f"Bearer {token}"}
        jobs_dir = settings.jobs_dir
        jobs_dir.mkdir(parents=True, exist_ok=True)
        before_dirs = set(jobs_dir.iterdir())

        traversal = _zip_bytes({"../evil.blend": b"X"})
        r1 = tc.post(
            "/v1/blender/jobs",
            headers=headers,
            files={"blend": ("evil.zip", traversal, "application/zip")},
        )
        assert r1.status_code == 400
        assert r1.json()["error"]["code"] == "invalid_archive"

        ambiguous = _zip_bytes({"a.blend": b"A", "b.blend": b"B"})
        r2 = tc.post(
            "/v1/blender/jobs",
            headers=headers,
            files={"blend": ("multi.zip", ambiguous, "application/zip")},
        )
        assert r2.status_code == 400
        assert r2.json()["error"]["code"] == "invalid_archive"

        no_blend = _zip_bytes({"readme.txt": b"hello"})
        r3 = tc.post(
            "/v1/blender/jobs",
            headers=headers,
            files={"blend": ("noblend.zip", no_blend, "application/zip")},
        )
        assert r3.status_code == 400
        assert r3.json()["error"]["code"] == "invalid_archive"

        bomb = _zip_bytes({"scene.blend": b"\x00" * 8192})
        r4 = tc.post(
            "/v1/blender/jobs",
            headers=headers,
            files={"blend": ("bomb.zip", bomb, "application/zip")},
        )
        assert r4.status_code == 413
        assert r4.json()["error"]["code"] == "payload_too_large"

        symlink_tar = _tar_gz_bytes({"scene.blend": b"OK"}, symlink="link.blend")
        r5 = tc.post(
            "/v1/blender/jobs",
            headers=headers,
            files={"blend": ("link.tar.gz", symlink_tar, "application/gzip")},
        )
        assert r5.status_code == 400
        assert r5.json()["error"]["code"] == "invalid_archive"

        assert set(jobs_dir.iterdir()) == before_dirs

        # 禁用后拒绝归档上传
        original_settings = tc.app.state.settings
        tc.app.state.settings = dataclasses.replace(original_settings, transfer_archive_enabled=False)
        try:
            r6 = tc.post(
                "/v1/blender/jobs",
                headers=headers,
                files={"blend": ("scene.zip", ambiguous, "application/zip")},
            )
            assert r6.status_code == 400
            assert r6.json()["error"]["code"] == "archive_disabled"
        finally:
            tc.app.state.settings = original_settings


def test_comfyui_zip_upload_extracts_flat_files(settings: Settings, monkeypatch) -> None:
    uploaded_names: list[str] = []

    async def fake_systemctl(self, action: str, service: str, timeout: float = 30.0):
        return 0, "", ""

    from app.backends.systemd import SystemdController

    monkeypatch.setattr(SystemdController, "systemctl", fake_systemctl)

    async def comfy_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/system_stats":
            return httpx.Response(200, json={"system": {"ok": True}})
        if request.url.path == "/upload/image":
            uploaded_names.append(request.headers.get("content-disposition", ""))
            return httpx.Response(200, json={"name": "ok"})
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p_zip"})
        if request.url.path == "/history/p_zip":
            return httpx.Response(
                200,
                json={
                    "p_zip": {
                        "status": {"completed": True, "status_str": "success"},
                        "outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}},
                    }
                },
            )
        if request.url.path == "/view":
            return httpx.Response(200, content=b"OUT")
        if request.url.path == "/free":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    app = create_app(settings, comfyui_transport=httpx.MockTransport(comfy_handler))
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, scopes=["comfyui"], gpu_seconds_limit=300)
        headers = {"Authorization": f"Bearer {token}"}
        wf = {"3": {"class_type": "KSampler", "inputs": {}}}
        bundle = _zip_bytes({"ref.png": b"PNG1", "nested/mask.png": b"PNG2"})
        resp = tc.post(
            "/v1/comfyui/jobs",
            headers=headers,
            data={"workflow": json.dumps(wf)},
            files=[("files", ("inputs.zip", bundle, "application/zip"))],
        )
        assert resp.status_code == 202, resp.text
        job_id = resp.json()["id"]
        job = _wait_terminal(tc, job_id, headers)
        assert job["status"] == "succeeded"
        assert sorted(job["params_summary"]["input_files"]) == ["mask.png", "ref.png"]
        assert job["params_summary"]["archives_extracted"] == 1
        input_dir = settings.jobs_dir / job_id / "work" / "input"
        assert (input_dir / "ref.png").read_bytes() == b"PNG1"
        assert (input_dir / "mask.png").read_bytes() == b"PNG2"
        assert not (input_dir / "nested").exists()
        assert len(uploaded_names) == 2
        assert not list((settings.jobs_dir / job_id).glob("upload_archive_*"))


def test_artifact_bundle_download_compression_and_permissions(client: TestClient, settings: Settings) -> None:
    db: Database = client.app.state.db
    key_a, token_a = make_key(db, name="a", scopes=["blender"])
    _, token_b = make_key(db, name="b", scopes=["blender"])

    job_id = "bl_bundle_test"
    output_dir = settings.jobs_dir / job_id / "work" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_data = b"log line\n" * 200
    png_data = b"PNGDATA" * 100
    (output_dir / "render.log").write_bytes(log_data)
    (output_dir / "frame.png").write_bytes(png_data)
    db.create_job(
        job_id=job_id,
        key_id=key_a.id,
        kind="blender",
        timeout_seconds=60,
        params_summary={},
        work_dir=str(output_dir.parent),
    )
    db.update_job(
        job_id,
        status="succeeded",
        artifacts=[
            {"name": "render.log", "size": len(log_data), "content_type": "text/plain"},
            {"name": "frame.png", "size": len(png_data), "content_type": "image/png"},
        ],
    )

    h_a = {"Authorization": f"Bearer {token_a}"}
    h_b = {"Authorization": f"Bearer {token_b}"}

    assert client.get(f"/v1/jobs/{job_id}/artifacts.zip", headers=h_b).status_code == 403
    assert client.get(f"/v1/jobs/{job_id}/artifacts.zip").status_code == 401

    resp = client.get(f"/v1/jobs/{job_id}/artifacts.zip", headers=h_a)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"
    assert f"{job_id}_artifacts.zip" in resp.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        assert sorted(zf.namelist()) == ["frame.png", "render.log"]
        assert zf.read("render.log") == log_data
        assert zf.read("frame.png") == png_data
        assert zf.getinfo("render.log").compress_type == zipfile.ZIP_DEFLATED
        assert zf.getinfo("frame.png").compress_type == zipfile.ZIP_STORED
    tmp_dir = settings.data_dir / "tmp"
    assert not tmp_dir.exists() or list(tmp_dir.iterdir()) == []

    # SSO 管理员同样可打包下载，普通未绑定用户被绑定门禁拦截
    sso_admin = {
        "X-Authentik-Uid": "uid-admin",
        "X-Authentik-Username": "admin",
        "X-Authentik-Groups": "admins",
    }
    r_sso = client.get(f"/v1/sso/jobs/{job_id}/artifacts.zip", headers=sso_admin)
    assert r_sso.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_sso.content)) as zf:
        assert sorted(zf.namelist()) == ["frame.png", "render.log"]

    sso_user = {
        "X-Authentik-Uid": "uid-user",
        "X-Authentik-Username": "user",
        "X-Authentik-Groups": "family",
    }
    r_user = client.get(f"/v1/sso/jobs/{job_id}/artifacts.zip", headers=sso_user)
    assert r_user.status_code == 403
    assert r_user.json()["error"]["code"] == "key_binding_required"

    # 无产物任务返回 404
    db.create_job(
        job_id="bl_no_artifacts",
        key_id=key_a.id,
        kind="blender",
        timeout_seconds=60,
        params_summary={},
        work_dir=str(settings.jobs_dir / "bl_no_artifacts" / "work"),
    )
    assert client.get("/v1/jobs/bl_no_artifacts/artifacts.zip", headers=h_a).status_code == 404

    # 关闭功能后打包接口返回 503
    service = client.app.state.transfer_service
    original_settings = service.settings
    service.settings = dataclasses.replace(original_settings, transfer_archive_enabled=False)
    try:
        r_off = client.get(f"/v1/jobs/{job_id}/artifacts.zip", headers=h_a)
        assert r_off.status_code == 503
        assert r_off.json()["error"]["code"] == "archive_disabled"
    finally:
        service.settings = original_settings
