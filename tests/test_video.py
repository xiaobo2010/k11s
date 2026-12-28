from __future__ import annotations

import asyncio
import io
import json
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.backends.video import VideoBackend
from app.config import Settings
from app.db import Database
from app.main import create_app
from app.models import VideoParams
from tests.conftest import make_key


def _make_probe_payload(
    *,
    width: int = 1920,
    height: int = 1080,
    pix_fmt: str = "yuv420p",
    fps: str = "30/1",
    codec: str = "h264",
    duration: float = 10.0,
    has_audio: bool = True,
    format_name: str = "mov,mp4,m4a,3gp,3g2,mj2",
    nb_frames: str = "300",
) -> bytes:
    streams: list[dict[str, Any]] = [
        {
            "index": 0,
            "codec_type": "video",
            "codec_name": codec,
            "width": width,
            "height": height,
            "pix_fmt": pix_fmt,
            "avg_frame_rate": fps,
            "r_frame_rate": fps,
            "duration": str(duration),
            "nb_frames": nb_frames,
        }
    ]
    if has_audio:
        streams.append(
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "sample_rate": "48000",
                "channels": 2,
                "duration": str(duration),
            }
        )
    return json.dumps(
        {
            "format": {"format_name": format_name, "duration": str(duration)},
            "streams": streams,
        }
    ).encode("utf-8")


def _make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _make_symlink_zip(link_name: str, target: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        info = zipfile.ZipInfo(link_name)
        info.create_system = 3
        info.external_attr = (0o120777 << 16)
        zf.writestr(info, target)
    return buf.getvalue()


def _make_tar_gz_with_traversal() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        data = b"bad"
        ti = tarfile.TarInfo("../evil.mp4")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def _wait_job(tc: TestClient, headers: dict[str, str], job_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    st: dict[str, Any] = {}
    while time.monotonic() < deadline:
        st = tc.get(f"/v1/jobs/{job_id}", headers=headers).json()
        if st["status"] in ("succeeded", "failed", "timed_out", "canceled"):
            return st
        time.sleep(0.02)
    return st


def test_video_auth_and_scopes(client: TestClient) -> None:
    db: Database = client.app.state.db
    _, no_scope_tok = make_key(db, name="blender-only", scopes=["blender"])
    _, video_tok = make_key(db, name="video-user", scopes=["video"])
    _, admin_tok = make_key(db, name="admin-user", scopes=["admin"])

    params = json.dumps({"op": "transcode"})
    assert (
        client.post(
            "/v1/video/jobs",
            files={"input": ("a.mp4", b"DATA", "video/mp4")},
            data={"params": params},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/v1/video/jobs",
            headers={"Authorization": "Bearer gpuk_dead_beef"},
            files={"input": ("a.mp4", b"DATA", "video/mp4")},
            data={"params": params},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/v1/video/jobs",
            headers={"Authorization": f"Bearer {no_scope_tok}"},
            files={"input": ("a.mp4", b"DATA", "video/mp4")},
            data={"params": params},
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/v1/video/capabilities",
            headers={"Authorization": f"Bearer {no_scope_tok}"},
        ).status_code
        == 403
    )

    r_video = client.post(
        "/v1/video/jobs",
        headers={"Authorization": f"Bearer {video_tok}"},
        files={"input": ("a.mp4", b"DATA", "video/mp4")},
        data={"params": params},
    )
    assert r_video.status_code == 202
    assert r_video.json()["kind"] == "video"
    assert r_video.json()["id"].startswith("vid_")

    r_admin = client.post(
        "/v1/video/jobs",
        headers={"Authorization": f"Bearer {admin_tok}"},
        files={"input": ("b.mp4", b"DATA", "video/mp4")},
        data={"params": params},
    )
    assert r_admin.status_code == 202
    assert r_admin.json()["kind"] == "video"

    caps = client.get("/v1/capabilities", headers={"Authorization": f"Bearer {video_tok}"})
    assert caps.status_code == 200
    assert "video" in caps.json()["backends"]
    assert caps.json()["backends"]["video"]["submit"] == "POST /v1/video/jobs"


def test_video_param_validation_upload_limits_and_archive_security(
    client: TestClient,
    settings: Settings,
) -> None:
    db: Database = client.app.state.db
    _, token = make_key(db, scopes=["video"], max_upload_bytes=1024)
    headers = {"Authorization": f"Bearer {token}"}

    def post_job(files: dict[str, Any], params: dict[str, Any] | None = None):
        data = {} if params is None else {"params": json.dumps(params)}
        return client.post("/v1/video/jobs", headers=headers, files=files, data=data)

    vid = {"input": ("a.mp4", b"MP4DATA", "video/mp4")}

    assert post_job(vid, None).status_code == 422
    assert post_job(vid, {}).status_code == 422
    assert post_job(vid, {"op": "transcode", "evil": 1}).status_code == 422
    assert post_job(vid, {"op": "transcode", "bitrate": "8M", "cq": 20}).status_code == 422
    assert post_job(vid, {"op": "transcode", "scale": "1280x720", "height": 720}).status_code == 422
    assert post_job(vid, {"op": "cut", "start": 1}).status_code == 422
    assert post_job(vid, {"op": "cut", "start": 5, "end": 3}).status_code == 422
    assert post_job(vid, {"op": "cut", "start": 0, "duration": 2, "end": 5}).status_code == 422
    assert post_job(vid, {"op": "cut", "duration": 2, "codec": "copy"}).status_code == 422
    assert post_job(vid, {"op": "concat", "inputs": ["a.mp4"]}).status_code == 422
    assert post_job(vid, {"op": "overlay", "opacity": 1.5}).status_code == 422
    assert post_job(vid, {"op": "overlay", "position": "middle-nowhere"}).status_code == 422
    assert post_job(vid, {"op": "overlay", "xy": "10;rm -rf /:20"}).status_code == 422
    assert post_job(vid, {"op": "transcode", "scale": "1281x720"}).status_code == 422
    assert post_job(vid, {"op": "transcode", "height": 721}).status_code == 422

    assert (
        post_job({"input": ("empty.mp4", b"", "video/mp4")}, {"op": "transcode"}).status_code
        == 400
    )
    assert (
        post_job(
            {"input": ("big.mp4", b"x" * 2048, "video/mp4")},
            {"op": "transcode"},
        ).status_code
        == 413
    )
    assert (
        post_job(
            {
                "input": ("main.mp4", b"x" * 700, "video/mp4"),
                "overlay": ("logo.png", b"y" * 400, "image/png"),
            },
            {"op": "overlay"},
        ).status_code
        == 413
    )
    assert (
        post_job(
            {"input": ("bad.txt", b"hello", "text/plain")},
            {"op": "transcode"},
        ).status_code
        == 400
    )
    assert (
        post_job(
            {"input": ("bad_name/../a.mp4", b"hello", "video/mp4")},
            {"op": "transcode"},
        ).status_code
        == 400
    )

    missing_zip = _make_zip({"a.mp4": b"A", "b.mp4": b"B"})
    assert (
        post_job(
            {"input": ("clips.zip", missing_zip, "application/zip")},
            {"op": "concat", "inputs": ["a.mp4", "missing.mp4"]},
        ).status_code
        == 400
    )
    assert (
        post_job(
            {"input": ("clips.zip", missing_zip, "application/zip")},
            {"op": "concat", "inputs": ["../a.mp4", "b.mp4"]},
        ).status_code
        == 422
    )
    sym_zip = _make_symlink_zip("link.mp4", "/etc/passwd")
    assert (
        post_job(
            {"input": ("sym.zip", sym_zip, "application/zip")},
            {"op": "concat", "inputs": ["link.mp4", "b.mp4"]},
        ).status_code
        == 400
    )
    trav_tgz = _make_tar_gz_with_traversal()
    assert (
        post_job(
            {"input": ("trav.tar.gz", trav_tgz, "application/gzip")},
            {"op": "concat", "inputs": ["a.mp4", "b.mp4"]},
        ).status_code
        == 400
    )

    assert list(settings.jobs_dir.iterdir()) == []


def test_video_sso_self_service_forbids_video_scope(client: TestClient) -> None:
    db: Database = client.app.state.db
    _, seed_tok = make_key(db, scopes=["blender"])
    h_user = {
        "X-Authentik-Uid": "uid-alice",
        "X-Authentik-Username": "alice",
        "X-Authentik-Email": "alice@example.com",
        "X-Authentik-Name": "Alice",
        "X-Authentik-Groups": "users",
    }
    client.post("/v1/sso/keys/bind", headers=h_user, json={"api_key": seed_tok})
    resp = client.post(
        "/v1/sso/keys",
        headers=h_user,
        json={"name": "want-video", "scopes": ["video"]},
    )
    assert resp.status_code == 403


def test_video_command_builders_all_ops(settings: Settings) -> None:
    backend = VideoBackend(settings)
    out = Path("/tmp/result.mp4")
    main_info = {
        "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
        "duration": 12.0,
        "has_video": True,
        "has_audio": True,
        "video": {
            "codec": "h264",
            "width": 1920,
            "height": 1080,
            "pix_fmt": "yuv420p",
            "fps": 30.0,
            "duration": 12.0,
            "nb_frames": 360,
        },
    }
    no_audio_info = {
        "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
        "duration": 5.0,
        "has_video": True,
        "has_audio": False,
        "video": {
            "codec": "h264",
            "width": 1280,
            "height": 720,
            "pix_fmt": "yuv420p",
            "fps": 25.0,
            "duration": 5.0,
            "nb_frames": 125,
        },
    }
    png_info = {
        "format_name": "png_pipe",
        "duration": None,
        "has_video": True,
        "has_audio": False,
        "video": {
            "codec": "png",
            "width": 400,
            "height": 200,
            "pix_fmt": "rgba",
            "fps": 25.0,
            "duration": None,
            "nb_frames": 1,
        },
    }

    tc_params = VideoParams.model_validate(
        {"op": "transcode", "codec": "h264", "scale": "1280x720", "quality": "high"}
    )
    tc_cmd, tc_meta = backend.build_transcode_command(
        input_path=Path("/tmp/in.mp4"),
        output_path=out,
        params=tc_params,
        probe_info=main_info,
    )
    assert tc_meta["pipeline"] == "pure_cuda"
    assert "-hwaccel" in tc_cmd and "cuda" in tc_cmd
    assert "scale_cuda=1280:720" in " ".join(tc_cmd)
    assert "h264_nvenc" in tc_cmd
    assert "-movflags" in tc_cmd and "+faststart" in tc_cmd
    assert "-cq" in tc_cmd

    br_params = VideoParams.model_validate({"op": "transcode", "codec": "h264", "bitrate": "10M"})
    br_cmd, _ = backend.build_transcode_command(
        input_path=Path("/tmp/in.mp4"),
        output_path=out,
        params=br_params,
        probe_info=main_info,
    )
    assert "-cq" not in br_cmd
    assert "-b:v" in br_cmd and "10M" in br_cmd
    assert "-maxrate" in br_cmd and "15M" in br_cmd
    assert "-bufsize" in br_cmd and "30M" in br_cmd

    cut_params = VideoParams.model_validate({"op": "cut", "start": 2.5, "end": 7.5})
    cut_cmd, _ = backend.build_cut_command(
        input_path=Path("/tmp/in.mp4"),
        output_path=out,
        params=cut_params,
        probe_info=main_info,
    )
    assert "-ss" in cut_cmd and "2.500000" in cut_cmd
    assert "-t" in cut_cmd and "5.000000" in cut_cmd
    assert "h264_nvenc" in cut_cmd
    assert "-movflags" in cut_cmd and "+faststart" in cut_cmd

    hevc_params = VideoParams.model_validate(
        {"op": "transcode", "codec": "hevc", "pix_fmt": "p010le", "scale": "1280x720"}
    )
    hevc_cmd, _ = backend.build_transcode_command(
        input_path=Path("/tmp/in.mp4"),
        output_path=out,
        params=hevc_params,
        probe_info=main_info,
    )
    assert "hevc_nvenc" in hevc_cmd
    assert "main10" in hevc_cmd
    assert "scale_cuda=1280:720:format=p010le" in " ".join(hevc_cmd)

    cpu_params = VideoParams.model_validate({"op": "transcode", "backend": "cpu", "codec": "h264"})
    cpu_cmd, cpu_meta = backend.build_transcode_command(
        input_path=Path("/tmp/in.mp4"),
        output_path=out,
        params=cpu_params,
        probe_info=main_info,
    )
    assert cpu_meta["backend"] == "cpu"
    assert "libx264" in cpu_cmd
    assert "-hwaccel" not in cpu_cmd

    concat_params = VideoParams.model_validate({"op": "concat", "inputs": ["a.mp4", "b.mp4"]})
    concat_cmd, _ = backend.build_concat_command(
        inputs=[Path("/tmp/a.mp4"), Path("/tmp/b.mp4")],
        output_path=out,
        params=concat_params,
        probe_infos=[main_info, no_audio_info],
    )
    fc = concat_cmd[concat_cmd.index("-filter_complex") + 1]
    assert "concat=n=2:v=1:a=1[outv][outa]" in fc
    assert "anullsrc=" in fc
    assert "aresample=48000" in fc
    assert "h264_nvenc" in concat_cmd

    concat_copy_params = VideoParams.model_validate(
        {"op": "concat", "inputs": ["a.mp4", "b.mp4"], "copy": True}
    )
    concat_copy_cmd, concat_copy_meta = backend.build_concat_command(
        inputs=[Path("/tmp/a.mp4"), Path("/tmp/b.mp4")],
        output_path=out,
        params=concat_copy_params,
        probe_infos=[main_info, main_info],
        list_file_path=Path("/tmp/concat_list.txt"),
    )
    assert concat_copy_meta["pipeline"] == "copy"
    assert "-f" in concat_copy_cmd and "concat" in concat_copy_cmd
    assert "-c" in concat_copy_cmd and "copy" in concat_copy_cmd

    ov_params = VideoParams.model_validate(
        {"op": "overlay", "position": "bottom-right", "scale": "0.2", "opacity": 0.8, "start": 1, "duration": 3}
    )
    ov_cmd, ov_meta = backend.build_overlay_command(
        input_path=Path("/tmp/in.mp4"),
        overlay_path=Path("/tmp/logo.png"),
        output_path=out,
        params=ov_params,
        main_info=main_info,
        ov_info=png_info,
    )
    assert ov_meta["pipeline"] == "hybrid_cuda"
    ov_fc = ov_cmd[ov_cmd.index("-filter_complex") + 1]
    assert "overlay_cuda=" in ov_fc
    assert "hwupload_cuda" in ov_fc
    assert "scale_cuda=1920:1080:format=nv12[outv]" in ov_fc
    assert "between(t,1.000000,4.000000)" in ov_fc

    pure_params = VideoParams.model_validate({"op": "overlay", "opacity": 1.0, "position": "tl"})
    pure_cmd, pure_meta = backend.build_overlay_command(
        input_path=Path("/tmp/in.mp4"),
        overlay_path=Path("/tmp/in.mp4"),
        output_path=out,
        params=pure_params,
        main_info=main_info,
        ov_info=main_info,
    )
    assert pure_meta["pipeline"] == "pure_cuda"
    pure_fc = pure_cmd[pure_cmd.index("-filter_complex") + 1]
    assert "overlay_cuda=" in pure_fc
    assert "scale_cuda=1920:1080:format=nv12[outv]" in pure_fc
    assert "hwupload_cuda" not in pure_fc

    av1_params = VideoParams.model_validate({"op": "transcode", "codec": "av1", "quality": "standard"})
    av1_cmd, _ = backend.build_transcode_command(
        input_path=Path("/tmp/in.mp4"),
        output_path=out,
        params=av1_params,
        probe_info=no_audio_info,
    )
    assert "av1_nvenc" in av1_cmd
    assert "-an" in av1_cmd

    copy_params = VideoParams.model_validate({"op": "transcode", "codec": "copy", "audio": "copy"})
    copy_cmd, copy_meta = backend.build_transcode_command(
        input_path=Path("/tmp/in.mp4"),
        output_path=out,
        params=copy_params,
        probe_info=main_info,
    )
    assert copy_meta["pipeline"] == "copy"
    assert "-c:v" in copy_cmd and "copy" in copy_cmd
    assert "-hwaccel" not in copy_cmd


def test_video_execution_overlay_fallback_and_artifact_download(
    settings: Settings,
    monkeypatch,
) -> None:
    recorded_cmds: list[list[str]] = []
    attempt = {"overlay": 0}

    class FakeProc:
        def __init__(self, rc: int = 0, stdout: bytes = b"", stderr: bytes = b"") -> None:
            self.returncode = rc
            self._stdout = stdout
            self._stderr = stderr

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._stdout, self._stderr

        async def wait(self) -> int:
            return self.returncode

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):
        cmd = [str(a) for a in args]
        recorded_cmds.append(cmd)
        if Path(cmd[0]).name == "ffprobe":
            target = Path(cmd[-1])
            if target.suffix.lower() == ".png":
                return FakeProc(
                    0,
                    stdout=_make_probe_payload(
                        width=320,
                        height=180,
                        pix_fmt="rgba",
                        has_audio=False,
                        format_name="png_pipe",
                        nb_frames="1",
                    ),
                )
            return FakeProc(0, stdout=_make_probe_payload())
        if Path(cmd[0]).name == "ffmpeg":
            stdout_fh = kwargs.get("stdout")
            out_path = Path(cmd[-1])
            if "-filter_complex" in cmd and "overlay_cuda=" in cmd[cmd.index("-filter_complex") + 1]:
                attempt["overlay"] += 1
                if stdout_fh:
                    stdout_fh.write(b"overlay_cuda mock failure\n")
                return FakeProc(1)
            out_path.write_bytes(b"MP4RESULT")
            if stdout_fh:
                stdout_fh.write(b"ffmpeg succeeded\n")
            return FakeProc(0)
        return FakeProc(0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    app = create_app(settings)
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, scopes=["video"], gpu_seconds_limit=300)
        headers = {"Authorization": f"Bearer {token}"}

        resp = tc.post(
            "/v1/video/jobs",
            headers=headers,
            files={
                "input": ("main.mp4", b"FAKEVIDEO", "video/mp4"),
                "overlay": ("logo.png", b"FAKEPNG", "image/png"),
            },
            data={"params": json.dumps({"op": "overlay", "position": "tr", "backend": "auto"})},
        )
        assert resp.status_code == 202
        job_id = resp.json()["id"]
        assert job_id.startswith("vid_")
        st = _wait_job(tc, headers, job_id)
        assert st["status"] == "succeeded"
        assert st["gpu_seconds"] >= 1
        assert attempt["overlay"] == 1
        names = {a["name"] for a in st["artifacts"]}
        assert {"result.mp4", "video.log"}.issubset(names)

        dl = tc.get(f"/v1/jobs/{job_id}/artifacts/result.mp4", headers=headers)
        assert dl.status_code == 200
        assert dl.content == b"MP4RESULT"

        ffmpeg_cmds = [c for c in recorded_cmds if Path(c[0]).name == "ffmpeg"]
        assert len(ffmpeg_cmds) == 2
        assert "overlay_cuda=" in ffmpeg_cmds[0][ffmpeg_cmds[0].index("-filter_complex") + 1]
        assert "overlay=" in ffmpeg_cmds[1][ffmpeg_cmds[1].index("-filter_complex") + 1]


def test_video_concat_archive_execution(settings: Settings, monkeypatch) -> None:
    recorded_cmds: list[list[str]] = []

    class FakeProc:
        def __init__(self, rc: int = 0, stdout: bytes = b"") -> None:
            self.returncode = rc
            self._stdout = stdout

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._stdout, b""

        async def wait(self) -> int:
            return self.returncode

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):
        cmd = [str(a) for a in args]
        recorded_cmds.append(cmd)
        if Path(cmd[0]).name == "ffprobe":
            return FakeProc(0, stdout=_make_probe_payload())
        if Path(cmd[0]).name == "ffmpeg":
            Path(cmd[-1]).write_bytes(b"CONCATMP4")
            return FakeProc(0)
        return FakeProc(0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    app = create_app(settings)
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, scopes=["video"], gpu_seconds_limit=300)
        headers = {"Authorization": f"Bearer {token}"}

        archive = _make_zip({"c1.mp4": b"V1", "c2.mp4": b"V2"})
        resp = tc.post(
            "/v1/video/jobs",
            headers=headers,
            files={"input": ("clips.zip", archive, "application/zip")},
            data={"params": json.dumps({"op": "concat", "inputs": ["c1.mp4", "c2.mp4"], "copy": True})},
        )
        assert resp.status_code == 202
        st = _wait_job(tc, headers, resp.json()["id"])
        assert st["status"] == "succeeded"
        ffmpeg_cmd = next(c for c in recorded_cmds if Path(c[0]).name == "ffmpeg")
        assert "-f" in ffmpeg_cmd and "concat" in ffmpeg_cmd
        assert "-c" in ffmpeg_cmd and "copy" in ffmpeg_cmd


def test_video_overlay_archive_and_failure_stderr_tail(settings: Settings, monkeypatch) -> None:
    class FakeProc:
        def __init__(self, rc: int = 0, stdout: bytes = b"") -> None:
            self.returncode = rc
            self._stdout = stdout

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._stdout, b""

        async def wait(self) -> int:
            return self.returncode

        def kill(self) -> None:
            self.returncode = -9

    mode = {"fail": False}

    async def fake_exec(*args, **kwargs):
        cmd = [str(a) for a in args]
        if Path(cmd[0]).name == "ffprobe":
            target = Path(cmd[-1])
            if target.suffix.lower() == ".png":
                return FakeProc(
                    0,
                    stdout=_make_probe_payload(
                        width=200,
                        height=100,
                        pix_fmt="rgba",
                        has_audio=False,
                        format_name="png_pipe",
                        nb_frames="1",
                    ),
                )
            return FakeProc(0, stdout=_make_probe_payload())
        if Path(cmd[0]).name == "ffmpeg":
            stdout_fh = kwargs.get("stdout")
            if mode["fail"]:
                if stdout_fh:
                    stdout_fh.write(b"nvenc device init failed\n")
                return FakeProc(2)
            Path(cmd[-1]).write_bytes(b"OVARCHIVE")
            return FakeProc(0)
        return FakeProc(0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    app = create_app(settings)
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, scopes=["video"], gpu_seconds_limit=300)
        headers = {"Authorization": f"Bearer {token}"}

        ov_zip = _make_zip({"main.mp4": b"VIDEO", "assets/logo.png": b"PNG"})
        resp = tc.post(
            "/v1/video/jobs",
            headers=headers,
            files={"input": ("bundle.zip", ov_zip, "application/zip")},
            data={"params": json.dumps({"op": "overlay", "overlay_name": "assets/logo.png"})},
        )
        assert resp.status_code == 202
        st = _wait_job(tc, headers, resp.json()["id"])
        assert st["status"] == "succeeded"

        mode["fail"] = True
        r_fail = tc.post(
            "/v1/video/jobs",
            headers=headers,
            files={"input": ("bad.mp4", b"VIDEO", "video/mp4")},
            data={"params": json.dumps({"op": "transcode"})},
        )
        assert r_fail.status_code == 202
        st_fail = _wait_job(tc, headers, r_fail.json()["id"])
        assert st_fail["status"] == "failed"
        assert st_fail["error"]["code"] == "video_failed"
        assert "nvenc device init failed" in st_fail["error"]["message"]


def test_video_body_size_middleware_skips_upload(client: TestClient) -> None:
    db: Database = client.app.state.db
    _, token = make_key(db, scopes=["video"], max_upload_bytes=10 * 1024 * 1024)
    headers = {"Authorization": f"Bearer {token}"}
    big_payload = b"x" * (5 * 1024 * 1024)
    resp = client.post(
        "/v1/video/jobs",
        headers=headers,
        files={"input": ("large.mp4", big_payload, "video/mp4")},
        data={"params": json.dumps({"op": "transcode"})},
    )
    assert resp.status_code == 202
    assert resp.json()["kind"] == "video"


def test_video_cancel_and_timeout_guards(settings: Settings, monkeypatch) -> None:
    class SlowProc:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self._ev = asyncio.Event()

        async def communicate(self) -> tuple[bytes, bytes]:
            return _make_probe_payload(), b""

        async def wait(self) -> int:
            await self._ev.wait()
            return self.returncode or -9

        def kill(self) -> None:
            self.returncode = -9
            self._ev.set()

    class ProbeProc:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return _make_probe_payload(), b""

        async def wait(self) -> int:
            return 0

        def kill(self) -> None:
            pass

    async def fake_exec(*args, **kwargs):
        cmd = [str(a) for a in args]
        if Path(cmd[0]).name == "ffprobe":
            return ProbeProc()
        return SlowProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    app = create_app(settings)
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, scopes=["video"], gpu_seconds_limit=300)
        headers = {"Authorization": f"Bearer {token}"}

        r_cancel = tc.post(
            "/v1/video/jobs",
            headers=headers,
            files={"input": ("slow.mp4", b"DATA", "video/mp4")},
            data={"params": json.dumps({"op": "transcode"})},
        )
        job_id = r_cancel.json()["id"]
        for _ in range(50):
            if tc.get(f"/v1/jobs/{job_id}", headers=headers).json()["status"] == "running":
                break
            time.sleep(0.02)
        cancel = tc.post(f"/v1/jobs/{job_id}/cancel", headers=headers)
        assert cancel.status_code == 200
        assert cancel.json()["status"] == "canceled"

    backend = VideoBackend(settings)
    work_dir = settings.jobs_dir / "vid_timeout_test" / "work"
    input_dir = work_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / "input.mp4").write_bytes(b"DATA")
    res = asyncio.run(
        backend.run_job(
            job_id="vid_timeout_test",
            work_dir=work_dir,
            params_dict={"op": "transcode"},
            params_summary={"input_file": "input.mp4"},
            timeout_seconds=0,
            cancel_event=asyncio.Event(),
        )
    )
    assert res.status == "timed_out"
    assert res.error_code == "timed_out"


def test_video_output_too_large(settings: Settings, monkeypatch) -> None:
    tiny_settings = Settings(**{**settings.__dict__, "max_output_bytes": 4})

    class FakeProc:
        def __init__(self, rc: int = 0, stdout: bytes = b"") -> None:
            self.returncode = rc
            self._stdout = stdout

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._stdout, b""

        async def wait(self) -> int:
            return self.returncode

        def kill(self) -> None:
            self.returncode = -9

    async def fake_exec(*args, **kwargs):
        cmd = [str(a) for a in args]
        if Path(cmd[0]).name == "ffprobe":
            return FakeProc(0, stdout=_make_probe_payload())
        Path(cmd[-1]).write_bytes(b"0123456789")
        return FakeProc(0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    backend = VideoBackend(tiny_settings)
    work_dir = tiny_settings.jobs_dir / "vid_big_out" / "work"
    (work_dir / "input").mkdir(parents=True, exist_ok=True)
    (work_dir / "input" / "input.mp4").write_bytes(b"DATA")
    res = asyncio.run(
        backend.run_job(
            job_id="vid_big_out",
            work_dir=work_dir,
            params_dict={"op": "transcode"},
            params_summary={"input_file": "input.mp4"},
            timeout_seconds=30,
            cancel_event=asyncio.Event(),
        )
    )
    assert res.status == "failed"
    assert res.error_code == "output_too_large"
    assert res.artifacts == []


def test_video_capabilities_shape_and_missing_tools(settings: Settings, monkeypatch) -> None:
    class FakeProc:
        def __init__(self, rc: int, stdout: bytes) -> None:
            self.returncode = rc
            self._stdout = stdout

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._stdout, b""

    async def fake_exec_ok(*args, **kwargs):
        cmd = [str(a) for a in args]
        if "-version" in cmd:
            return FakeProc(0, b"ffmpeg version 8.0.1-test\n")
        if "-encoders" in cmd:
            return FakeProc(
                0,
                b" V....D h264_nvenc desc\n V....D hevc_nvenc desc\n V....D av1_nvenc desc\n V....D libx264 desc\n",
            )
        if "nvidia-smi" in cmd[0]:
            return FakeProc(0, b"NVIDIA GeForce RTX 4090, 615.71.09, 24564\n")
        return FakeProc(1, b"")

    monkeypatch.setattr("app.backends.video._resolve_tool", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_ok)

    app = create_app(settings)
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, scopes=["video"], max_upload_bytes=123456, max_call_seconds=600)
        r = tc.get("/v1/video/capabilities", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 200
        body = r.json()
        assert body["enabled"] is True
        assert body["ops"] == ["transcode", "cut", "concat", "overlay"]
        assert body["ffmpeg"] == {"path": "/usr/bin/ffmpeg", "version": "ffmpeg version 8.0.1-test"}
        assert body["encoders"] == {
            "h264_nvenc": True,
            "hevc_nvenc": True,
            "av1_nvenc": True,
            "libx264": True,
        }
        assert body["gpu"] == {
            "name": "NVIDIA GeForce RTX 4090",
            "driver_version": "615.71.09",
            "memory_total_mib": 24564,
        }
        assert body["limits"]["key_max_upload_bytes"] == 123456
        assert body["limits"]["key_max_call_seconds"] == 600
        assert body["limits"]["max_output_bytes"] == settings.max_output_bytes
        assert set(body["profiles"].keys()) == {"draft", "standard", "high", "master"}

    monkeypatch.setattr("app.backends.video._resolve_tool", lambda _name: None)

    async def fake_exec_missing(*_args, **_kwargs):
        raise FileNotFoundError("missing")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_missing)
    with TestClient(create_app(settings)) as tc:
        db = tc.app.state.db
        _, token = make_key(db, scopes=["video"])
        r = tc.get("/v1/video/capabilities", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 200
        body = r.json()
        assert body["enabled"] is False
        assert body["ffmpeg"] == {"path": None, "version": None}
        assert all(v is False for v in body["encoders"].values())
        assert body["gpu"] is None
