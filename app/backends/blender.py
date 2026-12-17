from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.backends.artifacts import collect_artifacts
from app.config import Settings
from app.models import BlenderParams

logger = logging.getLogger("gpu_gateway")

_CODEC_MAP = {
    "h264": "h264_nvenc",
    "hevc": "hevc_nvenc",
    "av1": "av1_nvenc",
}


@dataclass
class BackendResult:
    status: str
    error_code: str | None = None
    error_message: str | None = None
    prompt_id: str | None = None
    artifacts: list[dict[str, Any]] | None = None


class BlenderBackend:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def build_bl_env(self, params: BlenderParams) -> dict[str, str]:
        env: dict[str, str] = {
            "BL_DEVICE": "OPTIX",
            "BL_OVERWRITE": "1",
            "BL_OUTPUT": "/work/output/render_",
            "BL_FORMAT": params.format,
            "BL_DENOISE": "1" if params.denoise else "0",
            "BL_FILM_TRANSPARENT": "1" if params.film_transparent else "0",
        }
        if params.samples is not None:
            env["BL_SAMPLES"] = str(params.samples)
        if params.exposure is not None:
            env["BL_EXPOSURE"] = str(params.exposure)
        if params.resolution is not None:
            env["BL_RES"] = params.resolution
        if params.look is not None:
            env["BL_LOOK"] = params.look
        if params.frames is not None:
            env["BL_FRAMES"] = params.frames
        if params.step is not None:
            env["BL_STEP"] = str(params.step)
        return env

    def build_docker_command(self, job_id: str, work_dir: Path, bl_env: dict[str, str]) -> list[str]:
        container_name = f"gpugw-blender-{job_id}"
        cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            container_name,
            "--gpus",
            "all",
            "--network",
            "none",
            "--user",
            self.settings.effective_blender_user,
            "--entrypoint",
            "/usr/bin/blender",
            "-v",
            f"{work_dir.resolve()}:/work",
            "-w",
            "/work",
            "-e",
            "HOME=/work/home",
            "-e",
            "TMPDIR=/work/tmp",
        ]
        for k, v in bl_env.items():
            cmd.extend(["-e", f"{k}={v}"])
        cmd.extend(
            [
                self.settings.blender_container_image,
                "-b",
                "/work/input/scene.blend",
                "--factory-startup",
                "--disable-autoexec",
                "-P",
                "/work/scripts/render_setup.py",
                "-a",
            ]
        )
        return cmd

    def build_ffmpeg_command(self, output_dir: Path, params: BlenderParams) -> list[str]:
        ext = "png" if params.format == "PNG" else "jpg"
        fps = params.fps if params.fps is not None else 24
        vcodec = _CODEC_MAP[params.codec]
        pattern = str(output_dir / f"render_%04d.{ext}")
        mp4_path = str(output_dir / "render.mp4")
        return [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-framerate",
            str(fps),
            "-start_number",
            str(params.start_frame),
            "-i",
            pattern,
            "-c:v",
            vcodec,
            "-preset",
            "p5",
            "-rc",
            "vbr",
            "-cq",
            str(params.crf),
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            mp4_path,
        ]

    async def _force_remove_container(self, container_name: str) -> None:
        try:
            proc = await asyncio.create_subprocess_exec(
                "docker",
                "rm",
                "-f",
                container_name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(proc.wait(), timeout=10.0)
        except Exception as exc:
            logger.warning("清理 Blender 容器 %s 失败: %s", container_name, exc)

    async def _run_process_with_guards(
        self,
        cmd: list[str],
        log_path: Path,
        deadline_mono: float,
        cancel_event: asyncio.Event,
        *,
        append_log: bool = False,
        container_name: str | None = None,
    ) -> tuple[int, str | None]:
        mode = "ab" if append_log else "wb"
        with open(log_path, mode) as log_fh:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            wait_task = asyncio.create_task(proc.wait())
            cancel_task = asyncio.create_task(cancel_event.wait())
            try:
                remaining = deadline_mono - time.monotonic()
                if remaining <= 0:
                    await self._terminate_process(proc, container_name)
                    return -1, "timed_out"

                done, pending = await asyncio.wait(
                    [wait_task, cancel_task],
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in pending:
                    t.cancel()
                    try:
                        await t
                    except asyncio.CancelledError:
                        pass

                if cancel_event.is_set() and wait_task not in done:
                    await self._terminate_process(proc, container_name)
                    return -1, "canceled"
                if not done:
                    await self._terminate_process(proc, container_name)
                    return -1, "timed_out"

                rc = wait_task.result()
                return rc, None
            except asyncio.CancelledError:
                await self._terminate_process(proc, container_name)
                raise
            finally:
                if not wait_task.done():
                    wait_task.cancel()
                if not cancel_task.done():
                    cancel_task.cancel()

    async def _terminate_process(
        self,
        proc: asyncio.subprocess.Process,
        container_name: str | None,
    ) -> None:
        if container_name:
            await self._force_remove_container(container_name)
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                pass

    async def run_job(
        self,
        *,
        job_id: str,
        work_dir: Path,
        params_dict: dict[str, Any],
        timeout_seconds: int,
        cancel_event: asyncio.Event,
    ) -> BackendResult:
        params = BlenderParams.model_validate(params_dict)
        input_dir = work_dir / "input"
        scripts_dir = work_dir / "scripts"
        output_dir = work_dir / "output"
        home_dir = work_dir / "home"
        tmp_dir = work_dir / "tmp"
        for d in (input_dir, scripts_dir, output_dir, home_dir, tmp_dir):
            d.mkdir(parents=True, exist_ok=True)

        setup_src = self.settings.blender_render_setup
        if not setup_src.is_file():
            return BackendResult(
                status="failed",
                error_code="misconfigured",
                error_message="缺少 scripts/render_setup.py",
                artifacts=[],
            )
        shutil.copyfile(setup_src, scripts_dir / "render_setup.py")

        log_path = work_dir / "render.log"
        deadline_mono = time.monotonic() + timeout_seconds
        container_name = f"gpugw-blender-{job_id}"
        bl_env = self.build_bl_env(params)
        docker_cmd = self.build_docker_command(job_id, work_dir, bl_env)

        try:
            rc, guard_reason = await self._run_process_with_guards(
                docker_cmd,
                log_path,
                deadline_mono,
                cancel_event,
                append_log=False,
                container_name=container_name,
            )

            if guard_reason == "canceled":
                return self._finalize_result(work_dir, output_dir, log_path, "canceled", "canceled", "任务已取消")
            if guard_reason == "timed_out":
                return self._finalize_result(work_dir, output_dir, log_path, "timed_out", "timed_out", "Blender 渲染超时")
            if rc != 0:
                return self._finalize_result(
                    work_dir,
                    output_dir,
                    log_path,
                    "failed",
                    "blender_failed",
                    f"Blender 容器退出码非零 ({rc})",
                )

            if params.encode:
                ffmpeg_cmd = self.build_ffmpeg_command(output_dir, params)
                ff_rc, ff_guard = await self._run_process_with_guards(
                    ffmpeg_cmd,
                    log_path,
                    deadline_mono,
                    cancel_event,
                    append_log=True,
                    container_name=None,
                )
                if ff_guard == "canceled":
                    return self._finalize_result(work_dir, output_dir, log_path, "canceled", "canceled", "任务已取消")
                if ff_guard == "timed_out":
                    return self._finalize_result(work_dir, output_dir, log_path, "timed_out", "timed_out", "视频编码超时")
                if ff_rc != 0:
                    return self._finalize_result(
                        work_dir,
                        output_dir,
                        log_path,
                        "failed",
                        "ffmpeg_failed",
                        f"ffmpeg NVENC 编码失败 (退出码 {ff_rc})",
                    )

            return self._finalize_result(work_dir, output_dir, log_path, "succeeded", None, None)
        except asyncio.CancelledError:
            self._copy_log_if_exists(log_path, output_dir)
            raise

    def _copy_log_if_exists(self, log_path: Path, output_dir: Path) -> None:
        if log_path.is_file() and not log_path.is_symlink():
            shutil.copyfile(log_path, output_dir / "render.log")

    def _finalize_result(
        self,
        work_dir: Path,
        output_dir: Path,
        log_path: Path,
        status: str,
        error_code: str | None,
        error_message: str | None,
    ) -> BackendResult:
        self._copy_log_if_exists(log_path, output_dir)
        artifacts = collect_artifacts(output_dir)
        total_bytes = sum(int(item.get("size", 0)) for item in artifacts)
        if total_bytes > self.settings.max_output_bytes:
            if status == "succeeded":
                return BackendResult(
                    status="failed",
                    error_code="output_too_large",
                    error_message=f"输出产物超过大小上限 ({self.settings.max_output_bytes} bytes)",
                    artifacts=[],
                )
            artifacts = []
        return BackendResult(
            status=status,
            error_code=error_code,
            error_message=error_message,
            artifacts=artifacts,
        )
