from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import subprocess
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

from app.backends.artifacts import collect_artifacts
from app.backends.blender import BackendResult
from app.config import Settings
from app.db import ApiKeyRecord
from app.models import VIDEO_POSITION_ALIASES, VideoParams
from app.security import safe_resolve_under

logger = logging.getLogger("gpu_gateway")

VIDEO_OPS = ("transcode", "cut", "concat", "overlay")

VIDEO_EXTENSIONS = frozenset(
    {
        ".mp4",
        ".mov",
        ".mkv",
        ".webm",
        ".m4v",
        ".avi",
        ".ts",
        ".mts",
        ".m2ts",
        ".flv",
        ".wmv",
        ".mpg",
        ".mpeg",
        ".ogv",
    }
)

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})

QUALITY_PROFILES: dict[str, dict[str, Any]] = {
    "draft": {
        "nvenc_preset": "p4",
        "nvenc_tune": None,
        "nvenc_multipass": None,
        "nvenc_lookahead": None,
        "nvenc_aq": False,
        "nvenc_b_ref": False,
        "nvenc_cq": 28,
        "x264_preset": "veryfast",
        "x264_crf": 26,
        "x265_preset": "fast",
        "x265_crf": 28,
        "svtav1_preset": "8",
        "svtav1_crf": 34,
        "target_mbps_1080p30": 4.0,
        "max_mbps_1080p30": 6.0,
        "audio_bitrate": "128k",
    },
    "standard": {
        "nvenc_preset": "p5",
        "nvenc_tune": "hq",
        "nvenc_multipass": "qres",
        "nvenc_lookahead": 20,
        "nvenc_aq": True,
        "nvenc_b_ref": False,
        "nvenc_cq": 23,
        "x264_preset": "medium",
        "x264_crf": 21,
        "x265_preset": "medium",
        "x265_crf": 23,
        "svtav1_preset": "6",
        "svtav1_crf": 28,
        "target_mbps_1080p30": 8.0,
        "max_mbps_1080p30": 12.0,
        "audio_bitrate": "192k",
    },
    "high": {
        "nvenc_preset": "p6",
        "nvenc_tune": "hq",
        "nvenc_multipass": "fullres",
        "nvenc_lookahead": 32,
        "nvenc_aq": True,
        "nvenc_b_ref": True,
        "nvenc_cq": 17,
        "x264_preset": "slow",
        "x264_crf": 18,
        "x265_preset": "medium",
        "x265_crf": 20,
        "svtav1_preset": "5",
        "svtav1_crf": 24,
        "target_mbps_1080p30": 16.0,
        "max_mbps_1080p30": 24.0,
        "audio_bitrate": "256k",
    },
    "master": {
        "nvenc_preset": "p7",
        "nvenc_tune": "hq",
        "nvenc_multipass": "fullres",
        "nvenc_lookahead": 32,
        "nvenc_aq": True,
        "nvenc_b_ref": True,
        "nvenc_cq": 12,
        "x264_preset": "slow",
        "x264_crf": 14,
        "x265_preset": "slow",
        "x265_crf": 16,
        "svtav1_preset": "4",
        "svtav1_crf": 18,
        "target_mbps_1080p30": 28.0,
        "max_mbps_1080p30": 45.0,
        "audio_bitrate": "256k",
    },
}

CODEC_BITRATE_FACTOR = {
    "h264": 1.0,
    "hevc": 0.7,
    "av1": 0.55,
}

BASE_PIXELS_PER_SEC = 1920 * 1080 * 30
_BITRATE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kKmMgG]?)\s*$")
_SIZE_RE = re.compile(r"^(\d+)[xX:](\d+)$")
_MP4_CONTAINER_EXTS = {".mp4", ".m4v", ".mov"}
_CAPABILITY_ENCODERS = ("h264_nvenc", "hevc_nvenc", "av1_nvenc", "libx264")


def parse_bitrate_bps(value: str | int | float | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if value <= 0:
            raise ValueError(f"无效码率: {value}")
        return int(value)
    match = _BITRATE_RE.match(str(value))
    if not match:
        raise ValueError(f"无效码率格式: {value}")
    num = float(match.group(1))
    unit = match.group(2).lower()
    if num <= 0:
        raise ValueError(f"码率必须大于 0: {value}")
    mult = {"": 1, "k": 1000, "m": 1_000_000, "g": 1_000_000_000}[unit]
    return int(round(num * mult))


def format_bitrate_arg(bps: int) -> str:
    if bps >= 1_000_000 and bps % 100_000 == 0:
        val = bps / 1_000_000
        return f"{int(val)}M" if val.is_integer() else f"{val:.1f}M"
    return f"{max(1, round(bps / 1000))}k"


def scale_bitrate_mbps(
    base_mbps: float,
    width: int | None,
    height: int | None,
    fps: float | None,
    codec: str = "h264",
) -> float:
    w = width or 1920
    h = height or 1080
    r = fps or 30.0
    ratio = (w * h * r) / BASE_PIXELS_PER_SEC
    ratio = max(0.2, min(ratio, 8.0))
    factor = CODEC_BITRATE_FACTOR.get(codec, 1.0)
    return round(max(1.0, base_mbps * ratio * factor), 2)


def resolve_encoder_name(codec: str, backend: str) -> str:
    if codec == "copy":
        return "copy"
    if backend == "cuda":
        return {"h264": "h264_nvenc", "hevc": "hevc_nvenc", "av1": "av1_nvenc"}[codec]
    return {"h264": "libx264", "hevc": "libx265", "av1": "libsvtav1"}[codec]


def default_audio_bitrate(quality: str) -> str:
    return str(QUALITY_PROFILES[quality]["audio_bitrate"])


def build_bitrate_plan(
    quality: str,
    codec: str = "h264",
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
    bitrate: str | None = None,
    cq: int | None = None,
) -> dict[str, Any]:
    if bitrate is not None and cq is not None:
        raise ValueError("bitrate 与 cq 互斥")
    profile = QUALITY_PROFILES[quality]
    target_mbps = scale_bitrate_mbps(profile["target_mbps_1080p30"], width, height, fps, codec=codec)
    max_mbps = scale_bitrate_mbps(profile["max_mbps_1080p30"], width, height, fps, codec=codec)
    if bitrate is not None:
        bps = parse_bitrate_bps(bitrate)
        assert bps is not None
        max_bps = int(round(bps * 1.5))
        return {
            "mode": "vbr_bitrate",
            "target_bps": bps,
            "maxrate_bps": max_bps,
            "bufsize_bps": max_bps * 2,
            "cq": None,
        }
    effective_cq = int(cq) if cq is not None else int(profile["nvenc_cq"])
    if effective_cq < 0 or effective_cq > 51:
        raise ValueError(f"CQ/CRF 必须在 0 到 51 之间: {effective_cq}")
    max_bps = int(round(max_mbps * 1_000_000))
    return {
        "mode": "vbr_cq",
        "target_bps": int(round(target_mbps * 1_000_000)),
        "maxrate_bps": max_bps,
        "bufsize_bps": max_bps * 2,
        "cq": effective_cq,
    }


def build_video_encoder_args(
    *,
    codec: str,
    backend: str,
    quality: str = "high",
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
    bitrate: str | None = None,
    cq: int | None = None,
    preset: str | None = None,
    pix_fmt: str | None = None,
    hardware_frames: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    if codec == "copy":
        return ["-c:v", "copy"], {"encoder": "copy", "mode": "copy"}
    profile = QUALITY_PROFILES[quality]
    encoder = resolve_encoder_name(codec, backend)
    plan = build_bitrate_plan(
        quality,
        codec=codec,
        width=width,
        height=height,
        fps=fps,
        bitrate=bitrate,
        cq=cq,
    )
    args = ["-c:v", encoder]
    used_preset = preset
    if backend == "cuda":
        nv_preset = preset or str(profile["nvenc_preset"])
        used_preset = nv_preset
        args += ["-preset", nv_preset]
        if profile["nvenc_tune"]:
            args += ["-tune", str(profile["nvenc_tune"])]
        if codec == "h264":
            args += ["-profile:v", "high"]
        elif codec == "hevc":
            args += ["-profile:v", "main10" if (pix_fmt and "10" in pix_fmt) else "main"]
        args += ["-rc", "vbr"]
        if plan["mode"] == "vbr_bitrate":
            args += [
                "-b:v",
                format_bitrate_arg(plan["target_bps"]),
                "-maxrate",
                format_bitrate_arg(plan["maxrate_bps"]),
                "-bufsize",
                format_bitrate_arg(plan["bufsize_bps"]),
            ]
        else:
            args += [
                "-cq",
                str(plan["cq"]),
                "-b:v",
                "0",
                "-maxrate",
                format_bitrate_arg(plan["maxrate_bps"]),
                "-bufsize",
                format_bitrate_arg(plan["bufsize_bps"]),
            ]
        if profile["nvenc_multipass"]:
            args += ["-multipass", str(profile["nvenc_multipass"])]
        if profile["nvenc_lookahead"]:
            args += ["-rc-lookahead", str(profile["nvenc_lookahead"])]
        if profile["nvenc_aq"]:
            args += ["-spatial-aq", "1", "-temporal-aq", "1", "-aq-strength", "8"]
        if profile["nvenc_b_ref"] and codec in ("h264", "hevc"):
            args += ["-bf", "3", "-b_ref_mode", "middle"]
        if pix_fmt and not hardware_frames:
            args += ["-pix_fmt", pix_fmt]
    else:
        if codec == "h264":
            sw_preset = preset or str(profile["x264_preset"])
            used_preset = sw_preset
            args += ["-preset", sw_preset, "-profile:v", "high"]
            if plan["mode"] == "vbr_bitrate":
                args += [
                    "-b:v",
                    format_bitrate_arg(plan["target_bps"]),
                    "-maxrate",
                    format_bitrate_arg(plan["maxrate_bps"]),
                    "-bufsize",
                    format_bitrate_arg(plan["bufsize_bps"]),
                ]
            else:
                crf = int(cq) if cq is not None else int(profile["x264_crf"])
                args += ["-crf", str(crf)]
                plan["cq"] = crf
        elif codec == "hevc":
            sw_preset = preset or str(profile["x265_preset"])
            used_preset = sw_preset
            args += ["-preset", sw_preset]
            if plan["mode"] == "vbr_bitrate":
                args += ["-b:v", format_bitrate_arg(plan["target_bps"])]
            else:
                crf = int(cq) if cq is not None else int(profile["x265_crf"])
                args += ["-crf", str(crf)]
                plan["cq"] = crf
        elif codec == "av1":
            sw_preset = preset or str(profile["svtav1_preset"])
            used_preset = str(sw_preset)
            args += ["-preset", str(sw_preset)]
            if plan["mode"] == "vbr_bitrate":
                args += ["-b:v", format_bitrate_arg(plan["target_bps"])]
            else:
                crf = int(cq) if cq is not None else int(profile["svtav1_crf"])
                args += ["-crf", str(crf)]
                plan["cq"] = crf
        if pix_fmt:
            args += ["-pix_fmt", pix_fmt]
    meta = {
        "encoder": encoder,
        "quality": quality,
        "mode": plan["mode"],
        "target_bps": plan["target_bps"],
        "maxrate_bps": plan["maxrate_bps"],
        "bufsize_bps": plan["bufsize_bps"],
        "cq": plan["cq"],
        "preset": used_preset,
    }
    return args, meta


def _parse_fps(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    try:
        val = float(Fraction(rate_str))
        return round(val, 4) if val > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def _parse_int(value: Any) -> int | None:
    try:
        return int(value) if value not in (None, "", "N/A") else None
    except (TypeError, ValueError):
        return None


def _parse_float(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "", "N/A") else None
    except (TypeError, ValueError):
        return None


def parse_size(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    match = _SIZE_RE.match(str(value).strip())
    if not match:
        raise ValueError(f"无效分辨率格式: {value}")
    w, h = int(match.group(1)), int(match.group(2))
    if w < 16 or h < 16 or w % 2 != 0 or h % 2 != 0:
        raise ValueError(f"分辨率必须为不小于 16 的偶数: {w}x{h}")
    return w, h


def _faststart_args(output_path: Path) -> list[str]:
    if output_path.suffix.lower() in _MP4_CONTAINER_EXTS:
        return ["-movflags", "+faststart"]
    return []


def _resolve_backend(backend: str, codec: str, pix_fmt: str | None = None) -> tuple[str, str | None]:
    if codec == "copy" or backend == "cpu":
        return "cpu", None
    if codec == "h264" and pix_fmt and "10" in pix_fmt:
        reason = "h264_nvenc 不支持 10-bit（p010le）"
        if backend == "cuda":
            raise ValueError(f"{reason}，请改用 hevc 或 cpu")
        return "cpu", f"{reason}，已回退至 CPU"
    return "cuda", None


def _compute_target_dims(
    src_w: int | None,
    src_h: int | None,
    scale: str | None = None,
    height: int | None = None,
) -> tuple[int, int]:
    if scale and height is not None:
        raise ValueError("scale 与 height 互斥")
    if scale:
        dims = parse_size(scale)
        assert dims is not None
        return dims
    if height is not None:
        if height < 16 or height % 2 != 0:
            raise ValueError(f"height 必须为不小于 16 的偶数: {height}")
        if src_w and src_h:
            w = int(round(src_w * (height / src_h)))
            if w % 2 != 0:
                w += 1
            return max(16, w), height
        return -2, height
    return src_w or 1920, src_h or 1080


def _audio_args(
    audio_mode: str,
    has_audio: bool,
    quality: str,
    audio_bitrate: str | None = None,
) -> list[str]:
    if audio_mode == "none" or not has_audio:
        return ["-an"]
    if audio_mode == "copy":
        return ["-c:a", "copy"]
    return ["-c:a", "aac", "-b:a", audio_bitrate or default_audio_bitrate(quality)]


def is_still_image(path: Path, info: dict[str, Any] | None = None) -> bool:
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        return True
    if info is None:
        return False
    fmt = str(info.get("format_name") or "")
    if fmt.endswith("_pipe") or fmt in ("image2", "png_pipe", "jpeg_pipe", "webp_pipe", "bmp_pipe"):
        return True
    video = info.get("video") or {}
    if video.get("nb_frames") == 1 and not info.get("has_audio"):
        return True
    return False


def _resolve_overlay_coords(
    position: str | None = None,
    xy: str | None = None,
    margin: int = 24,
) -> tuple[str, str]:
    if xy is not None:
        parts = str(xy).split(":")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            raise ValueError(f"无效 xy 格式: {xy}")
        return parts[0].strip(), parts[1].strip()
    key = VIDEO_POSITION_ALIASES.get((position or "top-right").lower())
    if not key:
        raise ValueError(f"不支持的位置: {position}")
    m = int(margin)
    mapping = {
        "top-left": (f"{m}", f"{m}"),
        "top-center": ("(W-w)/2", f"{m}"),
        "top-right": (f"W-w-{m}", f"{m}"),
        "center-left": (f"{m}", "(H-h)/2"),
        "center": ("(W-w)/2", "(H-h)/2"),
        "center-right": (f"W-w-{m}", "(H-h)/2"),
        "bottom-left": (f"{m}", f"H-h-{m}"),
        "bottom-center": ("(W-w)/2", f"H-h-{m}"),
        "bottom-right": (f"W-w-{m}", f"H-h-{m}"),
    }
    return mapping[key]


def _resolve_overlay_scale(
    scale_spec: str | None,
    main_w: int,
    ov_w: int | None,
    ov_h: int | None,
) -> tuple[int, int] | None:
    if not scale_spec:
        return None
    s = str(scale_spec).strip()
    size_match = _SIZE_RE.match(s)
    if size_match:
        w, h = int(size_match.group(1)), int(size_match.group(2))
        if w < 2 or h < 2 or w % 2 != 0 or h % 2 != 0:
            raise ValueError(f"叠加尺寸必须为不小于 2 的偶数: {w}x{h}")
        return w, h
    if ":" in s:
        p0, p1 = s.split(":", 1)
        w, h = int(p0), int(p1)
        if w == -2 and h > 0 and ov_w and ov_h:
            w = max(2, int(round(ov_w * (h / ov_h))))
            if w % 2 != 0:
                w += 1
        elif h == -2 and w > 0 and ov_w and ov_h:
            h = max(2, int(round(ov_h * (w / ov_w))))
            if h % 2 != 0:
                h += 1
        return w, h
    factor = float(s)
    if factor <= 0 or factor > 4.0:
        raise ValueError(f"叠加缩放比例超出范围: {factor}")
    target_w = max(2, int(round((main_w or 1920) * factor)))
    if target_w % 2 != 0:
        target_w += 1
    if ov_w and ov_h:
        target_h = max(2, int(round(ov_h * (target_w / ov_w))))
        if target_h % 2 != 0:
            target_h += 1
        return target_w, target_h
    return target_w, -2


def _build_enable_expr(
    start: float | None = None,
    end: float | None = None,
    duration: float | None = None,
) -> str | None:
    if end is not None and duration is not None:
        raise ValueError("end 与 duration 互斥")
    if start is not None and start < 0:
        raise ValueError("start 不能为负数")
    eff_end = end
    if duration is not None:
        if duration <= 0:
            raise ValueError("duration 必须大于 0")
        eff_end = (start or 0.0) + duration
    if start is None and eff_end is None:
        return None
    if start is not None and eff_end is not None:
        if eff_end <= start:
            raise ValueError("end 必须大于 start")
        return f"between(t,{start:.6f},{eff_end:.6f})"
    if start is not None:
        return f"gte(t,{start:.6f})"
    return f"lte(t,{eff_end:.6f})"


def _resolve_concat_copy_compatibility(infos: list[dict[str, Any]]) -> None:
    first = infos[0]["video"] or {}
    ref = (first.get("codec"), first.get("width"), first.get("height"), first.get("pix_fmt"))
    has_audio = bool(infos[0].get("has_audio"))
    for info in infos[1:]:
        v = info["video"] or {}
        cur = (v.get("codec"), v.get("width"), v.get("height"), v.get("pix_fmt"))
        if cur != ref:
            raise ValueError(f"copy 模式要求所有输入规格一致: {ref} != {cur}")
        if bool(info.get("has_audio")) != has_audio:
            raise ValueError("copy 模式要求所有输入音频轨状态一致")


def _tail_log_text(log_path: Path, max_bytes: int = 4096, max_chars: int = 500) -> str:
    try:
        if not log_path.is_file() or log_path.is_symlink():
            return ""
        size = log_path.stat().st_size
        with open(log_path, "rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            raw = fh.read(max_bytes)
        text = raw.decode("utf-8", errors="replace").strip()
        if len(text) > max_chars:
            text = text[-max_chars:]
        return text
    except OSError:
        return ""


def _resolve_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    candidate = Path("/usr/bin") / name
    if candidate.is_file():
        return str(candidate)
    return None


class VideoBackend:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def ffmpeg_bin(self) -> str:
        return _resolve_tool("ffmpeg") or "/usr/bin/ffmpeg"

    def ffprobe_bin(self) -> str:
        return _resolve_tool("ffprobe") or "/usr/bin/ffprobe"

    async def probe_media(self, path: Path, *, timeout: float = 30.0) -> dict[str, Any]:
        cmd = [
            self.ffprobe_bin(),
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
            raise RuntimeError("ffprobe 执行超时") from exc
        if proc.returncode != 0:
            err = stderr_b.decode("utf-8", errors="replace").strip()[-300:]
            raise RuntimeError(f"ffprobe 失败 (rc={proc.returncode}): {err}")
        try:
            raw = json.loads(stdout_b.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"ffprobe 输出解析失败: {exc}") from exc

        fmt = raw.get("format") or {}
        streams = raw.get("streams") or []
        video_streams = [s for s in streams if s.get("codec_type") == "video"]
        audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
        v0 = video_streams[0] if video_streams else None
        a0 = audio_streams[0] if audio_streams else None
        duration = _parse_float(fmt.get("duration"))
        if duration is None and v0 is not None:
            duration = _parse_float(v0.get("duration"))
        video_summary = None
        if v0 is not None:
            fps_avg = _parse_fps(v0.get("avg_frame_rate"))
            fps_r = _parse_fps(v0.get("r_frame_rate"))
            video_summary = {
                "codec": v0.get("codec_name"),
                "width": _parse_int(v0.get("width")),
                "height": _parse_int(v0.get("height")),
                "pix_fmt": v0.get("pix_fmt"),
                "fps": fps_avg or fps_r,
                "duration": _parse_float(v0.get("duration")) or duration,
                "nb_frames": _parse_int(v0.get("nb_frames")),
            }
        return {
            "format_name": fmt.get("format_name"),
            "duration": round(duration, 6) if duration is not None else None,
            "has_video": v0 is not None,
            "has_audio": a0 is not None,
            "video": video_summary,
        }

    def build_transcode_command(
        self,
        *,
        input_path: Path,
        output_path: Path,
        params: VideoParams,
        probe_info: dict[str, Any],
        start_override: float | None = None,
        duration_override: float | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        if not probe_info.get("has_video"):
            raise ValueError("输入文件不包含视频流")
        vinfo = probe_info.get("video") or {}
        src_w = vinfo.get("width")
        src_h = vinfo.get("height")
        src_fps = vinfo.get("fps") or 30.0
        src_pix = str(vinfo.get("pix_fmt") or "")
        codec = params.codec
        eff_start = params.start if start_override is None else start_override
        eff_duration = params.duration if duration_override is None else duration_override
        target_w, target_h = _compute_target_dims(src_w, src_h, scale=params.scale, height=params.height)
        target_fps = float(params.fps) if params.fps is not None else float(src_fps)
        needs_scale = bool(params.scale or params.height is not None)
        eff_backend, fallback_reason = _resolve_backend(params.backend, codec, pix_fmt=params.pix_fmt)
        want_pix_fmt = params.pix_fmt if codec != "copy" else None
        if codec != "copy" and not want_pix_fmt:
            want_pix_fmt = "yuv420p"
        src_is_10bit = any(k in src_pix for k in ("10le", "10be", "p010", "12le", "12be"))
        use_hw_decode = False
        pipeline = "copy" if codec == "copy" else "cpu"
        if codec != "copy" and eff_backend == "cuda":
            can_hw_pix = want_pix_fmt in ("yuv420p", "nv12") or (codec == "hevc" and want_pix_fmt == "p010le")
            can_hw_src = src_pix in ("yuv420p", "nv12", "yuvj420p") or (
                codec == "hevc" and src_pix in ("yuv420p10le", "p010le")
            )
            if can_hw_pix and can_hw_src:
                use_hw_decode = True
                pipeline = "pure_cuda"
            else:
                pipeline = "cpu_filter_nvenc"
                if src_is_10bit and codec == "h264":
                    want_pix_fmt = "yuv420p"

        cmd = [self.ffmpeg_bin(), "-nostdin", "-hide_banner", "-v", "error", "-y"]
        if eff_start is not None:
            cmd += ["-ss", f"{eff_start:.6f}"]
        if use_hw_decode:
            cmd += ["-hwaccel", "cuda", "-hwaccel_device", str(params.gpu), "-hwaccel_output_format", "cuda"]
        cmd += ["-i", str(input_path)]
        if eff_duration is not None:
            cmd += ["-t", f"{eff_duration:.6f}"]
        cmd += ["-map", "0:v:0"]
        if params.audio != "none" and probe_info.get("has_audio"):
            cmd += ["-map", "0:a:0"]
        vfilters: list[str] = []
        if codec != "copy":
            if use_hw_decode:
                if needs_scale and codec == "hevc" and want_pix_fmt == "p010le":
                    vfilters.append(f"scale_cuda={target_w}:{target_h}:format=p010le")
                elif needs_scale:
                    vfilters.append(f"scale_cuda={target_w}:{target_h}")
                elif codec == "hevc" and want_pix_fmt == "p010le" and src_pix != "p010le":
                    vfilters.append("scale_cuda=format=p010le")
            else:
                if needs_scale:
                    vfilters.append(f"scale={target_w}:{target_h}")
                if params.fps is not None:
                    vfilters.append(f"fps={params.fps}")
        if vfilters:
            cmd += ["-vf", ",".join(vfilters)]
        if use_hw_decode and params.fps is not None:
            cmd += ["-r", str(params.fps)]

        enc_args, enc_meta = build_video_encoder_args(
            codec=codec,
            backend=eff_backend,
            quality=params.quality,
            width=target_w if target_w > 0 else (src_w or 1920),
            height=target_h if target_h > 0 else (src_h or 1080),
            fps=target_fps,
            bitrate=params.bitrate,
            cq=params.cq,
            preset=params.preset,
            pix_fmt=want_pix_fmt if codec != "copy" else None,
            hardware_frames=use_hw_decode,
        )
        cmd += enc_args
        if eff_backend == "cuda" and codec != "copy":
            cmd += ["-gpu", str(params.gpu)]
        cmd += _audio_args(params.audio, bool(probe_info.get("has_audio")), params.quality, params.audio_bitrate)
        cmd += _faststart_args(output_path)
        cmd.append(str(output_path))
        meta = {
            "op": params.op,
            "backend": eff_backend,
            "pipeline": pipeline,
            "fallback_reason": fallback_reason,
            "encoder": enc_meta,
        }
        return cmd, meta

    def build_cut_command(
        self,
        *,
        input_path: Path,
        output_path: Path,
        params: VideoParams,
        probe_info: dict[str, Any],
    ) -> tuple[list[str], dict[str, Any]]:
        eff_start = params.start or 0.0
        eff_duration = params.duration
        if params.end is not None:
            eff_duration = params.end - eff_start
        if eff_duration is None or eff_duration <= 0:
            raise ValueError("cut 缺少有效的 duration 或 end")
        return self.build_transcode_command(
            input_path=input_path,
            output_path=output_path,
            params=params,
            probe_info=probe_info,
            start_override=eff_start,
            duration_override=eff_duration,
        )

    def build_concat_command(
        self,
        *,
        inputs: list[Path],
        output_path: Path,
        params: VideoParams,
        probe_infos: list[dict[str, Any]],
        list_file_path: Path | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        if len(inputs) < 2:
            raise ValueError("concat 至少需要 2 个输入文件")
        for info in probe_infos:
            if not info.get("has_video"):
                raise ValueError("concat 输入文件不包含视频流")
        if params.concat_copy:
            _resolve_concat_copy_compatibility(probe_infos)
            if list_file_path is None:
                raise ValueError("concat copy 模式缺少 list 文件")
            cmd = [
                self.ffmpeg_bin(),
                "-nostdin",
                "-hide_banner",
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file_path),
                "-c",
                "copy",
                *_faststart_args(output_path),
                str(output_path),
            ]
            return cmd, {"op": "concat", "backend": "cpu", "pipeline": "copy", "fallback_reason": None}

        v0 = probe_infos[0].get("video") or {}
        if params.size:
            dims = parse_size(params.size)
            assert dims is not None
            target_w, target_h = dims
        else:
            target_w = int(v0.get("width") or 1920)
            target_h = int(v0.get("height") or 1080)
            if target_w % 2 != 0:
                target_w += 1
            if target_h % 2 != 0:
                target_h += 1
        target_fps = float(params.fps) if params.fps is not None else float(v0.get("fps") or 30.0)
        any_audio = params.audio != "none" and any(bool(info.get("has_audio")) for info in probe_infos)
        eff_backend, fallback_reason = _resolve_backend(params.backend, params.codec, pix_fmt="yuv420p")

        cmd = [self.ffmpeg_bin(), "-nostdin", "-hide_banner", "-v", "error", "-y"]
        for path in inputs:
            cmd += ["-i", str(path)]
        filter_parts: list[str] = []
        concat_inputs: list[str] = []
        for idx, info in enumerate(probe_infos):
            filter_parts.append(
                f"[{idx}:v:0]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
                f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
                f"fps={target_fps},format=yuv420p,setpts=PTS-STARTPTS[v{idx}]"
            )
            concat_inputs.append(f"[v{idx}]")
            if any_audio:
                if info.get("has_audio"):
                    filter_parts.append(
                        f"[{idx}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                        f"asetpts=PTS-STARTPTS[a{idx}]"
                    )
                else:
                    dur = info.get("duration") or (info.get("video") or {}).get("duration") or 0.0
                    if dur <= 0:
                        raise ValueError("无音轨输入缺少时长信息，无法生成静音补齐")
                    filter_parts.append(
                        f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{dur:.6f},"
                        f"asetpts=PTS-STARTPTS[a{idx}]"
                    )
                concat_inputs.append(f"[a{idx}]")
        if any_audio:
            filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(probe_infos)}:v=1:a=1[outv][outa]")
        else:
            filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(probe_infos)}:v=1:a=0[outv]")
        cmd += ["-filter_complex", ";".join(filter_parts), "-map", "[outv]"]
        if any_audio:
            cmd += ["-map", "[outa]"]
        enc_args, enc_meta = build_video_encoder_args(
            codec=params.codec,
            backend=eff_backend,
            quality=params.quality,
            width=target_w,
            height=target_h,
            fps=target_fps,
            bitrate=params.bitrate,
            cq=params.cq,
            preset=params.preset,
            pix_fmt="yuv420p",
            hardware_frames=False,
        )
        cmd += enc_args
        if eff_backend == "cuda" and params.codec != "copy":
            cmd += ["-gpu", str(params.gpu)]
        if any_audio:
            cmd += ["-c:a", "aac", "-b:a", params.audio_bitrate or default_audio_bitrate(params.quality)]
        else:
            cmd += ["-an"]
        cmd += _faststart_args(output_path)
        cmd.append(str(output_path))
        meta = {
            "op": "concat",
            "backend": eff_backend,
            "pipeline": "cpu_filter_nvenc" if eff_backend == "cuda" else "cpu",
            "fallback_reason": fallback_reason,
            "encoder": enc_meta,
        }
        return cmd, meta

    def build_overlay_command(
        self,
        *,
        input_path: Path,
        overlay_path: Path,
        output_path: Path,
        params: VideoParams,
        main_info: dict[str, Any],
        ov_info: dict[str, Any],
        force_cpu_filter: bool = False,
    ) -> tuple[list[str], dict[str, Any]]:
        if not main_info.get("has_video"):
            raise ValueError("主输入不包含视频流")
        if not ov_info.get("has_video"):
            raise ValueError("叠加输入不包含视频或图像流")
        mv = main_info.get("video") or {}
        ov = ov_info.get("video") or {}
        main_w = int(mv.get("width") or 1920)
        main_h = int(mv.get("height") or 1080)
        main_fps = float(mv.get("fps") or 30.0)
        main_dur = main_info.get("duration") or mv.get("duration")
        ov_is_image = is_still_image(overlay_path, ov_info)
        ox, oy = _resolve_overlay_coords(position=params.position, xy=params.xy, margin=params.margin)
        enable_expr = _build_enable_expr(start=params.start, end=params.end, duration=params.duration)
        scaled_dims = _resolve_overlay_scale(params.scale, main_w, ov.get("width"), ov.get("height"))
        eff_backend, fallback_reason = _resolve_backend(params.backend, params.codec, pix_fmt="yuv420p")
        main_pix = str(mv.get("pix_fmt") or "")
        ov_pix = str(ov.get("pix_fmt") or "")
        same_video_src = input_path.resolve() == overlay_path.resolve()
        use_pure_cuda = (
            eff_backend == "cuda"
            and not force_cpu_filter
            and not ov_is_image
            and params.opacity == 1.0
            and same_video_src
            and main_pix in ("yuv420p", "nv12")
            and ov_pix in ("yuv420p", "nv12")
        )
        use_hybrid_cuda = (
            eff_backend == "cuda"
            and not force_cpu_filter
            and not use_pure_cuda
            and main_pix in ("yuv420p", "nv12")
        )
        ov_opts = f"x={ox}:y={oy}:eof_action=repeat"
        if ov_is_image:
            ov_opts += ":shortest=1"
        if enable_expr:
            ov_opts += f":enable='{enable_expr}'"

        cmd = [self.ffmpeg_bin(), "-nostdin", "-hide_banner", "-v", "error", "-y"]
        if use_pure_cuda:
            pipeline = "pure_cuda"
            cmd += [
                "-hwaccel",
                "cuda",
                "-hwaccel_device",
                str(params.gpu),
                "-hwaccel_output_format",
                "cuda",
                "-i",
                str(input_path),
                "-hwaccel",
                "cuda",
                "-hwaccel_device",
                str(params.gpu),
                "-hwaccel_output_format",
                "cuda",
                "-i",
                str(overlay_path),
            ]
            parts: list[str] = []
            if scaled_dims:
                sw, sh = scaled_dims
                parts.append(f"[1:v:0]scale_cuda={sw}:{sh}[ov]")
                parts.append(f"[0:v:0][ov]overlay_cuda={ov_opts},scale_cuda={main_w}:{main_h}:format=nv12[outv]")
            else:
                parts.append(f"[0:v:0][1:v:0]overlay_cuda={ov_opts},scale_cuda={main_w}:{main_h}:format=nv12[outv]")
            cmd += ["-filter_complex", ";".join(parts)]
            hw_frames = True
        elif use_hybrid_cuda:
            pipeline = "hybrid_cuda"
            cmd += [
                "-hwaccel",
                "cuda",
                "-hwaccel_device",
                str(params.gpu),
                "-hwaccel_output_format",
                "cuda",
                "-i",
                str(input_path),
            ]
            if ov_is_image:
                cmd += ["-loop", "1"]
            cmd += ["-i", str(overlay_path)]
            ov_chain: list[str] = []
            if scaled_dims:
                sw, sh = scaled_dims
                ov_chain.append(f"scale={sw}:{sh}")
            if params.opacity < 1.0:
                ov_chain.append("format=rgba")
                ov_chain.append(f"colorchannelmixer=aa={params.opacity:.4f}")
                ov_chain.append("format=yuva420p")
            elif ov_is_image or "a" in ov_pix:
                ov_chain.append("format=yuva420p")
            else:
                ov_chain.append("format=yuv420p")
            ov_chain.append("hwupload_cuda")
            parts = [
                "[0:v:0]scale_cuda=format=yuv420p[base]",
                f"[1:v:0]{','.join(ov_chain)}[ov]",
                f"[base][ov]overlay_cuda={ov_opts},scale_cuda={main_w}:{main_h}:format=nv12[outv]",
            ]
            cmd += ["-filter_complex", ";".join(parts)]
            hw_frames = True
        else:
            pipeline = "cpu_filter_nvenc" if eff_backend == "cuda" else "cpu"
            cmd += ["-i", str(input_path)]
            if ov_is_image:
                cmd += ["-loop", "1"]
            cmd += ["-i", str(overlay_path)]
            ov_chain = []
            if scaled_dims:
                sw, sh = scaled_dims
                ov_chain.append(f"scale={sw}:{sh}")
            if params.opacity < 1.0 or ov_is_image:
                ov_chain.append("format=rgba")
                if params.opacity < 1.0:
                    ov_chain.append(f"colorchannelmixer=aa={params.opacity:.4f}")
            ov_label = "[1:v:0]"
            parts = []
            if ov_chain:
                parts.append(f"[1:v:0]{','.join(ov_chain)}[ov]")
                ov_label = "[ov]"
            parts.append(f"[0:v:0]{ov_label}overlay={ov_opts}:format=auto,format=yuv420p[outv]")
            cmd += ["-filter_complex", ";".join(parts)]
            hw_frames = False

        cmd += ["-map", "[outv]"]
        if params.audio != "none" and main_info.get("has_audio"):
            cmd += ["-map", "0:a:0"]
        if ov_is_image and main_dur:
            cmd += ["-t", f"{main_dur:.6f}"]
        enc_args, enc_meta = build_video_encoder_args(
            codec=params.codec,
            backend=eff_backend,
            quality=params.quality,
            width=main_w,
            height=main_h,
            fps=main_fps,
            bitrate=params.bitrate,
            cq=params.cq,
            preset=params.preset,
            pix_fmt="yuv420p",
            hardware_frames=hw_frames,
        )
        cmd += enc_args
        if eff_backend == "cuda" and params.codec != "copy":
            cmd += ["-gpu", str(params.gpu)]
        cmd += _audio_args(params.audio, bool(main_info.get("has_audio")), params.quality, params.audio_bitrate)
        cmd += _faststart_args(output_path)
        cmd.append(str(output_path))
        meta = {
            "op": "overlay",
            "backend": eff_backend,
            "pipeline": pipeline,
            "fallback_reason": fallback_reason,
            "encoder": enc_meta,
        }
        return cmd, meta

    async def _terminate_process(self, proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                pass

    async def _run_process_with_guards(
        self,
        cmd: list[str],
        log_path: Path,
        deadline_mono: float,
        cancel_event: asyncio.Event,
        *,
        append_log: bool = False,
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
                    await self._terminate_process(proc)
                    return -1, "timed_out"
                done, pending = await asyncio.wait(
                    [wait_task, cancel_task],
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                if cancel_event.is_set() and wait_task not in done:
                    await self._terminate_process(proc)
                    return -1, "canceled"
                if not done:
                    await self._terminate_process(proc)
                    return -1, "timed_out"
                return wait_task.result(), None
            except asyncio.CancelledError:
                await self._terminate_process(proc)
                raise
            finally:
                if not wait_task.done():
                    wait_task.cancel()
                if not cancel_task.done():
                    cancel_task.cancel()

    def _copy_log_if_exists(self, log_path: Path, output_dir: Path) -> None:
        if log_path.is_file() and not log_path.is_symlink():
            shutil.copyfile(log_path, output_dir / "video.log")

    def _finalize_result(
        self,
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

    def _resolve_input_file(self, input_dir: Path, rel_path: str) -> Path:
        target = safe_resolve_under(input_dir, rel_path)
        if target.is_symlink() or not target.is_file():
            raise ValueError(f"输入文件无效或不存在: {rel_path}")
        return target

    async def run_job(
        self,
        *,
        job_id: str,
        work_dir: Path,
        params_dict: dict[str, Any],
        params_summary: dict[str, Any] | None = None,
        timeout_seconds: int,
        cancel_event: asyncio.Event,
    ) -> BackendResult:
        del job_id
        params = VideoParams.model_validate(params_dict)
        summary = params_summary or {}
        input_dir = work_dir / "input"
        output_dir = work_dir / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "result.mp4"
        log_path = work_dir / "video.log"
        deadline_mono = time.monotonic() + timeout_seconds

        try:
            list_file_path: Path | None = None
            overlay_ctx: tuple[Path, Path, dict[str, Any], dict[str, Any], str] | None = None
            if params.op == "concat":
                assert params.inputs is not None
                input_paths = [self._resolve_input_file(input_dir, rel) for rel in params.inputs]
                probe_infos = [
                    await self.probe_media(p, timeout=max(1.0, min(30.0, deadline_mono - time.monotonic())))
                    for p in input_paths
                ]
                if params.concat_copy:
                    list_file_path = work_dir / "concat_list.txt"
                    lines = []
                    for p in input_paths:
                        escaped = str(p.resolve()).replace("'", "'\\''")
                        lines.append(f"file '{escaped}'\n")
                    list_file_path.write_text("".join(lines), encoding="utf-8")
                cmd, meta = self.build_concat_command(
                    inputs=input_paths,
                    output_path=output_path,
                    params=params,
                    probe_infos=probe_infos,
                    list_file_path=list_file_path,
                )
            elif params.op == "overlay":
                input_rel = str(summary.get("input_file") or "")
                if not input_rel:
                    raise ValueError("缺少主视频文件记录")
                main_path = self._resolve_input_file(input_dir, input_rel)
                ov_rel = summary.get("overlay_file") or params.overlay_name
                if not ov_rel:
                    raise ValueError("缺少叠加文件")
                ov_path = self._resolve_input_file(input_dir, str(ov_rel))
                main_info = await self.probe_media(
                    main_path,
                    timeout=max(1.0, min(30.0, deadline_mono - time.monotonic())),
                )
                ov_info = await self.probe_media(
                    ov_path,
                    timeout=max(1.0, min(30.0, deadline_mono - time.monotonic())),
                )
                cmd, meta = self.build_overlay_command(
                    input_path=main_path,
                    overlay_path=ov_path,
                    output_path=output_path,
                    params=params,
                    main_info=main_info,
                    ov_info=ov_info,
                )
                overlay_ctx = (main_path, ov_path, main_info, ov_info, str(meta["pipeline"]))
            else:
                input_rel = str(summary.get("input_file") or "")
                if not input_rel:
                    raise ValueError("缺少输入视频文件记录")
                input_path = self._resolve_input_file(input_dir, input_rel)
                probe_info = await self.probe_media(
                    input_path,
                    timeout=max(1.0, min(30.0, deadline_mono - time.monotonic())),
                )
                if params.op == "cut":
                    cmd, meta = self.build_cut_command(
                        input_path=input_path,
                        output_path=output_path,
                        params=params,
                        probe_info=probe_info,
                    )
                else:
                    cmd, meta = self.build_transcode_command(
                        input_path=input_path,
                        output_path=output_path,
                        params=params,
                        probe_info=probe_info,
                    )
        except asyncio.CancelledError:
            self._copy_log_if_exists(log_path, output_dir)
            raise
        except Exception as exc:
            log_path.write_text(f"{exc}\n", encoding="utf-8")
            return self._finalize_result(output_dir, log_path, "failed", "video_failed", str(exc)[:500])

        try:
            rc, guard_reason = await self._run_process_with_guards(
                cmd,
                log_path,
                deadline_mono,
                cancel_event,
                append_log=False,
            )
            if guard_reason == "canceled":
                return self._finalize_result(output_dir, log_path, "canceled", "canceled", "任务已取消")
            if guard_reason == "timed_out":
                return self._finalize_result(output_dir, log_path, "timed_out", "timed_out", "视频处理超时")

            if (
                rc != 0
                and overlay_ctx is not None
                and params.backend == "auto"
                and overlay_ctx[4] in ("pure_cuda", "hybrid_cuda")
            ):
                main_path, ov_path, main_info, ov_info, _ = overlay_ctx
                fb_cmd, _ = self.build_overlay_command(
                    input_path=main_path,
                    overlay_path=ov_path,
                    output_path=output_path,
                    params=params,
                    main_info=main_info,
                    ov_info=ov_info,
                    force_cpu_filter=True,
                )
                rc, guard_reason = await self._run_process_with_guards(
                    fb_cmd,
                    log_path,
                    deadline_mono,
                    cancel_event,
                    append_log=True,
                )
                if guard_reason == "canceled":
                    return self._finalize_result(output_dir, log_path, "canceled", "canceled", "任务已取消")
                if guard_reason == "timed_out":
                    return self._finalize_result(output_dir, log_path, "timed_out", "timed_out", "视频处理超时")

            if rc != 0:
                tail = _tail_log_text(log_path)
                msg = f"ffmpeg 处理失败 (退出码 {rc})"
                if tail:
                    msg = f"{msg}: {tail}"
                return self._finalize_result(output_dir, log_path, "failed", "video_failed", msg)

            return self._finalize_result(output_dir, log_path, "succeeded", None, None)
        except asyncio.CancelledError:
            self._copy_log_if_exists(log_path, output_dir)
            raise

    async def get_capabilities(self, *, key: ApiKeyRecord) -> dict[str, Any]:
        ffmpeg_path = _resolve_tool("ffmpeg")
        version: str | None = None
        encoders = {name: False for name in _CAPABILITY_ENCODERS}

        if ffmpeg_path is not None:
            try:
                proc = await asyncio.create_subprocess_exec(
                    ffmpeg_path,
                    "-version",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
                if proc.returncode == 0:
                    lines = stdout_b.decode("utf-8", errors="replace").splitlines()
                    if lines:
                        version = lines[0].strip()
            except Exception:
                version = None

            try:
                proc = await asyncio.create_subprocess_exec(
                    ffmpeg_path,
                    "-hide_banner",
                    "-encoders",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
                if proc.returncode == 0:
                    text = stdout_b.decode("utf-8", errors="replace")
                    found_encoders: set[str] = set()
                    for line in text.splitlines():
                        parts = line.split()
                        if len(parts) >= 2 and not parts[0].startswith("-"):
                            found_encoders.add(parts[1])
                    for name in _CAPABILITY_ENCODERS:
                        encoders[name] = name in found_encoders
            except Exception:
                pass

        gpu_info: dict[str, Any] | None = None
        nvidia_smi = _resolve_tool("nvidia-smi") or "nvidia-smi"
        try:
            proc = await asyncio.create_subprocess_exec(
                nvidia_smi,
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            if proc.returncode == 0:
                for line in stdout_b.decode("utf-8", errors="replace").splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3:
                        try:
                            mem_mib = int(float(parts[2]))
                        except ValueError:
                            continue
                        gpu_info = {
                            "name": parts[0],
                            "driver_version": parts[1],
                            "memory_total_mib": mem_mib,
                        }
                        break
        except Exception:
            gpu_info = None

        return {
            "enabled": ffmpeg_path is not None,
            "ops": list(VIDEO_OPS),
            "ffmpeg": {"path": ffmpeg_path, "version": version},
            "encoders": encoders,
            "gpu": gpu_info,
            "limits": {
                "key_max_upload_bytes": key.max_upload_bytes,
                "key_max_call_seconds": key.max_call_seconds,
                "max_output_bytes": self.settings.max_output_bytes,
            },
            "profiles": {
                name: {
                    "target_mbps_1080p30": cfg["target_mbps_1080p30"],
                    "max_mbps_1080p30": cfg["max_mbps_1080p30"],
                }
                for name, cfg in QUALITY_PROFILES.items()
            },
        }
