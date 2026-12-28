from __future__ import annotations

import math
import posixpath
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ALLOWED_SCOPES = ("admin", "blender", "comfyui", "ollama", "containers", "training", "agy", "memory", "memory_relay", "video")
ScopeLiteral = Literal["admin", "blender", "comfyui", "ollama", "containers", "training", "agy", "memory", "memory_relay", "video"]
JOB_STATUSES = ("queued", "running", "succeeded", "failed", "canceled", "timed_out")
TERMINAL_JOB_STATUSES = {"succeeded", "failed", "canceled", "timed_out"}
TRAINING_JOB_KINDS = ("assoc_train", "assoc_retriever", "assoc_probe", "custom")

CONTAINER_GPU_MODES = ("none", "exclusive", "shared")
CONTAINER_PROFILES = ("test", "production")
CONTAINER_DESIRED_STATES = ("running", "stopped", "destroyed")
CONTAINER_ACTUAL_STATES = (
    "creating",
    "starting",
    "running",
    "stopping",
    "stopped",
    "exited",
    "failed",
    "destroying",
    "destroyed",
    "missing",
)
CONTAINER_ACTIVE_RESOURCE_STATES = ("creating", "starting", "running", "stopping")
SENSITIVE_MOUNT_PREFIXES = (
    "/proc",
    "/sys",
    "/dev",
    "/etc",
    "/bin",
    "/sbin",
    "/usr",
    "/boot",
    "/lib",
    "/lib64",
    "/run",
    "/var/run",
    "/var/lib/docker",
)

_FRAMES_RE = re.compile(r"^(\d+)(?:-(\d+))?$")
_RES_RE = re.compile(r"^(\d+)[xX](\d+)$")
_LOOK_RE = re.compile(r"^[A-Za-z0-9 _.,()+/-]{1,128}$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_VOLUME_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class KeyCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    scopes: list[ScopeLiteral] = Field(min_length=1)
    gpu_seconds_limit: int | None = Field(default=None, ge=0)
    traffic_bytes_limit: int | None = Field(default=None, ge=0)
    traffic_bytes_bonus: int | None = Field(default=None, ge=0)
    max_call_seconds: int | None = Field(default=None, ge=1, le=86400)
    max_queue_wait_seconds: int | None = Field(default=None, ge=1, le=86400)
    max_upload_bytes: int | None = Field(default=None, ge=1024, le=10 * 1024 * 1024 * 1024)
    container_max_running: int | None = Field(default=None, ge=1, le=1000)
    container_max_total: int | None = Field(default=None, ge=1, le=10000)
    container_max_cpu_cores: float | None = Field(default=None, ge=0.1, le=4096)
    container_max_memory_mib: int | None = Field(default=None, ge=32, le=4 * 1024 * 1024)
    notes: str = Field(default="", max_length=1000)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("name 不能为空")
        return s

    @field_validator("scopes")
    @classmethod
    def _dedup_scopes(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(v))


class KeyPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=120)
    scopes: list[ScopeLiteral] | None = Field(default=None, min_length=1)
    gpu_seconds_limit: int | None = Field(default=None, ge=0)
    clear_gpu_seconds_limit: bool = False
    traffic_bytes_limit: int | None = Field(default=None, ge=0)
    traffic_bytes_bonus: int | None = Field(default=None, ge=0)
    clear_traffic_bytes_limit: bool = False
    max_call_seconds: int | None = Field(default=None, ge=1, le=86400)
    max_queue_wait_seconds: int | None = Field(default=None, ge=1, le=86400)
    max_upload_bytes: int | None = Field(default=None, ge=1024, le=10 * 1024 * 1024 * 1024)
    container_max_running: int | None = Field(default=None, ge=1, le=1000)
    container_max_total: int | None = Field(default=None, ge=1, le=10000)
    container_max_cpu_cores: float | None = Field(default=None, ge=0.1, le=4096)
    container_max_memory_mib: int | None = Field(default=None, ge=32, le=4 * 1024 * 1024)
    clear_container_quota: bool = False
    enabled: bool | None = None
    notes: str | None = Field(default=None, max_length=1000)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not s:
            raise ValueError("name 不能为空")
        return s

    @field_validator("scopes")
    @classmethod
    def _dedup_scopes(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        return list(dict.fromkeys(v))


class KeyOwnerOut(BaseModel):
    id: str
    username: str
    email: str
    name: str


class KeyOut(BaseModel):
    id: str
    name: str
    key_prefix: str
    scopes: list[str]
    gpu_seconds_limit: int | None
    gpu_seconds_used: int
    gpu_seconds_remaining: int | None
    traffic_bytes_limit: int | None = None
    traffic_bytes_bonus: int = 0
    traffic_bytes_used: int = 0
    traffic_ingress_bytes: int = 0
    traffic_egress_bytes: int = 0
    traffic_bytes_remaining: int | None = None
    max_call_seconds: int
    max_queue_wait_seconds: int
    max_upload_bytes: int
    container_max_running: int | None = None
    container_max_total: int | None = None
    container_max_cpu_cores: float | None = None
    container_max_memory_mib: int | None = None
    created_at: str
    last_used_at: str | None
    revoked_at: str | None
    enabled: bool
    notes: str
    next_quota_reset_at: str | None = None
    next_traffic_reset_at: str | None = None
    owner_id: str | None = None
    owner: KeyOwnerOut | None = None


class KeyCreateResponse(KeyOut):
    api_key: str


class MeResponse(BaseModel):
    id: str
    name: str
    key_prefix: str
    scopes: list[str]
    gpu_seconds_limit: int | None
    gpu_seconds_used: int
    gpu_seconds_remaining: int | None
    traffic_bytes_limit: int | None = None
    traffic_bytes_bonus: int = 0
    traffic_bytes_used: int = 0
    traffic_ingress_bytes: int = 0
    traffic_egress_bytes: int = 0
    traffic_bytes_remaining: int | None = None
    max_call_seconds: int
    max_queue_wait_seconds: int
    max_upload_bytes: int
    container_max_running: int | None = None
    container_max_total: int | None = None
    container_max_cpu_cores: float | None = None
    container_max_memory_mib: int | None = None
    created_at: str
    last_used_at: str | None
    enabled: bool
    next_quota_reset_at: str | None = None
    next_traffic_reset_at: str | None = None
    owner_id: str | None = None
    owner: KeyOwnerOut | None = None


class SsoUserOut(BaseModel):
    id: str
    username: str
    email: str
    name: str
    groups: list[str]
    is_admin: bool
    first_seen_at: str
    last_seen_at: str


class SsoAdminUserOut(SsoUserOut):
    key_count: int = 0


class SsoKeyCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    scopes: list[ScopeLiteral] = Field(min_length=1)
    gpu_seconds_limit: int | None = Field(default=None, ge=0)
    traffic_bytes_limit: int | None = Field(default=None, ge=0)
    traffic_bytes_bonus: int | None = Field(default=None, ge=0)
    max_call_seconds: int | None = Field(default=None, ge=1, le=86400)
    max_queue_wait_seconds: int | None = Field(default=None, ge=1, le=86400)
    max_upload_bytes: int | None = Field(default=None, ge=1024, le=10 * 1024 * 1024 * 1024)
    container_max_running: int | None = Field(default=None, ge=1, le=1000)
    container_max_total: int | None = Field(default=None, ge=1, le=10000)
    container_max_cpu_cores: float | None = Field(default=None, ge=0.1, le=4096)
    container_max_memory_mib: int | None = Field(default=None, ge=32, le=4 * 1024 * 1024)
    notes: str | None = Field(default=None, max_length=1000)
    owner_id: str | None = Field(default=None, max_length=256)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("name 不能为空")
        return s

    @field_validator("scopes")
    @classmethod
    def _dedup_scopes(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(v))

    @field_validator("owner_id")
    @classmethod
    def _strip_owner_id(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        return s or None


class SsoKeyPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=120)
    scopes: list[ScopeLiteral] | None = Field(default=None, min_length=1)
    gpu_seconds_limit: int | None = Field(default=None, ge=0)
    clear_gpu_seconds_limit: bool = False
    traffic_bytes_limit: int | None = Field(default=None, ge=0)
    traffic_bytes_bonus: int | None = Field(default=None, ge=0)
    clear_traffic_bytes_limit: bool = False
    max_call_seconds: int | None = Field(default=None, ge=1, le=86400)
    max_queue_wait_seconds: int | None = Field(default=None, ge=1, le=86400)
    max_upload_bytes: int | None = Field(default=None, ge=1024, le=10 * 1024 * 1024 * 1024)
    container_max_running: int | None = Field(default=None, ge=1, le=1000)
    container_max_total: int | None = Field(default=None, ge=1, le=10000)
    container_max_cpu_cores: float | None = Field(default=None, ge=0.1, le=4096)
    container_max_memory_mib: int | None = Field(default=None, ge=32, le=4 * 1024 * 1024)
    clear_container_quota: bool = False
    enabled: bool | None = None
    notes: str | None = Field(default=None, max_length=1000)
    owner_id: str | None = Field(default=None, max_length=256)
    clear_owner: bool = False

    @field_validator("name")
    @classmethod
    def _strip_name(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not s:
            raise ValueError("name 不能为空")
        return s

    @field_validator("scopes")
    @classmethod
    def _dedup_scopes(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        return list(dict.fromkeys(v))

    @field_validator("owner_id")
    @classmethod
    def _strip_owner_id(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        return s or None


class SsoKeyBindOwnerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner_id: str | None = Field(default=None, max_length=256)

    @field_validator("owner_id")
    @classmethod
    def _strip_owner_id(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        return s or None


class SsoBindKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: str = Field(min_length=1, max_length=512)


class ArtifactOut(BaseModel):
    name: str
    size: int
    content_type: str


class JobErrorOut(BaseModel):
    code: str
    message: str


class JobOut(BaseModel):
    id: str
    key_id: str
    kind: Literal["blender", "comfyui", "video", "assoc_train", "assoc_retriever", "assoc_probe", "custom"]
    status: Literal["queued", "running", "succeeded", "failed", "canceled", "timed_out"]
    created_at: str
    started_at: str | None
    finished_at: str | None
    queued_seconds: float | None
    gpu_seconds: int
    timeout_seconds: int
    error: JobErrorOut | None
    params_summary: dict[str, Any]
    prompt_id: str | None = None
    artifacts: list[ArtifactOut]
    artifacts_cleaned_at: str | None = None


class BlenderParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frames: str | None = None
    step: int | None = Field(default=None, ge=1, le=10000)
    samples: int | None = Field(default=None, ge=1, le=10000)
    resolution: str | None = None
    look: str | None = None
    exposure: float | None = Field(default=None, ge=-20.0, le=20.0)
    format: Literal["PNG", "JPEG", "OPEN_EXR"] = "PNG"
    denoise: bool = True
    film_transparent: bool = False
    fps: int | None = Field(default=None, ge=1, le=240)
    encode: bool = False
    codec: Literal["h264", "hevc", "av1"] = "h264"
    crf: int = Field(default=19, ge=0, le=51)
    timeout_seconds: int | None = Field(default=None, ge=1, le=86400)

    @field_validator("frames")
    @classmethod
    def _validate_frames(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        m = _FRAMES_RE.match(s)
        if not m:
            raise ValueError("frames 格式应为 'N' 或 'START-END'")
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) is not None else start
        if start < 1 or end > 100000 or start > end:
            raise ValueError("frames 范围必须在 1..100000 且起始帧不大于结束帧")
        return f"{start}-{end}" if m.group(2) is not None else str(start)

    @field_validator("resolution")
    @classmethod
    def _validate_resolution(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        m = _RES_RE.match(s)
        if not m:
            raise ValueError("resolution 格式应为 WxH")
        w, h = int(m.group(1)), int(m.group(2))
        if not (16 <= w <= 16384 and 16 <= h <= 16384):
            raise ValueError("resolution 宽高范围必须在 16..16384")
        return f"{w}x{h}"

    @field_validator("look")
    @classmethod
    def _validate_look(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not _LOOK_RE.match(s):
            raise ValueError("look 包含不支持的字符或长度超限")
        return s

    @field_validator("exposure")
    @classmethod
    def _validate_exposure(cls, v: float | None) -> float | None:
        if v is None:
            return None
        if not math.isfinite(v):
            raise ValueError("exposure 必须是有限浮点数")
        return v

    @model_validator(mode="after")
    def _validate_encode_format(self) -> "BlenderParams":
        if self.encode and self.format == "OPEN_EXR":
            raise ValueError("encode=true 仅支持 PNG 或 JPEG 输出格式，不支持 OPEN_EXR")
        return self

    @property
    def start_frame(self) -> int:
        if not self.frames:
            return 1
        return int(self.frames.split("-", 1)[0])


def _validate_container_name(v: str) -> str:
    if "\x00" in v or "\r" in v or "\n" in v:
        raise ValueError("name 包含非法字符")
    s = v.strip()
    if not s:
        raise ValueError("name 不能为空")
    return s


def _validate_container_image(v: str) -> str:
    s = v.strip()
    if not s or len(s) > 256:
        raise ValueError("image 长度必须在 1..256 之间")
    if s.startswith("-"):
        raise ValueError("image 不能以 '-' 开头")
    if any(ch.isspace() or ch == "\x00" for ch in s):
        raise ValueError("image 不能包含空白字符或 NUL")
    return s


def _validate_argv_list(v: list[str], field_name: str) -> list[str]:
    if len(v) > 64:
        raise ValueError(f"{field_name} 最多允许 64 项")
    for item in v:
        if len(item) > 512:
            raise ValueError(f"{field_name} 单项长度不能超过 512")
        if "\x00" in item or "\r" in item or "\n" in item:
            raise ValueError(f"{field_name} 不能包含 NUL 或换行符")
    return list(v)


def _validate_abs_container_path(v: str, field_name: str) -> str:
    if "\x00" in v or "\r" in v or "\n" in v:
        raise ValueError(f"{field_name} 包含非法字符")
    s = v.strip()
    if not s.startswith("/"):
        raise ValueError(f"{field_name} 必须是绝对路径")
    if any(part == ".." for part in s.split("/")):
        raise ValueError(f"{field_name} 不允许包含 ..")
    norm = posixpath.normpath(s)
    if norm.startswith("//"):
        norm = "/" + norm.lstrip("/")
    return norm


def _validate_env_map(v: dict[str, str]) -> dict[str, str]:
    if len(v) > 64:
        raise ValueError("env 最多允许 64 项")
    cleaned: dict[str, str] = {}
    for k, val in v.items():
        if not _ENV_KEY_RE.match(k):
            raise ValueError(f"非法环境变量名: {k}")
        if len(val) > 4096 or "\x00" in val or "\r" in val or "\n" in val:
            raise ValueError(f"环境变量 {k} 的值长度超限或包含非法字符")
        cleaned[k] = val
    return cleaned


class ContainerVolumeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    mount_path: str
    read_only: bool = False

    @field_validator("name")
    @classmethod
    def _check_name(cls, v: str) -> str:
        s = v.strip()
        if not _VOLUME_NAME_RE.match(s):
            raise ValueError("卷名仅允许字母数字及 _.-，且首字符必须为字母或数字，长度 1..64")
        return s

    @field_validator("mount_path")
    @classmethod
    def _check_mount_path(cls, v: str) -> str:
        norm = _validate_abs_container_path(v, "mount_path")
        if norm == "/":
            raise ValueError("mount_path 不允许挂载到 /")
        for prefix in SENSITIVE_MOUNT_PREFIXES:
            if norm == prefix or norm.startswith(prefix + "/"):
                raise ValueError(f"mount_path 不允许挂载到敏感路径: {prefix}")
        return norm


def _validate_volumes_list(v: list[ContainerVolumeSpec]) -> list[ContainerVolumeSpec]:
    if len(v) > 16:
        raise ValueError("volumes 最多允许 16 项")
    seen_names: set[str] = set()
    seen_mounts: set[str] = set()
    for vol in v:
        if vol.name in seen_names:
            raise ValueError(f"存在重复卷名: {vol.name}")
        if vol.mount_path in seen_mounts:
            raise ValueError(f"存在重复挂载点: {vol.mount_path}")
        seen_names.add(vol.name)
        seen_mounts.add(vol.mount_path)
    return list(v)


class ContainerPortSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    container_port: int = Field(ge=1, le=65535)
    protocol: Literal["tcp"] = "tcp"


class AssignedPortOut(BaseModel):
    container_port: int
    host_ip: str = "127.0.0.1"
    host_port: int


def _validate_ports_list(v: list[ContainerPortSpec]) -> list[ContainerPortSpec]:
    if len(v) > 5:
        raise ValueError("ports 最多允许 5 个")
    seen: set[int] = set()
    for p in v:
        if p.container_port in seen:
            raise ValueError(f"存在重复端口: {p.container_port}")
        seen.add(p.container_port)
    return list(v)


class ContainerCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    image: str = Field(min_length=1, max_length=256)
    command: list[str] = Field(default_factory=list)
    args: list[str] = Field(default_factory=list)
    working_dir: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    volumes: list[ContainerVolumeSpec] = Field(default_factory=list)
    ports: list[ContainerPortSpec] = Field(default_factory=list)
    cpu_cores: float = Field(default=1.0, ge=0.1, le=64.0)
    memory_mib: int = Field(default=512, ge=32, le=262144)
    gpu_mode: Literal["none", "exclusive", "shared"] = "none"
    vram_budget_mib: int | None = Field(default=None, ge=0, le=262144)
    pids_limit: int = Field(default=128, ge=16, le=4096)
    shm_size_mib: int = Field(default=64, ge=16, le=4096)
    max_runtime_seconds: int | None = Field(default=None, ge=1, le=86400)
    profile: Literal["test", "production"] = "test"
    persistent: bool | None = None
    auto_sleep_seconds: int | None = Field(default=None, ge=0, le=2592000)
    destroy_after_seconds: int | None = Field(default=None, ge=0, le=2592000)

    @field_validator("name")
    @classmethod
    def _check_name(cls, v: str) -> str:
        return _validate_container_name(v)

    @field_validator("image")
    @classmethod
    def _check_image(cls, v: str) -> str:
        return _validate_container_image(v)

    @field_validator("command")
    @classmethod
    def _check_command(cls, v: list[str]) -> list[str]:
        return _validate_argv_list(v, "command")

    @field_validator("args")
    @classmethod
    def _check_args(cls, v: list[str]) -> list[str]:
        return _validate_argv_list(v, "args")

    @field_validator("working_dir")
    @classmethod
    def _check_working_dir(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return _validate_abs_container_path(v, "working_dir")

    @field_validator("env")
    @classmethod
    def _check_env(cls, v: dict[str, str]) -> dict[str, str]:
        return _validate_env_map(v)

    @field_validator("volumes")
    @classmethod
    def _check_volumes(cls, v: list[ContainerVolumeSpec]) -> list[ContainerVolumeSpec]:
        return _validate_volumes_list(v)

    @field_validator("ports")
    @classmethod
    def _check_ports(cls, v: list[ContainerPortSpec]) -> list[ContainerPortSpec]:
        return _validate_ports_list(v)

    @field_validator("cpu_cores")
    @classmethod
    def _check_cpu(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("cpu_cores 必须是有限浮点数")
        return v

    @model_validator(mode="after")
    def _validate_shared_vram(self) -> "ContainerCreateRequest":
        if self.gpu_mode == "shared" and (self.vram_budget_mib is None or self.vram_budget_mib < 256):
            raise ValueError("gpu_mode=shared 必须提供 vram_budget_mib且至少 256 MiB")
        return self


class ContainerPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=120)
    image: str | None = Field(default=None, min_length=1, max_length=256)
    command: list[str] | None = None
    args: list[str] | None = None
    working_dir: str | None = None
    clear_working_dir: bool = False
    env: dict[str, str] | None = None
    volumes: list[ContainerVolumeSpec] | None = None
    ports: list[ContainerPortSpec] | None = None
    cpu_cores: float | None = Field(default=None, ge=0.1, le=64.0)
    memory_mib: int | None = Field(default=None, ge=32, le=262144)
    gpu_mode: Literal["none", "exclusive", "shared"] | None = None
    vram_budget_mib: int | None = Field(default=None, ge=0, le=262144)
    clear_vram_budget: bool = False
    pids_limit: int | None = Field(default=None, ge=16, le=4096)
    shm_size_mib: int | None = Field(default=None, ge=16, le=4096)
    max_runtime_seconds: int | None = Field(default=None, ge=1, le=86400)
    profile: Literal["test", "production"] | None = None
    persistent: bool | None = None
    auto_sleep_seconds: int | None = Field(default=None, ge=0, le=2592000)
    clear_auto_sleep_seconds: bool = False
    destroy_after_seconds: int | None = Field(default=None, ge=0, le=2592000)
    clear_destroy_after_seconds: bool = False

    @field_validator("name")
    @classmethod
    def _check_name(cls, v: str | None) -> str | None:
        return None if v is None else _validate_container_name(v)

    @field_validator("image")
    @classmethod
    def _check_image(cls, v: str | None) -> str | None:
        return None if v is None else _validate_container_image(v)

    @field_validator("command")
    @classmethod
    def _check_command(cls, v: list[str] | None) -> list[str] | None:
        return None if v is None else _validate_argv_list(v, "command")

    @field_validator("args")
    @classmethod
    def _check_args(cls, v: list[str] | None) -> list[str] | None:
        return None if v is None else _validate_argv_list(v, "args")

    @field_validator("working_dir")
    @classmethod
    def _check_working_dir(cls, v: str | None) -> str | None:
        return None if v is None else _validate_abs_container_path(v, "working_dir")

    @field_validator("env")
    @classmethod
    def _check_env(cls, v: dict[str, str] | None) -> dict[str, str] | None:
        return None if v is None else _validate_env_map(v)

    @field_validator("volumes")
    @classmethod
    def _check_volumes(cls, v: list[ContainerVolumeSpec] | None) -> list[ContainerVolumeSpec] | None:
        return None if v is None else _validate_volumes_list(v)

    @field_validator("ports")
    @classmethod
    def _check_ports(cls, v: list[ContainerPortSpec] | None) -> list[ContainerPortSpec] | None:
        return None if v is None else _validate_ports_list(v)

    @field_validator("cpu_cores")
    @classmethod
    def _check_cpu(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError("cpu_cores 必须是有限浮点数")
        return v


class ContainerDestroyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    remove_volumes: bool = False


class ContainerBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["start", "stop", "destroy", "restart"]
    container_ids: list[str] = Field(min_length=1, max_length=50)
    best_effort: bool = True
    remove_volumes: bool = False


class ContainerOut(BaseModel):
    id: str
    name: str
    key_id: str
    owner_id: str | None
    image: str
    command: list[str]
    args: list[str]
    working_dir: str | None
    env_keys: list[str]
    volumes: list[ContainerVolumeSpec]
    ports: list[ContainerPortSpec] = Field(default_factory=list)
    assigned_ports: list[AssignedPortOut] = Field(default_factory=list)
    cpu_cores: float
    memory_mib: int
    gpu_mode: str
    vram_budget_mib: int | None
    pids_limit: int
    shm_size_mib: int
    max_runtime_seconds: int
    effective_max_runtime_seconds: int | None
    profile: str = "test"
    persistent: bool = False
    auto_sleep_seconds: int = 600
    destroy_after_seconds: int = 3600
    last_active_at: str | None = None
    last_stop_reason: str | None = None
    desired_state: str
    actual_state: str
    container_name: str
    created_at: str
    updated_at: str
    started_at: str | None
    stopped_at: str | None
    last_error_code: str | None
    last_error_message: str | None
    last_exit_code: int | None


class ContainerErrorOut(BaseModel):
    code: str
    message: str


class ContainerBatchItemResult(BaseModel):
    container_id: str
    ok: bool
    container: ContainerOut | None = None
    error: ContainerErrorOut | None = None


class ContainerBatchResponse(BaseModel):
    ok: bool
    results: list[ContainerBatchItemResult]


class ContainerQuotaOut(BaseModel):
    key_id: str
    limits: dict[str, Any]
    usage: dict[str, Any]


class AuditEventOut(BaseModel):
    id: int
    actor_type: str
    actor_id: str
    action: str
    target_type: str
    target_id: str
    result: str
    detail: dict[str, Any]
    created_at: str


class ContainerImageOut(BaseModel):
    image: str
    id: str
    size: str
    allowed: bool


class ContainerImagePullRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image: str = Field(min_length=1, max_length=256)

    @field_validator("image")
    @classmethod
    def _check_image(cls, v: str) -> str:
        return _validate_container_image(v)


class ContainerLogsOut(BaseModel):
    container_id: str
    container_name: str
    tail: int
    timestamps: bool
    truncated: bool
    text: str


_ASSET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _validate_asset_name(v: str) -> str:
    s = v.strip()
    if not _ASSET_NAME_RE.match(s):
        raise ValueError("name 仅允许字母数字及 _.-，且首字符必须为字母或数字，长度 1..64")
    return s


class TrainingAssetRegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["model", "dataset"]
    name: str = Field(min_length=1, max_length=64)

    @field_validator("name")
    @classmethod
    def _check_name(cls, v: str) -> str:
        return _validate_asset_name(v)


class TrainingAssetOut(BaseModel):
    id: str
    kind: str
    name: str
    size_bytes: int
    sha256: str
    metadata: dict[str, Any]
    created_at: str


def _check_finite(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} 必须是有限浮点数")
    return value


class TrainingTrainRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: int = Field(default=1000, ge=1, le=100000)
    warmup_steps: int | None = Field(default=None, ge=0, le=100000)
    batch_size: int = Field(default=2, ge=1, le=64)
    eval_every: int = Field(default=100, ge=1, le=100000)
    eval_size: int = Field(default=100, ge=1, le=10000)
    max_length: int = Field(default=128, ge=8, le=2048)
    calibration_size: int = Field(default=100, ge=1, le=100000)
    seed: int = Field(default=1234, ge=0, le=2**31 - 1)
    router_supervision: Literal["oracle", "hint"] = "oracle"
    oracle_mode: Literal["replacement", "skip"] = "replacement"
    oracle_weight: float = Field(default=1.0, ge=0.0, le=1000.0)
    policy_weight: float | None = Field(default=None, ge=0.0, le=1000.0)
    oracle_min_gain: float = Field(default=0.0, ge=0.0, le=1000.0)
    oracle_refresh_every: int = Field(default=0, ge=0, le=100000)
    max_skip_mlp: Literal[1, 2, 3] = 2
    assoc_stride: Literal[2, 3, 4] = 3
    max_trigger_tokens: int | dict[str, int | None] | None = 4
    router_lr: float = Field(default=0.0005, gt=0.0, le=10.0)
    film_lr: float = Field(default=0.0001, gt=0.0, le=10.0)
    clip: float = Field(default=1.0, gt=0.0, le=1000.0)
    tiny: bool = False
    train_backbone: bool = False
    no_routing: bool = False
    backbone_lr: float = Field(default=0.001, gt=0.0, le=10.0)

    @field_validator("max_trigger_tokens", mode="before")
    @classmethod
    def _check_trigger_tokens(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("max_trigger_tokens 必须是非负整数、对象或 null")
        if isinstance(v, int):
            if v < 0:
                raise ValueError("max_trigger_tokens 必须是非负整数")
            return v
        if isinstance(v, dict):
            out: dict[str, int | None] = {}
            for raw_key, raw_val in v.items():
                if isinstance(raw_key, bool):
                    raise ValueError("max_trigger_tokens 的键必须是正整数 block 号")
                try:
                    key_int = int(str(raw_key).strip())
                except (TypeError, ValueError):
                    raise ValueError("max_trigger_tokens 的键必须是正整数 block 号") from None
                if key_int < 1:
                    raise ValueError("max_trigger_tokens 的键必须是正整数 block 号")
                if raw_val is None:
                    out[str(key_int)] = None
                elif isinstance(raw_val, bool) or not isinstance(raw_val, int) or raw_val < 0:
                    raise ValueError("max_trigger_tokens 的值必须是非负整数或 null")
                else:
                    out[str(key_int)] = raw_val
            return out
        raise ValueError("max_trigger_tokens 必须是非负整数、对象或 null")

    @field_validator("oracle_weight", "policy_weight", "oracle_min_gain", "router_lr", "film_lr", "clip", "backbone_lr")
    @classmethod
    def _finite(cls, v: float | None, info) -> float | None:
        if v is None:
            return None
        return _check_finite(v, info.field_name)

    @model_validator(mode="after")
    def _validate_combinations(self) -> "TrainingTrainRecipe":
        warmup = self.warmup_steps if self.warmup_steps is not None else (0 if self.no_routing else 50)
        if warmup > self.steps:
            raise ValueError("warmup_steps 必须在 0..steps 之间")
        if self.train_backbone and not self.tiny:
            raise ValueError("train_backbone 仅支持 tiny 模式（Qwen3 主干续训尚未支持）")
        if self.no_routing and (not self.train_backbone or not self.tiny or warmup != 0):
            raise ValueError("no_routing 需要 tiny + train_backbone 且 warmup_steps=0")
        if self.oracle_refresh_every > 0 and (
            not self.train_backbone
            or self.no_routing
            or self.router_supervision != "oracle"
            or self.oracle_weight <= 0
        ):
            raise ValueError("oracle_refresh_every 仅用于可训练主干 + oracle 监督 + oracle_weight>0")
        return self

    @property
    def effective_warmup_steps(self) -> int:
        return self.warmup_steps if self.warmup_steps is not None else (0 if self.no_routing else 50)

    @property
    def effective_policy_weight(self) -> float:
        if self.policy_weight is not None:
            return self.policy_weight
        return 0.01 if self.router_supervision == "oracle" else 1.0


class TrainingRetrieverRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["replacement", "skip"] = "replacement"
    hidden: int = Field(default=0, ge=0, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=1000.0)
    epochs: int = Field(default=20, ge=1, le=10000)
    batch_size: int = Field(default=64, ge=1, le=4096)
    lr: float = Field(default=0.001, gt=0.0, le=10.0)
    seed: int = Field(default=1234, ge=0, le=2**31 - 1)

    @field_validator("temperature", "lr")
    @classmethod
    def _finite(cls, v: float, info) -> float:
        return _check_finite(v, info.field_name)


class TrainingProbeRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequences: int = Field(default=100, ge=2, le=100000)
    tokens_per_sequence: int = Field(default=2, ge=1, le=100)
    natural: bool = False
    batch_size: int = Field(default=4, ge=1, le=1024)
    max_length: int = Field(default=128, ge=8, le=2048)
    window: int = Field(default=8, ge=1, le=1024)
    radius: Literal[1, 2, 3] = 3
    blocks: list[int] | None = None
    strides: list[Literal[2, 3, 4]] | None = None
    bootstrap: int = Field(default=500, ge=1, le=100000)
    min_gain: float = Field(default=0.0, ge=0.0, le=1000.0)
    seed: int = Field(default=1234, ge=0, le=2**31 - 1)
    tiny: bool = False

    @field_validator("min_gain")
    @classmethod
    def _finite(cls, v: float) -> float:
        return _check_finite(v, "min_gain")

    @model_validator(mode="after")
    def _validate_blocks(self) -> "TrainingProbeRecipe":
        if self.blocks is not None and self.strides is not None:
            raise ValueError("blocks 与 strides 不能同时指定")
        if self.blocks is not None:
            if not self.blocks:
                raise ValueError("blocks 不能为空")
            if any(b < 1 or b > 1024 for b in self.blocks):
                raise ValueError("blocks 必须在 1..1024")
            self.blocks = sorted(set(self.blocks))
        if self.strides is not None:
            if not self.strides:
                raise ValueError("strides 不能为空")
            self.strides = sorted(set(self.strides))
        return self

    @property
    def effective_strides(self) -> list[int]:
        if self.blocks is not None:
            return []
        return list(self.strides) if self.strides is not None else [3]


class TrainingScriptOut(BaseModel):
    id: str
    key_id: str
    name: str
    description: str
    entrypoint: str
    source_filename: str
    size_bytes: int
    upload_bytes: int
    sha256: str
    file_count: int
    files: list[str]
    created_at: str


class TrainingJobCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["assoc_train", "assoc_retriever", "assoc_probe", "custom"]
    base_model: str | None = Field(default=None, min_length=1, max_length=64)
    dataset: str | None = Field(default=None, min_length=1, max_length=64)
    probe_job_id: str | None = Field(default=None, min_length=1, max_length=128)
    script_id: str | None = Field(default=None, min_length=1, max_length=128)
    script_args: list[str] = Field(default_factory=list, max_length=64)
    recipe: dict[str, Any] = Field(default_factory=dict)
    resume_checkpoint_id: str | None = Field(default=None, min_length=1, max_length=128)
    timeout_seconds: int | None = Field(default=None, ge=1, le=86400)
    runtime: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("script_args")
    @classmethod
    def _validate_script_args(cls, v: list[str]) -> list[str]:
        total = 0
        for arg in v:
            if not isinstance(arg, str) or len(arg) > 1024:
                raise ValueError("script_args 每项必须是长度不超过 1024 的字符串")
            if "\x00" in arg:
                raise ValueError("script_args 不能包含 NUL 字符")
            total += len(arg)
        if total > 16384:
            raise ValueError("script_args 总长度不能超过 16384 字符")
        return v


_VIDEO_BITRATE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kKmMgG]?)\s*$")
_VIDEO_SIZE_RE = re.compile(r"^(\d+)[xX:](\d+)$")
_VIDEO_PRESET_RE = re.compile(r"^[A-Za-z0-9_-]{1,16}$")
_VIDEO_PIX_FMT_RE = re.compile(r"^[a-z0-9_]{1,24}$")
_VIDEO_EXPR_RE = re.compile(r"^[A-Za-z0-9_+\-*/().,\s]{1,64}$")

VIDEO_POSITION_ALIASES = {
    "top-left": "top-left",
    "tl": "top-left",
    "top-center": "top-center",
    "tc": "top-center",
    "top-right": "top-right",
    "tr": "top-right",
    "center-left": "center-left",
    "cl": "center-left",
    "center": "center",
    "c": "center",
    "center-right": "center-right",
    "cr": "center-right",
    "bottom-left": "bottom-left",
    "bl": "bottom-left",
    "bottom-center": "bottom-center",
    "bc": "bottom-center",
    "bottom-right": "bottom-right",
    "br": "bottom-right",
}


def _validate_video_rel_path(value: str, field_name: str) -> str:
    if not value or "\x00" in value or "\\" in value:
        raise ValueError(f"{field_name} 包含非法字符")
    if value.startswith("/"):
        raise ValueError(f"{field_name} 不允许绝对路径")
    parts = [p for p in value.split("/") if p != ""]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"{field_name} 不允许路径穿越")
    return "/".join(parts)


def _validate_video_even_size(value: str, field_name: str, *, min_dim: int = 16) -> str:
    m = _VIDEO_SIZE_RE.match(value.strip())
    if not m:
        raise ValueError(f"{field_name} 格式应为 WxH")
    w, h = int(m.group(1)), int(m.group(2))
    if w < min_dim or h < min_dim or w % 2 != 0 or h % 2 != 0:
        raise ValueError(f"{field_name} 必须为不小于 {min_dim} 的偶数")
    return f"{w}x{h}"


def _validate_video_bitrate(value: str, field_name: str) -> str:
    s = value.strip()
    m = _VIDEO_BITRATE_RE.match(s)
    if not m:
        raise ValueError(f"{field_name} 格式无效（示例：16M、8000k）")
    num = float(m.group(1))
    if not math.isfinite(num) or num <= 0:
        raise ValueError(f"{field_name} 必须大于 0")
    return s


class VideoParams(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    op: Literal["transcode", "cut", "concat", "overlay"]
    codec: Literal["h264", "hevc", "av1", "copy"] = "h264"
    quality: Literal["draft", "standard", "high", "master"] = "high"
    bitrate: str | None = None
    cq: int | None = Field(default=None, ge=0, le=51)
    preset: str | None = None
    audio: Literal["aac", "copy", "none"] = "aac"
    audio_bitrate: str | None = None
    backend: Literal["auto", "cuda", "cpu"] = "auto"
    gpu: int = Field(default=0, ge=0, le=16)
    timeout_seconds: int | None = Field(default=None, ge=1, le=86400)

    scale: str | None = None
    height: int | None = Field(default=None, ge=16, le=16384)
    fps: float | None = Field(default=None, gt=0, le=240)
    pix_fmt: str | None = None
    start: float | None = Field(default=None, ge=0)
    duration: float | None = Field(default=None, gt=0)
    end: float | None = Field(default=None, gt=0)

    inputs: list[str] | None = None
    concat_copy: bool = Field(default=False, alias="copy")
    size: str | None = None

    position: str | None = None
    xy: str | None = None
    margin: int = Field(default=24, ge=0, le=10000)
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    overlay_name: str | None = None

    @field_validator("bitrate")
    @classmethod
    def _check_bitrate(cls, v: str | None) -> str | None:
        return None if v is None else _validate_video_bitrate(v, "bitrate")

    @field_validator("audio_bitrate")
    @classmethod
    def _check_audio_bitrate(cls, v: str | None) -> str | None:
        return None if v is None else _validate_video_bitrate(v, "audio_bitrate")

    @field_validator("preset")
    @classmethod
    def _check_preset(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not _VIDEO_PRESET_RE.match(s):
            raise ValueError("preset 格式无效")
        return s

    @field_validator("pix_fmt")
    @classmethod
    def _check_pix_fmt(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not _VIDEO_PIX_FMT_RE.match(s):
            raise ValueError("pix_fmt 格式无效")
        return s

    @field_validator("fps", "start", "duration", "end", "opacity")
    @classmethod
    def _check_video_floats(cls, v: float | None, info) -> float | None:
        if v is None:
            return None
        return _check_finite(v, info.field_name)

    @field_validator("height")
    @classmethod
    def _check_even_height(cls, v: int | None) -> int | None:
        if v is not None and v % 2 != 0:
            raise ValueError("height 必须为偶数")
        return v

    @field_validator("size")
    @classmethod
    def _check_size(cls, v: str | None) -> str | None:
        return None if v is None else _validate_video_even_size(v, "size", min_dim=16)

    @field_validator("position")
    @classmethod
    def _check_position(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip().lower()
        canonical = VIDEO_POSITION_ALIASES.get(s)
        if not canonical:
            raise ValueError(f"不支持的位置: {v}")
        return canonical

    @field_validator("xy")
    @classmethod
    def _check_xy(cls, v: str | None) -> str | None:
        if v is None:
            return None
        parts = v.split(":")
        if len(parts) != 2:
            raise ValueError("xy 格式应为 'x_expr:y_expr'")
        p0, p1 = parts[0].strip(), parts[1].strip()
        if not p0 or not p1 or not _VIDEO_EXPR_RE.match(p0) or not _VIDEO_EXPR_RE.match(p1):
            raise ValueError("xy 表达式包含不支持的字符或为空")
        return f"{p0}:{p1}"

    @field_validator("inputs")
    @classmethod
    def _check_inputs(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        if len(v) > 100:
            raise ValueError("inputs 最多允许 100 项")
        return [_validate_video_rel_path(item, "inputs") for item in v]

    @field_validator("overlay_name")
    @classmethod
    def _check_overlay_name(cls, v: str | None) -> str | None:
        return None if v is None else _validate_video_rel_path(v, "overlay_name")

    @model_validator(mode="after")
    def _validate_video_combinations(self) -> "VideoParams":
        if self.bitrate is not None and self.cq is not None:
            raise ValueError("bitrate 与 cq 互斥")
        if self.codec == "copy" and self.op != "transcode":
            raise ValueError("codec=copy 仅适用于 op=transcode")
        if self.codec == "h264" and self.pix_fmt and "10" in self.pix_fmt and self.backend == "cuda":
            raise ValueError("h264_nvenc 不支持 10-bit pix_fmt，请改用 hevc 或 backend=cpu")

        if self.op == "transcode":
            if self.scale is not None and self.height is not None:
                raise ValueError("scale 与 height 互斥")
            if self.scale is not None:
                self.scale = _validate_video_even_size(self.scale, "scale", min_dim=16)
            if self.codec == "copy" and (
                self.scale is not None
                or self.height is not None
                or self.fps is not None
                or self.pix_fmt is not None
            ):
                raise ValueError("codec=copy 不可与 scale/height/fps/pix_fmt 同时使用")
        elif self.op == "cut":
            if self.duration is not None and self.end is not None:
                raise ValueError("duration 与 end 互斥")
            if self.duration is None and self.end is None:
                raise ValueError("op=cut 必须提供 duration 或 end")
            eff_start = self.start or 0.0
            if self.end is not None and self.end <= eff_start:
                raise ValueError("end 必须大于 start")
        elif self.op == "concat":
            if not self.inputs or len(self.inputs) < 2:
                raise ValueError("op=concat 至少需要 2 个 inputs")
        elif self.op == "overlay":
            if self.end is not None and self.duration is not None:
                raise ValueError("end 与 duration 互斥")
            if self.start is not None and self.end is not None and self.end <= self.start:
                raise ValueError("end 必须大于 start")
            if self.scale is not None:
                s = self.scale.strip()
                size_m = _VIDEO_SIZE_RE.match(s)
                if size_m:
                    w, h = int(size_m.group(1)), int(size_m.group(2))
                    if w < 2 or h < 2 or w % 2 != 0 or h % 2 != 0:
                        raise ValueError("overlay scale 尺寸必须为不小于 2 的偶数")
                    self.scale = f"{w}x{h}"
                elif ":" in s:
                    p0, p1 = s.split(":", 1)
                    try:
                        w, h = int(p0), int(p1)
                    except ValueError as exc:
                        raise ValueError("overlay scale 格式无效") from exc
                    if not (
                        (w == -2 and h >= 2 and h % 2 == 0)
                        or (h == -2 and w >= 2 and w % 2 == 0)
                        or (w >= 2 and h >= 2 and w % 2 == 0 and h % 2 == 0)
                    ):
                        raise ValueError("overlay scale 比例参数无效")
                    self.scale = f"{w}:{h}"
                else:
                    try:
                        factor = float(s)
                    except ValueError as exc:
                        raise ValueError("overlay scale 格式无效") from exc
                    if not math.isfinite(factor) or factor <= 0 or factor > 4.0:
                        raise ValueError("overlay scale 比例必须在 (0, 4.0] 范围内")
                    self.scale = s
        return self
