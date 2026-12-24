from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_RUN_USER_RE = re.compile(r"^(\d+:\d+|[A-Za-z_][A-Za-z0-9_.-]{0,63})$")
_DOCKER_NET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _parse_env_file(env_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        values[key] = val
    return values


def _env_get(env_file_map: dict[str, str], name: str, default: str) -> str:
    if name in os.environ:
        return os.environ[name]
    return env_file_map.get(name, default)


def _env_bool(env_file_map: dict[str, str], name: str, default: bool) -> bool:
    raw = _env_get(env_file_map, name, "true" if default else "false").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _env_int(env_file_map: dict[str, str], name: str, default: int) -> int:
    raw = _env_get(env_file_map, name, "").strip()
    if not raw:
        return default
    return int(raw)


def _env_float(env_file_map: dict[str, str], name: str, default: float) -> float:
    raw = _env_get(env_file_map, name, "").strip()
    if not raw:
        return default
    return float(raw)


def _parse_csv_tuple(raw: str) -> tuple[str, ...]:
    items: list[str] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in items:
            items.append(cleaned)
    return tuple(items)


def _env_secret(env_file_map: dict[str, str], name: str, file_name: str) -> str:
    raw = _env_get(env_file_map, name, "").strip()
    if raw:
        return raw
    path_raw = _env_get(env_file_map, file_name, "").strip()
    if not path_raw:
        return ""
    path = Path(path_raw).expanduser()
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _env_positive_float(env_file_map: dict[str, str], name: str, default: float) -> float:
    raw = _env_get(env_file_map, name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    if not math.isfinite(val) or val <= 0:
        return default
    return val


@dataclass(frozen=True)
class LlamaAssocModel:
    id: str
    backbone: Path
    sidecar: str = "-"
    title: str = ""
    subtitle: str = ""

    @property
    def assoc(self) -> bool:
        return self.sidecar != "-"


@dataclass(frozen=True)
class Settings:
    project_root: Path
    data_dir: Path
    bind_host: str
    port: int
    public_base_url: str
    comfyui_url: str
    ollama_url: str
    comfyui_auto_start: bool
    comfyui_stop_after_job: bool
    ollama_auto_start: bool
    ollama_unload_after_request: bool
    blender_container_image: str
    blender_container_user: str
    blender_render_setup: Path
    job_retention_days: int
    retention_cleanup_interval_seconds: int
    default_max_upload_bytes: int
    max_output_bytes: int
    default_max_queue_wait_seconds: int
    default_max_call_seconds: int
    default_job_timeout_seconds: int
    service_start_timeout_seconds: int
    ollama_max_body_bytes: int
    comfyui_poll_interval_seconds: float
    use_sudo_systemctl: bool
    quota_reset_interval_days: int = 7
    quota_reset_check_interval_seconds: float = 60.0
    sso_enabled: bool = True
    sso_proxy_secret: str = ""
    sso_proxy_secret_header: str = "X-Gateway-SSO-Secret"
    sso_allow_unverified_headers: bool = False
    sso_admin_groups: tuple[str, ...] = ("admins",)
    sso_self_service_default_gpu_seconds: int = 3600
    sso_self_service_default_max_call_seconds: int = 1800
    container_enabled: bool = False
    container_image_allowlist: tuple[str, ...] = ()
    container_pull_policy: str = "never"
    container_network_mode: str = "none"
    container_max_running_per_key: int = 5
    container_host_cpu_reserve_cores: float = 2.0
    container_host_memory_reserve_mib: int = 4096
    container_default_max_runtime_seconds: int = 3600
    container_max_runtime_seconds: int = 86400
    container_reconcile_interval_seconds: float = 15.0
    container_run_user: str = ""
    container_docker_bin: str = "docker"
    container_idempotency_ttl_seconds: int = 86400
    container_volume_quota_mib: int = 10240
    container_volume_retention_days: int = 7
    container_ports_enabled: bool = False
    container_port_network: str = "gpugw-ports"
    container_image_pull_enabled: bool = False
    container_shared_gpu_enabled: bool = False
    container_shared_vram_budget_mib: int = 8192
    transfer_archive_enabled: bool = True
    transfer_compress_level: int = 1
    transfer_compress_max_concurrency: int = 1
    transfer_archive_max_files: int = 1000
    artifact_retention_hours: int = 24
    artifact_cleanup_interval_seconds: int = 300
    container_default_max_total_per_key: int = 20
    container_default_cpu_cores_per_key: float = 8.0
    container_default_memory_mib_per_key: int = 8192
    container_test_idle_sleep_seconds: int = 600
    container_test_destroy_after_seconds: int = 3600
    container_production_idle_sleep_seconds: int = 0
    container_production_destroy_after_seconds: int = 0
    ollama_service_name: str = "ollama.service"
    ollama_extra_readonly_paths: tuple[str, ...] = ()
    ollama_param_injection_enabled: bool = True
    ollama_max_inference_params: int = 64
    ollama_default_options: dict[str, object] = field(default_factory=dict)
    llama_assoc_enabled: bool = False
    llama_assoc_binary: Path = Path("/usr/local/bin/llama-assoc")
    llama_assoc_backbone: Path | None = None
    llama_assoc_sidecar: str = "-"
    llama_assoc_threads: int = 0
    llama_assoc_max_resident_models: int = 2
    llama_assoc_max_body_bytes: int = 1048576
    llama_assoc_max_prompt_tokens: int = 8192
    llama_assoc_max_generate_tokens: int = 4096
    llama_assoc_max_total_tokens: int = 40960
    llama_assoc_max_response_bytes: int = 4194304
    llama_assoc_tokenizer: Path | None = None
    llama_assoc_models: dict[str, LlamaAssocModel] = field(default_factory=dict)
    training_enabled: bool = False
    training_dir: Path | None = None
    training_project_dir: Path | None = None
    training_models_dir: Path | None = None
    training_datasets_dir: Path | None = None
    training_runtime_profile: str = "cuda-assoc-v1"
    training_image: str = ""
    training_docker_bin: str = "docker"
    training_gpus: str = "all"
    training_device: str = "cuda"
    training_run_user: str = ""
    training_cpu_cores: float = 8.0
    training_memory_mib: int = 32768
    training_pids_limit: int = 256
    training_shm_size_mib: int = 8192
    training_max_runtime_seconds: int = 3600
    training_max_checkpoint_bytes: int = 4 * 1024 * 1024 * 1024
    training_max_output_bytes: int = 16 * 1024 * 1024 * 1024
    agy_mcp_url: str = "http://127.0.0.1:8765/mcp"
    agy_mcp_token: str = ""
    memory_mcp_url: str = "http://127.0.0.1:4748/mcp"
    memory_mcp_token: str = ""
    agy_workspace_root: Path | None = None
    memory_relay_tag: str = ""
    agy_dispatch_paused: bool = False

    @property
    def db_path(self) -> Path:
        return self.data_dir / "gateway.db"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def containers_dir(self) -> Path:
        return self.data_dir / "containers"

    @property
    def container_volumes_dir(self) -> Path:
        return self.containers_dir / "volumes"

    @property
    def container_runtime_dir(self) -> Path:
        return self.containers_dir / "runtime"

    @property
    def effective_blender_user(self) -> str:
        if self.blender_container_user:
            return self.blender_container_user
        return f"{os.getuid()}:{os.getgid()}"

    @property
    def resolved_training_dir(self) -> Path:
        return self.training_dir or (self.data_dir / "training")

    @property
    def resolved_training_project_dir(self) -> Path:
        return self.training_project_dir or (self.resolved_training_dir / "project")

    @property
    def resolved_training_models_dir(self) -> Path:
        return self.training_models_dir or (self.resolved_training_dir / "models")

    @property
    def resolved_training_datasets_dir(self) -> Path:
        return self.training_datasets_dir or (self.resolved_training_dir / "datasets")

    @property
    def resolved_training_scripts_dir(self) -> Path:
        return self.resolved_training_dir / "scripts"

    @property
    def effective_training_user(self) -> str:
        if self.training_run_user:
            return self.training_run_user
        return f"{os.getuid()}:{os.getgid()}"


def load_settings(env_file: Path | None = None) -> Settings:
    resolved_env_file = env_file
    if resolved_env_file is None:
        env_override = os.environ.get("GPU_GATEWAY_ENV_FILE", "").strip()
        resolved_env_file = Path(env_override) if env_override else (PROJECT_ROOT / ".env")
    env_map = _parse_env_file(resolved_env_file)

    data_dir = Path(_env_get(env_map, "GPU_GATEWAY_DATA_DIR", str(PROJECT_ROOT / "data"))).expanduser()
    workspace = _parse_optional_abs_path(_env_get(env_map, "AGY_WORKSPACE_ROOT", ""), "AGY_WORKSPACE_ROOT")
    if workspace and (".." in workspace.parts or not workspace.name):
        raise ValueError("AGY_WORKSPACE_ROOT 必须是独立目录的绝对路径")
    training_dir = Path(_env_get(env_map, "TRAINING_DIR", str(data_dir / "training"))).expanduser()
    training_project_dir = Path(_env_get(env_map, "TRAINING_PROJECT_DIR", str(training_dir / "project"))).expanduser()
    training_models_dir = Path(_env_get(env_map, "TRAINING_MODELS_DIR", str(training_dir / "models"))).expanduser()
    training_datasets_dir = Path(
        _env_get(env_map, "TRAINING_DATASETS_DIR", str(training_dir / "datasets"))
    ).expanduser()
    training_device = _env_get(env_map, "TRAINING_DEVICE", "cuda").strip().lower() or "cuda"
    if training_device not in ("cuda", "cpu"):
        raise ValueError(f"不支持的 TRAINING_DEVICE: {training_device}")
    training_image = _env_get(env_map, "TRAINING_IMAGE", "").strip()
    if training_image and (training_image.startswith("-") or any(ch.isspace() for ch in training_image)):
        raise ValueError("非法的 TRAINING_IMAGE")
    render_setup_raw = _env_get(env_map, "BLENDER_RENDER_SETUP", "").strip()
    render_setup = Path(render_setup_raw) if render_setup_raw else (PROJECT_ROOT / "scripts" / "render_setup.py")
    llama_assoc = _load_llama_assoc_settings(env_map)

    return Settings(
        project_root=PROJECT_ROOT,
        data_dir=data_dir,
        bind_host=_env_get(env_map, "GPU_GATEWAY_BIND", "127.0.0.1").strip(),
        port=_env_int(env_map, "GPU_GATEWAY_PORT", 8787),
        public_base_url=_env_get(env_map, "GPU_GATEWAY_PUBLIC_BASE_URL", "http://127.0.0.1:8787").rstrip("/"),
        comfyui_url=_env_get(env_map, "COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/"),
        ollama_url=_env_get(env_map, "OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
        comfyui_auto_start=_env_bool(env_map, "COMFYUI_AUTO_START", True),
        comfyui_stop_after_job=_env_bool(env_map, "COMFYUI_STOP_AFTER_JOB", True),
        ollama_auto_start=_env_bool(env_map, "OLLAMA_AUTO_START", True),
        ollama_unload_after_request=_env_bool(env_map, "OLLAMA_UNLOAD_AFTER_REQUEST", True),
        blender_container_image=_env_get(env_map, "BLENDER_CONTAINER_IMAGE", "ghcr.io/linuxserver/blender:latest").strip(),
        blender_container_user=_env_get(env_map, "BLENDER_CONTAINER_USER", "").strip(),
        blender_render_setup=render_setup,
        job_retention_days=_env_int(env_map, "JOB_RETENTION_DAYS", 7),
        retention_cleanup_interval_seconds=_env_int(env_map, "RETENTION_CLEANUP_INTERVAL_SECONDS", 3600),
        artifact_retention_hours=_env_int(env_map, "ARTIFACT_RETENTION_HOURS", 24),
        artifact_cleanup_interval_seconds=max(
            30, _env_int(env_map, "ARTIFACT_CLEANUP_INTERVAL_SECONDS", 300)
        ),
        default_max_upload_bytes=_env_int(env_map, "DEFAULT_MAX_UPLOAD_BYTES", 536870912),
        max_output_bytes=max(1024 * 1024, _env_int(env_map, "MAX_OUTPUT_BYTES", 16 * 1024 * 1024 * 1024)),
        default_max_queue_wait_seconds=_env_int(env_map, "DEFAULT_MAX_QUEUE_WAIT_SECONDS", 300),
        default_max_call_seconds=_env_int(env_map, "DEFAULT_MAX_CALL_SECONDS", 1800),
        default_job_timeout_seconds=_env_int(env_map, "DEFAULT_JOB_TIMEOUT_SECONDS", 1800),
        service_start_timeout_seconds=_env_int(env_map, "SERVICE_START_TIMEOUT_SECONDS", 120),
        ollama_max_body_bytes=_env_int(env_map, "OLLAMA_MAX_BODY_BYTES", 10485760),
        comfyui_poll_interval_seconds=_env_float(env_map, "COMFYUI_POLL_INTERVAL_SECONDS", 0.5),
        use_sudo_systemctl=_env_bool(env_map, "USE_SUDO_SYSTEMCTL", True),
        quota_reset_interval_days=_env_int(env_map, "QUOTA_RESET_INTERVAL_DAYS", 7),
        quota_reset_check_interval_seconds=_env_positive_float(
            env_map, "QUOTA_RESET_CHECK_INTERVAL_SECONDS", 60.0
        ),
        sso_enabled=_env_bool(env_map, "SSO_ENABLED", True),
        sso_proxy_secret=_env_get(env_map, "SSO_PROXY_SECRET", "").strip(),
        sso_proxy_secret_header=_env_get(env_map, "SSO_PROXY_SECRET_HEADER", "X-Gateway-SSO-Secret").strip()
        or "X-Gateway-SSO-Secret",
        sso_allow_unverified_headers=_env_bool(env_map, "SSO_ALLOW_UNVERIFIED_HEADERS", False),
        sso_admin_groups=_parse_csv_tuple(_env_get(env_map, "SSO_ADMIN_GROUPS", "admins")),
        sso_self_service_default_gpu_seconds=max(
            0, _env_int(env_map, "SSO_SELF_SERVICE_DEFAULT_GPU_SECONDS", 3600)
        ),
        sso_self_service_default_max_call_seconds=max(
            1, _env_int(env_map, "SSO_SELF_SERVICE_DEFAULT_MAX_CALL_SECONDS", 1800)
        ),
        container_enabled=_env_bool(env_map, "CONTAINER_ENABLED", False),
        container_image_allowlist=_parse_csv_tuple(_env_get(env_map, "CONTAINER_IMAGE_ALLOWLIST", "")),
        container_pull_policy=_parse_container_pull_policy(
            _env_get(env_map, "CONTAINER_PULL_POLICY", "never")
        ),
        container_network_mode=_parse_container_network_mode(
            _env_get(env_map, "CONTAINER_NETWORK_MODE", "none")
        ),
        container_max_running_per_key=max(1, _env_int(env_map, "CONTAINER_MAX_RUNNING_PER_KEY", 5)),
        container_host_cpu_reserve_cores=max(
            0.0, _env_float(env_map, "CONTAINER_HOST_CPU_RESERVE_CORES", 2.0)
        ),
        container_host_memory_reserve_mib=max(
            0, _env_int(env_map, "CONTAINER_HOST_MEMORY_RESERVE_MIB", 4096)
        ),
        container_default_max_runtime_seconds=max(
            1, _env_int(env_map, "CONTAINER_DEFAULT_MAX_RUNTIME_SECONDS", 3600)
        ),
        container_max_runtime_seconds=max(
            1, _env_int(env_map, "CONTAINER_MAX_RUNTIME_SECONDS", 86400)
        ),
        container_reconcile_interval_seconds=_env_positive_float(
            env_map, "CONTAINER_RECONCILE_INTERVAL_SECONDS", 15.0
        ),
        container_run_user=_parse_container_run_user(_env_get(env_map, "CONTAINER_RUN_USER", "")),
        container_docker_bin=_env_get(env_map, "CONTAINER_DOCKER_BIN", "docker").strip() or "docker",
        container_idempotency_ttl_seconds=_env_int(env_map, "CONTAINER_IDEMPOTENCY_TTL_SECONDS", 86400),
        container_volume_quota_mib=_env_int(env_map, "CONTAINER_VOLUME_QUOTA_MIB", 10240),
        container_volume_retention_days=_env_int(env_map, "CONTAINER_VOLUME_RETENTION_DAYS", 7),
        container_ports_enabled=_env_bool(env_map, "CONTAINER_PORTS_ENABLED", False),
        container_port_network=_parse_container_port_network(
            _env_get(env_map, "CONTAINER_PORT_NETWORK", "gpugw-ports")
        ),
        container_image_pull_enabled=_env_bool(env_map, "CONTAINER_IMAGE_PULL_ENABLED", False),
        container_shared_gpu_enabled=_env_bool(env_map, "CONTAINER_SHARED_GPU_ENABLED", False),
        container_shared_vram_budget_mib=max(
            0, _env_int(env_map, "CONTAINER_SHARED_VRAM_BUDGET_MIB", 8192)
        ),
        transfer_archive_enabled=_env_bool(env_map, "TRANSFER_ARCHIVE_ENABLED", True),
        transfer_compress_level=min(9, max(1, _env_int(env_map, "TRANSFER_COMPRESS_LEVEL", 1))),
        transfer_compress_max_concurrency=min(
            8, max(1, _env_int(env_map, "TRANSFER_COMPRESS_MAX_CONCURRENCY", 1))
        ),
        transfer_archive_max_files=max(1, _env_int(env_map, "TRANSFER_ARCHIVE_MAX_FILES", 1000)),
        container_default_max_total_per_key=max(
            1, _env_int(env_map, "CONTAINER_DEFAULT_MAX_TOTAL_PER_KEY", 20)
        ),
        container_default_cpu_cores_per_key=max(
            0.1, _env_float(env_map, "CONTAINER_DEFAULT_CPU_CORES_PER_KEY", 8.0)
        ),
        container_default_memory_mib_per_key=max(
            32, _env_int(env_map, "CONTAINER_DEFAULT_MEMORY_MIB_PER_KEY", 8192)
        ),
        container_test_idle_sleep_seconds=max(
            0, _env_int(env_map, "CONTAINER_TEST_IDLE_SLEEP_SECONDS", 600)
        ),
        container_test_destroy_after_seconds=max(
            0, _env_int(env_map, "CONTAINER_TEST_DESTROY_AFTER_SECONDS", 3600)
        ),
        container_production_idle_sleep_seconds=max(
            0, _env_int(env_map, "CONTAINER_PRODUCTION_IDLE_SLEEP_SECONDS", 0)
        ),
        container_production_destroy_after_seconds=max(
            0, _env_int(env_map, "CONTAINER_PRODUCTION_DESTROY_AFTER_SECONDS", 0)
        ),
        ollama_service_name=_env_get(env_map, "OLLAMA_SERVICE_NAME", "ollama.service").strip()
        or "ollama.service",
        ollama_extra_readonly_paths=_parse_readonly_paths(
            _env_get(env_map, "OLLAMA_EXTRA_READONLY_PATHS", "")
        ),
        ollama_param_injection_enabled=_env_bool(env_map, "OLLAMA_PARAM_INJECTION_ENABLED", True),
        ollama_max_inference_params=max(
            1, min(256, _env_int(env_map, "OLLAMA_MAX_INFERENCE_PARAMS", 64))
        ),
        ollama_default_options=_env_json_object(env_map, "OLLAMA_DEFAULT_OPTIONS"),
        llama_assoc_enabled=llama_assoc["enabled"],
        llama_assoc_binary=llama_assoc["binary"],
        llama_assoc_backbone=llama_assoc["backbone"],
        llama_assoc_sidecar=llama_assoc["sidecar"],
        llama_assoc_threads=llama_assoc["threads"],
        llama_assoc_max_resident_models=llama_assoc["max_resident_models"],
        llama_assoc_max_body_bytes=llama_assoc["max_body_bytes"],
        llama_assoc_max_prompt_tokens=llama_assoc["max_prompt_tokens"],
        llama_assoc_max_generate_tokens=llama_assoc["max_generate_tokens"],
        llama_assoc_max_total_tokens=llama_assoc["max_total_tokens"],
        llama_assoc_max_response_bytes=llama_assoc["max_response_bytes"],
        llama_assoc_tokenizer=llama_assoc["tokenizer"],
        llama_assoc_models=llama_assoc["models"],
        training_enabled=_env_bool(env_map, "TRAINING_ENABLED", False),
        training_dir=training_dir,
        training_project_dir=training_project_dir,
        training_models_dir=training_models_dir,
        training_datasets_dir=training_datasets_dir,
        training_runtime_profile=_env_get(env_map, "TRAINING_RUNTIME_PROFILE", "cuda-assoc-v1").strip()
        or "cuda-assoc-v1",
        training_image=training_image,
        training_docker_bin=_env_get(env_map, "TRAINING_DOCKER_BIN", "docker").strip() or "docker",
        training_gpus=_env_get(env_map, "TRAINING_GPUS", "all").strip() or "all",
        training_device=training_device,
        training_run_user=_parse_container_run_user(_env_get(env_map, "TRAINING_RUN_USER", "")),
        training_cpu_cores=max(0.1, _env_float(env_map, "TRAINING_CPU_CORES", 8.0)),
        training_memory_mib=max(512, _env_int(env_map, "TRAINING_MEMORY_MIB", 32768)),
        training_pids_limit=max(16, _env_int(env_map, "TRAINING_PIDS_LIMIT", 256)),
        training_shm_size_mib=max(16, _env_int(env_map, "TRAINING_SHM_SIZE_MIB", 8192)),
        training_max_runtime_seconds=max(1, _env_int(env_map, "TRAINING_MAX_RUNTIME_SECONDS", 3600)),
        training_max_checkpoint_bytes=max(
            1024 * 1024, _env_int(env_map, "TRAINING_MAX_CHECKPOINT_BYTES", 4 * 1024 * 1024 * 1024)
        ),
        training_max_output_bytes=max(
            1024 * 1024, _env_int(env_map, "TRAINING_MAX_OUTPUT_BYTES", 16 * 1024 * 1024 * 1024)
        ),
        agy_mcp_url=_env_get(env_map, "AGY_MCP_URL", "http://127.0.0.1:8765/mcp").strip()
        or "http://127.0.0.1:8765/mcp",
        agy_mcp_token=_env_secret(env_map, "AGY_MCP_HTTP_TOKEN", "AGY_MCP_HTTP_TOKEN_FILE"),
        agy_dispatch_paused=_env_bool(env_map, "AGY_DISPATCH_PAUSED", False),
        memory_mcp_url=_env_get(env_map, "MEMORY_MCP_URL", "http://127.0.0.1:4748/mcp").strip()
        or "http://127.0.0.1:4748/mcp",
        memory_mcp_token=_env_secret(env_map, "MEMORY_MCP_TOKEN", "MEMORY_MCP_TOKEN_FILE"),
        agy_workspace_root=workspace,
        memory_relay_tag=_env_get(env_map, "MEMORY_RELAY_TAG", "").strip(),
    )


def _parse_container_pull_policy(raw: str) -> str:
    val = raw.strip().lower() or "never"
    if val not in ("never", "if-not-present", "always"):
        raise ValueError(f"不支持的 CONTAINER_PULL_POLICY: {raw}")
    return val


def _parse_container_network_mode(raw: str) -> str:
    val = raw.strip().lower() or "none"
    if val not in ("none", "bridge"):
        raise ValueError(f"不支持的 CONTAINER_NETWORK_MODE: {raw}")
    return val


def _parse_container_run_user(raw: str) -> str:
    val = raw.strip()
    if not val:
        return ""
    if not _RUN_USER_RE.match(val):
        raise ValueError(f"非法的 CONTAINER_RUN_USER: {raw}")
    return val


def _parse_container_port_network(raw: str) -> str:
    val = raw.strip() or "gpugw-ports"
    if not _DOCKER_NET_RE.match(val):
        raise ValueError(f"非法的 CONTAINER_PORT_NETWORK: {raw}")
    return val


def _env_json_object(env_file_map: dict[str, str], name: str) -> dict[str, object]:
    raw = _env_get(env_file_map, name, "").strip()
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} 必须是合法 JSON 对象") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{name} 必须是 JSON 对象")
    return value


def _load_llama_assoc_settings(env_map: dict[str, str]) -> dict[str, object]:
    enabled = _env_bool(env_map, "LLAMA_ASSOC_ENABLED", False)

    def parse_path(default_value, parser, raw, *, strict: bool):
        try:
            return parser(raw)
        except ValueError:
            if strict:
                raise
            return default_value

    default_binary = Path("/usr/local/bin/llama-assoc")
    binary = parse_path(
        default_binary,
        lambda raw: _parse_required_abs_path(raw, "LLAMA_ASSOC_BINARY"),
        _env_get(env_map, "LLAMA_ASSOC_BINARY", "/usr/local/bin/llama-assoc"),
        strict=enabled,
    )
    backbone = parse_path(
        None,
        lambda raw: _parse_optional_abs_path(raw, "LLAMA_ASSOC_BACKBONE"),
        _env_get(env_map, "LLAMA_ASSOC_BACKBONE", ""),
        strict=enabled,
    )
    sidecar = parse_path(
        "-",
        _parse_sidecar,
        _env_get(env_map, "LLAMA_ASSOC_SIDECAR", "-"),
        strict=enabled,
    )

    def parse_int(name: str, default: int, *, low: int, high: int | None = None) -> int:
        try:
            value = _env_int(env_map, name, default)
        except ValueError:
            if enabled:
                raise
            value = default
        value = max(low, value)
        if high is not None:
            value = min(high, value)
        return value

    tokenizer = parse_path(
        None,
        lambda raw: _parse_optional_abs_path(raw, "LLAMA_ASSOC_TOKENIZER"),
        _env_get(env_map, "LLAMA_ASSOC_TOKENIZER", ""),
        strict=enabled,
    )
    models: dict[str, LlamaAssocModel] = {}
    raw_models = _env_get(env_map, "LLAMA_ASSOC_MODELS", "").strip()
    if raw_models:
        try:
            models = _parse_llama_assoc_models(raw_models)
        except ValueError:
            if enabled:
                raise
            models = {}

    return {
        "enabled": enabled,
        "binary": binary,
        "backbone": backbone,
        "sidecar": sidecar,
        "threads": parse_int("LLAMA_ASSOC_THREADS", 0, low=0, high=1024),
        "max_resident_models": parse_int("LLAMA_ASSOC_MAX_RESIDENT_MODELS", 2, low=1, high=16),
        "max_body_bytes": parse_int("LLAMA_ASSOC_MAX_BODY_BYTES", 1048576, low=256),
        "max_prompt_tokens": parse_int("LLAMA_ASSOC_MAX_PROMPT_TOKENS", 8192, low=1, high=40960),
        "max_generate_tokens": parse_int("LLAMA_ASSOC_MAX_GENERATE_TOKENS", 4096, low=1, high=4096),
        "max_total_tokens": parse_int("LLAMA_ASSOC_MAX_TOTAL_TOKENS", 40960, low=2, high=40960),
        "max_response_bytes": parse_int("LLAMA_ASSOC_MAX_RESPONSE_BYTES", 4194304, low=1024),
        "tokenizer": tokenizer,
        "models": models,
    }


def _parse_required_abs_path(raw: str, name: str) -> Path:
    value = raw.strip()
    if not value:
        raise ValueError(f"{name} 不能为空")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{name} 必须是绝对路径")
    return path


def _parse_optional_abs_path(raw: str, name: str) -> Path | None:
    value = raw.strip()
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{name} 必须是绝对路径")
    return path


def _parse_sidecar(raw: str) -> str:
    value = raw.strip() or "-"
    if value == "-":
        return "-"
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("LLAMA_ASSOC_SIDECAR 必须是绝对路径或 -")
    return str(path)


_LLAMA_ASSOC_MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_LLAMA_ASSOC_MODEL_KEYS = {"backbone", "sidecar", "title", "subtitle"}


def _parse_llama_assoc_models(raw: str) -> dict[str, LlamaAssocModel]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("LLAMA_ASSOC_MODELS 必须是合法 JSON 对象") from exc
    if not isinstance(data, dict):
        raise ValueError("LLAMA_ASSOC_MODELS 必须是 JSON 对象")
    models: dict[str, LlamaAssocModel] = {}
    for model_id, spec in data.items():
        if not isinstance(model_id, str) or not _LLAMA_ASSOC_MODEL_ID_RE.match(model_id):
            raise ValueError(f"非法的模型 ID: {model_id!r}")
        if not isinstance(spec, dict):
            raise ValueError(f"LLAMA_ASSOC_MODELS.{model_id} 必须是 JSON 对象")
        unknown = sorted(set(spec) - _LLAMA_ASSOC_MODEL_KEYS)
        if unknown:
            raise ValueError(f"LLAMA_ASSOC_MODELS.{model_id} 含未知字段: {', '.join(unknown)}")
        backbone_raw = spec.get("backbone")
        if not isinstance(backbone_raw, str):
            raise ValueError(f"LLAMA_ASSOC_MODELS.{model_id}.backbone 必须是非空绝对路径")
        backbone = _parse_required_abs_path(backbone_raw, f"LLAMA_ASSOC_MODELS.{model_id}.backbone")
        sidecar_raw = spec.get("sidecar", "-")
        if not isinstance(sidecar_raw, str):
            raise ValueError(f"LLAMA_ASSOC_MODELS.{model_id}.sidecar 必须是绝对路径或 -")
        try:
            sidecar = _parse_sidecar(sidecar_raw)
        except ValueError as exc:
            raise ValueError(f"LLAMA_ASSOC_MODELS.{model_id}.sidecar 必须是绝对路径或 -") from exc
        title = spec.get("title", "")
        subtitle = spec.get("subtitle", "")
        if not isinstance(title, str) or not isinstance(subtitle, str):
            raise ValueError(f"LLAMA_ASSOC_MODELS.{model_id} 的 title/subtitle 必须是字符串")
        models[model_id] = LlamaAssocModel(
            id=model_id,
            backbone=backbone,
            sidecar=sidecar,
            title=title,
            subtitle=subtitle,
        )
    return models


def _parse_readonly_paths(raw: str) -> tuple[str, ...]:
    paths: list[str] = []
    for part in raw.split(","):
        path = part.strip()
        if not path:
            continue
        if not path.startswith("/") or any(ch.isspace() for ch in path) or ".." in path:
            raise ValueError(f"非法的 OLLAMA_EXTRA_READONLY_PATHS 路径: {raw}")
        if path not in paths:
            paths.append(path)
    return tuple(paths)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
