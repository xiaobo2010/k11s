from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterator

from pydantic import ValidationError

from app.config import Settings
from app.db import ApiKeyRecord, Database, JobRecord, TrainingAssetRecord, TrainingCheckpointRecord, TrainingScriptRecord
from app.errors import GatewayError
from app.models import (
    TRAINING_JOB_KINDS,
    TrainingAssetRegisterRequest,
    TrainingJobCreateRequest,
    TrainingProbeRecipe,
    TrainingRetrieverRecipe,
    TrainingTrainRecipe,
)
from app.security import safe_resolve_under

REQUIRED_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)
PROBE_REQUIRED_FILES = ("manifest.json", "features.pt", "oracle-targets.jsonl", "summary.json")
PROBE_HASH_FILES = ("manifest.json", "features.pt", "oracle-targets.jsonl")

_ASSET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SPLIT_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HASH_CHUNK_BYTES = 1024 * 1024
_METRICS_MAX_SCAN_BYTES = 64 * 1024 * 1024
_VERIFIED_ASSET_HASHES: dict[str, tuple[int, int, str]] = {}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _require_regular_file(path: Path, description: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise GatewayError(400, "invalid_asset", f"{description} 不存在或不是普通文件")


def _require_asset_dir(root: Path, name: str, kind: str) -> Path:
    root_resolved = root.resolve()
    if not root_resolved.is_dir():
        raise GatewayError(404, "asset_not_found", f"训练资源根目录不存在: {kind}")
    candidate = root / name
    if candidate.is_symlink() or not candidate.is_dir():
        raise GatewayError(404, "asset_not_found", f"训练资源不存在: {name}")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_resolved) or resolved == root_resolved:
        raise GatewayError(403, "forbidden", "训练资源路径越界")
    return resolved


def register_training_asset(
    settings: Settings,
    db: Database,
    body: TrainingAssetRegisterRequest,
) -> TrainingAssetRecord:
    if not _ASSET_NAME_RE.match(body.name):
        raise GatewayError(400, "invalid_request", "资源名称格式无效")
    if body.kind == "model":
        return _register_model_asset(settings, db, body.name)
    return _register_dataset_asset(settings, db, body.name)


def _register_model_asset(settings: Settings, db: Database, name: str) -> TrainingAssetRecord:
    model_dir = _require_asset_dir(settings.resolved_training_models_dir, name, "model")
    files_meta: dict[str, dict[str, Any]] = {}
    total_size = 0
    for filename in REQUIRED_MODEL_FILES:
        path = model_dir / filename
        _require_regular_file(path, f"模型文件 {filename}")
        resolved = path.resolve()
        if not resolved.is_relative_to(model_dir):
            raise GatewayError(403, "forbidden", "模型文件路径越界")
        size = path.stat().st_size
        digest = sha256_file(path)
        files_meta[filename] = {"size": size, "sha256": digest}
        total_size += size
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except Exception:
        raise GatewayError(400, "invalid_asset", "模型 config.json 不是合法 JSON") from None
    if not isinstance(config, dict):
        raise GatewayError(400, "invalid_asset", "模型 config.json 必须是 JSON 对象")
    model_type = config.get("model_type")
    if model_type != "qwen3":
        raise GatewayError(400, "invalid_asset", f"仅支持 qwen3 基模，当前 model_type={model_type!r}")
    depth = config.get("num_hidden_layers")
    hidden_size = config.get("hidden_size")
    if not isinstance(depth, int) or isinstance(depth, bool) or not (1 <= depth <= 256):
        raise GatewayError(400, "invalid_asset", "模型 config.json 缺少合法 num_hidden_layers")
    if not isinstance(hidden_size, int) or isinstance(hidden_size, bool) or not (1 <= hidden_size <= 16384):
        raise GatewayError(400, "invalid_asset", "模型 config.json 缺少合法 hidden_size")
    metadata = {
        "base_hash": files_meta["model.safetensors"]["sha256"],
        "tokenizer_hash": files_meta["tokenizer.json"]["sha256"],
        "depth": depth,
        "hidden_size": hidden_size,
        "files": files_meta,
    }
    return db.register_training_asset(
        kind="model",
        name=name,
        path=f"models/{name}",
        size_bytes=total_size,
        sha256=metadata["base_hash"],
        metadata=metadata,
    )


def _register_dataset_asset(settings: Settings, db: Database, name: str) -> TrainingAssetRecord:
    dataset_dir = _require_asset_dir(settings.resolved_training_datasets_dir, name, "dataset")
    manifest_path = dataset_dir / "manifest.json"
    _require_regular_file(manifest_path, "数据集 manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        raise GatewayError(400, "invalid_asset", "数据集 manifest.json 不是合法 JSON") from None
    if not isinstance(manifest, dict):
        raise GatewayError(400, "invalid_asset", "数据集 manifest.json 必须是 JSON 对象")
    splits = manifest.get("splits")
    if not isinstance(splits, dict) or not {"train", "validation"}.issubset(splits.keys()):
        raise GatewayError(400, "invalid_asset", "数据集 manifest.json 必须包含 train 和 validation 划分")
    split_meta: dict[str, dict[str, Any]] = {}
    files_meta: dict[str, dict[str, Any]] = {}
    total_size = 0
    for split_name in sorted(splits.keys()):
        if not isinstance(split_name, str) or not _SPLIT_NAME_RE.match(split_name):
            raise GatewayError(400, "invalid_asset", "数据集划分名称包含非法字符")
        info = splits[split_name]
        if not isinstance(info, dict):
            raise GatewayError(400, "invalid_asset", f"数据集划分 {split_name} 元数据无效")
        rows = info.get("rows")
        expected = info.get("sha256")
        if not isinstance(rows, int) or isinstance(rows, bool) or not (1 <= rows <= 10_000_000):
            raise GatewayError(400, "invalid_asset", f"数据集划分 {split_name} rows 无效")
        if not isinstance(expected, str) or not _SHA256_RE.match(expected.lower()):
            raise GatewayError(400, "invalid_asset", f"数据集划分 {split_name} sha256 无效")
        data_path = dataset_dir / f"{split_name}.jsonl"
        _require_regular_file(data_path, f"数据集文件 {split_name}.jsonl")
        resolved = data_path.resolve()
        if not resolved.is_relative_to(dataset_dir):
            raise GatewayError(403, "forbidden", "数据集文件路径越界")
        actual = sha256_file(data_path)
        if actual != expected.lower():
            raise GatewayError(400, "invalid_asset", f"数据集划分 {split_name} 哈希与 manifest 不一致")
        try:
            raw_lines = data_path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            raise GatewayError(400, "invalid_asset", f"数据集划分 {split_name} 不是 UTF-8 文本") from None
        if len(raw_lines) != rows:
            raise GatewayError(
                400,
                "invalid_asset",
                f"数据集划分 {split_name} 行数 ({len(raw_lines)}) 与 manifest ({rows}) 不一致",
            )
        for line_no, raw_line in enumerate(raw_lines, start=1):
            if not raw_line.strip():
                raise GatewayError(
                    400, "invalid_asset", f"数据集划分 {split_name} 第 {line_no} 行为空"
                )
            try:
                row_obj = json.loads(raw_line)
            except Exception:
                raise GatewayError(
                    400, "invalid_asset", f"数据集划分 {split_name} 第 {line_no} 行不是合法 JSON"
                ) from None
            if not isinstance(row_obj, dict):
                raise GatewayError(
                    400, "invalid_asset", f"数据集划分 {split_name} 第 {line_no} 行必须是 JSON 对象"
                )
            if not isinstance(row_obj.get("prompt"), str) or not isinstance(row_obj.get("answer"), str):
                raise GatewayError(
                    400,
                    "invalid_asset",
                    f"数据集划分 {split_name} 第 {line_no} 行缺少字符串 prompt/answer",
                )
            if not isinstance(row_obj.get("task"), str):
                raise GatewayError(
                    400,
                    "invalid_asset",
                    f"数据集划分 {split_name} 第 {line_no} 行缺少字符串 task",
                )
            hint = row_obj.get("route_hint")
            if not isinstance(hint, int) or isinstance(hint, bool) or hint < 0:
                raise GatewayError(
                    400,
                    "invalid_asset",
                    f"数据集划分 {split_name} 第 {line_no} 行 route_hint 必须是非负整数",
                )
        size = data_path.stat().st_size
        split_meta[split_name] = {"rows": rows, "sha256": actual, "size": size}
        files_meta[f"{split_name}.jsonl"] = {"size": size, "sha256": actual}
        total_size += size
    manifest_digest = sha256_file(manifest_path)
    manifest_size = manifest_path.stat().st_size
    total_size += manifest_size
    files_meta["manifest.json"] = {"size": manifest_size, "sha256": manifest_digest}
    metadata = {"manifest_sha256": manifest_digest, "splits": split_meta, "files": files_meta}
    return db.register_training_asset(
        kind="dataset",
        name=name,
        path=f"datasets/{name}",
        size_bytes=total_size,
        sha256=manifest_digest,
        metadata=metadata,
    )


def resolve_training_asset_path(
    settings: Settings,
    db: Database,
    kind: str,
    name: str | None,
    *,
    missing_code: str,
    field_name: str,
) -> tuple[TrainingAssetRecord, Path]:
    if not name:
        raise GatewayError(400, "invalid_request", f"缺少 {field_name}")
    asset = db.get_training_asset(kind, name)
    if asset is None:
        raise GatewayError(404, missing_code, f"训练{field_name}不存在: {name}")
    if kind == "model":
        root = settings.resolved_training_models_dir
    else:
        root = settings.resolved_training_datasets_dir
    path = _require_asset_dir(root, name, kind)
    if not path.is_relative_to(root.resolve()):
        raise GatewayError(403, "forbidden", "训练资源路径越界")
    files_meta = asset.metadata.get("files")
    if not isinstance(files_meta, dict):
        raise GatewayError(409, "asset_integrity_error", "训练资源元数据损坏，请管理员重新登记")
    for filename, info in files_meta.items():
        if not isinstance(filename, str) or "/" in filename or "\\" in filename or ".." in filename:
            raise GatewayError(409, "asset_integrity_error", "训练资源元数据包含非法文件名")
        file_path = path / filename
        if file_path.is_symlink() or not file_path.is_file():
            raise GatewayError(409, "asset_integrity_error", f"训练资源文件缺失: {filename}")
        if not isinstance(info, dict) or file_path.stat().st_size != info.get("size"):
            raise GatewayError(409, "asset_integrity_error", f"训练资源文件大小不一致: {filename}")
        expected_digest = info.get("sha256")
        if not isinstance(expected_digest, str) or not _SHA256_RE.match(expected_digest.lower()):
            raise GatewayError(409, "asset_integrity_error", f"训练资源元数据缺少哈希: {filename}")
        expected_digest = expected_digest.lower()
        st = file_path.stat()
        cache_key = str(file_path)
        cached = _VERIFIED_ASSET_HASHES.get(cache_key)
        if not (cached and cached[0] == st.st_size and cached[1] == st.st_mtime_ns and cached[2] == expected_digest):
            actual_digest = sha256_file(file_path)
            if actual_digest != expected_digest:
                raise GatewayError(409, "asset_integrity_error", f"训练资源文件哈希不一致: {filename}")
            _VERIFIED_ASSET_HASHES[cache_key] = (st.st_size, st.st_mtime_ns, expected_digest)
    if kind == "dataset":
        manifest_digest = sha256_file(path / "manifest.json")
        if manifest_digest != asset.sha256:
            raise GatewayError(409, "asset_integrity_error", "数据集 manifest.json 哈希不一致")
    return asset, path


_RECIPE_CLASSES = {
    "assoc_train": TrainingTrainRecipe,
    "assoc_retriever": TrainingRetrieverRecipe,
    "assoc_probe": TrainingProbeRecipe,
}


def parse_recipe(kind: str, raw_recipe: dict[str, Any] | None) -> Any:
    cls = _RECIPE_CLASSES.get(kind)
    if cls is None:
        raise GatewayError(400, "invalid_request", f"不支持的训练任务类型: {kind}")
    if raw_recipe is None:
        raw_recipe = {}
    if not isinstance(raw_recipe, dict):
        raise GatewayError(400, "invalid_recipe", "recipe 必须是 JSON 对象")
    try:
        return cls.model_validate(raw_recipe)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", []))
        msg = first.get("msg", "参数校验失败")
        raise GatewayError(
            400,
            "invalid_recipe",
            f"recipe 参数错误 ({loc}): {msg}" if loc else f"recipe 参数错误: {msg}",
        ) from None


MAX_CUSTOM_RECIPE_BYTES = 16 * 1024


def _validate_custom_recipe(raw_recipe: dict[str, Any] | None) -> dict[str, Any]:
    if raw_recipe is None:
        return {}
    if not isinstance(raw_recipe, dict):
        raise GatewayError(400, "invalid_recipe", "recipe 必须是 JSON 对象")
    try:
        encoded = json.dumps(raw_recipe, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        raise GatewayError(400, "invalid_recipe", "recipe 必须是可序列化的有限 JSON 对象") from None
    if len(encoded.encode("utf-8")) > MAX_CUSTOM_RECIPE_BYTES:
        raise GatewayError(400, "invalid_recipe", f"自定义 recipe 序列化后不能超过 {MAX_CUSTOM_RECIPE_BYTES} 字节")
    return json.loads(encoded)


def resolve_training_script(
    settings: Settings,
    db: Database,
    key: ApiKeyRecord,
    script_id: str | None,
) -> tuple[TrainingScriptRecord, Path]:
    if not script_id:
        raise GatewayError(400, "invalid_request", "自定义训练任务缺少 script_id")
    script = db.get_training_script(script_id)
    if script is None or (not key.has_scope("admin") and script.key_id != key.id):
        raise GatewayError(404, "script_not_found", "训练脚本不存在或无权访问")
    scripts_root = settings.resolved_training_scripts_dir.resolve()
    script_root = scripts_root / script.id / "files"
    if script_root.is_symlink() or not script_root.is_dir() or not script_root.resolve().is_relative_to(scripts_root):
        raise GatewayError(409, "script_integrity_error", "训练脚本存储目录缺失或路径非法")
    files_meta = script.metadata.get("files")
    if not isinstance(files_meta, dict) or not files_meta:
        raise GatewayError(409, "script_integrity_error", "训练脚本元数据损坏")
    if script.entrypoint not in files_meta:
        raise GatewayError(409, "script_integrity_error", "训练脚本入口不在脚本文件清单中")
    if not script.entrypoint.lower().endswith(".py"):
        raise GatewayError(409, "script_integrity_error", "训练脚本入口必须是 .py 文件")
    for rel, info in files_meta.items():
        if not isinstance(rel, str) or not isinstance(info, dict):
            raise GatewayError(409, "script_integrity_error", "训练脚本元数据包含非法条目")
        try:
            file_path = safe_resolve_under(script_root, rel)
        except GatewayError:
            raise GatewayError(409, "script_integrity_error", f"训练脚本文件路径非法: {rel}") from None
        if file_path.is_symlink() or not file_path.is_file():
            raise GatewayError(409, "script_integrity_error", f"训练脚本文件缺失: {rel}")
        if file_path.stat().st_size != info.get("size"):
            raise GatewayError(409, "script_integrity_error", f"训练脚本文件大小不一致: {rel}")
        expected = info.get("sha256")
        if not isinstance(expected, str) or not _SHA256_RE.match(expected.lower()):
            raise GatewayError(409, "script_integrity_error", f"训练脚本文件缺少哈希: {rel}")
        if sha256_file(file_path) != expected.lower():
            raise GatewayError(409, "script_integrity_error", f"训练脚本文件哈希不一致: {rel}")
    return script, script_root


def stage_training_script(script_root: Path, script: TrainingScriptRecord, dest_dir: Path) -> None:
    """Copy verified script files from managed storage into a per-job snapshot directory."""
    files_meta = script.metadata.get("files")
    if not isinstance(files_meta, dict) or not files_meta:
        raise GatewayError(409, "script_integrity_error", "训练脚本元数据损坏")
    if dest_dir.is_symlink():
        raise GatewayError(403, "forbidden", "拒绝写入符号链接目录")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    for rel, info in files_meta.items():
        if not isinstance(rel, str) or not isinstance(info, dict):
            raise GatewayError(409, "script_integrity_error", "训练脚本元数据包含非法条目")
        src_path = safe_resolve_under(script_root, rel)
        if src_path.is_symlink() or not src_path.is_file():
            raise GatewayError(409, "script_integrity_error", f"训练脚本文件缺失: {rel}")
        expected = info.get("sha256")
        if not isinstance(expected, str) or sha256_file(src_path) != expected.lower():
            raise GatewayError(409, "script_integrity_error", f"训练脚本文件哈希不一致: {rel}")
        dest_path = safe_resolve_under(dest_root, rel)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with src_path.open("rb") as src_fh, dest_path.open("wb") as dst_fh:
            while True:
                chunk = src_fh.read(1024 * 1024)
                if not chunk:
                    break
                dst_fh.write(chunk)


def validate_probe_job_output(settings: Settings, job: JobRecord) -> dict[str, Any]:
    output_dir = Path(job.work_dir) / "output"
    if output_dir.is_symlink() or not output_dir.is_dir():
        raise GatewayError(409, "probe_not_ready", "探针任务没有可用输出目录")
    resolved_files: dict[str, Path] = {}
    for filename in PROBE_REQUIRED_FILES:
        try:
            target = safe_resolve_under(output_dir, filename)
        except GatewayError:
            raise GatewayError(409, "probe_integrity_error", f"探针产物缺失或路径非法: {filename}") from None
        if target.is_symlink() or not target.is_file():
            raise GatewayError(409, "probe_not_ready", f"探针产物缺失: {filename}")
        resolved_files[filename] = target
    try:
        summary = json.loads(resolved_files["summary.json"].read_text(encoding="utf-8"))
    except Exception:
        raise GatewayError(409, "probe_integrity_error", "探针 summary.json 无法解析") from None
    if not isinstance(summary, dict) or summary.get("status") != "ok":
        raise GatewayError(409, "probe_not_ready", "探针任务未成功完成")
    declared = summary.get("hashes")
    if not isinstance(declared, dict):
        raise GatewayError(409, "probe_integrity_error", "探针 summary.json 缺少 hashes")
    hashes: dict[str, str] = {}
    for filename in PROBE_HASH_FILES:
        actual = sha256_file(resolved_files[filename])
        expected = declared.get(filename)
        if not isinstance(expected, str) or expected.lower() != actual:
            raise GatewayError(409, "probe_integrity_error", f"探针产物哈希不一致: {filename}")
        hashes[filename] = actual
    try:
        manifest = json.loads(resolved_files["manifest.json"].read_text(encoding="utf-8"))
    except Exception:
        raise GatewayError(409, "probe_integrity_error", "探针 manifest.json 无法解析") from None
    if not isinstance(manifest, dict):
        raise GatewayError(409, "probe_integrity_error", "探针 manifest.json 必须是 JSON 对象")
    depth = manifest.get("depth")
    samples = manifest.get("samples")
    if not isinstance(depth, int) or isinstance(depth, bool) or depth < 1:
        raise GatewayError(409, "probe_integrity_error", "探针 manifest.json 缺少合法 depth")
    if not isinstance(samples, list) or not samples:
        raise GatewayError(409, "probe_integrity_error", "探针 manifest.json 缺少 samples")
    return {
        "hashes": hashes,
        "depth": depth,
        "samples": len(samples),
        "settings": manifest.get("settings") if isinstance(manifest.get("settings"), dict) else {},
    }


def _checkpoint_resume_info(
    settings: Settings,
    db: Database,
    key: ApiKeyRecord,
    kind: str,
    checkpoint_id: str | None,
    equality_settings: dict[str, Any],
    target_total: int,
    total_label: str,
) -> tuple[dict[str, Any] | None, dict[str, Any], dict[str, Any]]:
    if not checkpoint_id:
        return None, {}, {}
    ckpt: TrainingCheckpointRecord | None = db.get_training_checkpoint(checkpoint_id)
    if ckpt is None or (not key.has_scope("admin") and ckpt.key_id != key.id):
        raise GatewayError(404, "checkpoint_not_found", "checkpoint 不存在")
    if ckpt.schema_version != 1:
        raise GatewayError(409, "resume_incompatible", "checkpoint schema 版本不受支持")
    if ckpt.kind != kind:
        raise GatewayError(409, "resume_incompatible", "checkpoint 类型与当前训练任务类型不一致")
    parent_job = db.get_job(ckpt.job_id)
    parent_detail = db.get_training_job(ckpt.job_id)
    if parent_job is None or parent_detail is None:
        raise GatewayError(409, "resume_incompatible", "checkpoint 来源任务记录缺失")
    if parent_detail.kind != kind:
        raise GatewayError(409, "resume_incompatible", "checkpoint 来源任务类型不一致")
    if parent_detail.settings != equality_settings:
        diff = sorted(
            k
            for k in set(parent_detail.settings) | set(equality_settings)
            if parent_detail.settings.get(k) != equality_settings.get(k)
        )
        detail = f"（不一致字段: {', '.join(diff[:8])}）" if diff else ""
        raise GatewayError(
            409,
            "resume_incompatible",
            f"checkpoint 与当前训练配置不兼容，需保持模型/数据/探针/超参/runtime 一致{detail}",
        )
    if target_total <= ckpt.step_or_epoch:
        raise GatewayError(
            409,
            "resume_not_advancing",
            f"目标 {total_label} ({target_total}) 必须大于 checkpoint 记录的 {ckpt.step_or_epoch}",
        )
    parent_output = Path(parent_job.work_dir) / "output"
    try:
        ckpt_path = safe_resolve_under(parent_output, ckpt.filename)
    except GatewayError:
        raise GatewayError(409, "checkpoint_integrity_error", "checkpoint 文件路径非法或已失效") from None
    if ckpt_path.is_symlink() or not ckpt_path.is_file():
        raise GatewayError(409, "checkpoint_integrity_error", "checkpoint 文件缺失")
    if ckpt_path.stat().st_size != ckpt.size_bytes or sha256_file(ckpt_path) != ckpt.sha256:
        raise GatewayError(409, "checkpoint_integrity_error", "checkpoint 文件哈希或大小与原记录不一致")
    internal_resume = {
        "checkpoint_id": ckpt.id,
        "job_id": ckpt.job_id,
        "filename": ckpt.filename,
        "step_or_epoch": ckpt.step_or_epoch,
    }
    lineage = {
        "parent_job_id": ckpt.job_id,
        "parent_checkpoint_id": ckpt.id,
        "parent_step_or_epoch": ckpt.step_or_epoch,
        "parent_kind": ckpt.kind,
    }
    public_resume = {
        "checkpoint_id": ckpt.id,
        "parent_job_id": ckpt.job_id,
        "parent_step_or_epoch": ckpt.step_or_epoch,
    }
    return internal_resume, lineage, public_resume


def prepare_training_submission(
    settings: Settings,
    db: Database,
    key: ApiKeyRecord,
    body: TrainingJobCreateRequest,
) -> dict[str, Any]:
    kind = body.kind
    if kind not in TRAINING_JOB_KINDS:
        raise GatewayError(400, "invalid_request", f"不支持的训练任务类型: {kind}")
    runtime = body.runtime or settings.training_runtime_profile
    if runtime != settings.training_runtime_profile:
        raise GatewayError(
            400,
            "unsupported_runtime",
            f"仅支持 runtime={settings.training_runtime_profile}",
        )
    if body.timeout_seconds is not None and body.timeout_seconds > settings.training_max_runtime_seconds:
        raise GatewayError(
            400,
            "invalid_timeout",
            f"timeout_seconds 不能超过训练上限 {settings.training_max_runtime_seconds}",
        )
    requested_timeout = body.timeout_seconds or settings.training_max_runtime_seconds
    if kind != "custom" and (body.script_id or body.script_args):
        raise GatewayError(400, "invalid_request", "仅 custom 训练任务支持 script_id/script_args")
    if kind == "custom":
        recipe_dict = _validate_custom_recipe(body.recipe)
        recipe = None
    else:
        recipe = parse_recipe(kind, body.recipe)
        recipe_dict = recipe.model_dump()

    dataset_asset: TrainingAssetRecord | None = None
    dataset_path: Path | None = None
    model_asset: TrainingAssetRecord | None = None
    model_path: Path | None = None
    probe_info: dict[str, Any] | None = None
    script_record: TrainingScriptRecord | None = None
    script_source_dir: Path | None = None

    if kind in ("assoc_train", "assoc_probe"):
        dataset_asset, dataset_path = resolve_training_asset_path(
            settings,
            db,
            "dataset",
            body.dataset,
            missing_code="dataset_not_found",
            field_name="dataset",
        )
        if recipe.tiny:
            if body.base_model:
                raise GatewayError(400, "invalid_request", "tiny 模式不应指定 base_model")
            model_name = None
        else:
            if not body.base_model:
                raise GatewayError(400, "invalid_request", "缺少 base_model")
            model_asset, model_path = resolve_training_asset_path(
                settings,
                db,
                "model",
                body.base_model,
                missing_code="base_model_not_found",
                field_name="base_model",
            )
            model_name = body.base_model

    if kind == "assoc_train":
        if body.probe_job_id:
            raise GatewayError(400, "invalid_request", "assoc_train 不支持 probe_job_id")
        assert dataset_asset is not None and dataset_path is not None
        splits = dataset_asset.metadata.get("splits", {})
        train_rows = int(splits.get("train", {}).get("rows", 0))
        val_rows = int(splits.get("validation", {}).get("rows", 0))
        if recipe.router_supervision == "oracle" and recipe.calibration_size >= train_rows:
            raise GatewayError(
                400,
                "invalid_recipe",
                f"calibration_size ({recipe.calibration_size}) 必须小于训练集大小 ({train_rows})",
            )
        if recipe.eval_size > val_rows:
            raise GatewayError(
                400,
                "invalid_recipe",
                f"eval_size ({recipe.eval_size}) 不能超过验证集大小 ({val_rows})",
            )
        depth = 8 if recipe.tiny else int(model_asset.metadata["depth"])  # type: ignore[union-attr]
        if isinstance(recipe.max_trigger_tokens, dict):
            active_blocks = set(range(recipe.assoc_stride, depth, recipe.assoc_stride))
            inactive = sorted(
                int(k) for k in recipe.max_trigger_tokens.keys() if int(k) not in active_blocks
            )
            if inactive:
                raise GatewayError(400, "invalid_recipe", f"inactive capacity block(s): {inactive}")
        warmup = recipe.effective_warmup_steps
        policy_weight = recipe.effective_policy_weight
        recipe_dict["warmup_steps"] = warmup
        recipe_dict["policy_weight"] = policy_weight
        dtype = "bfloat16" if settings.training_device == "cuda" and not recipe.train_backbone else "float32"
        execution_mode = (
            None
            if recipe.no_routing
            else (recipe.oracle_mode if recipe.router_supervision == "oracle" else "skip")
        )
        equality_settings = {
            "device": settings.training_device,
            "dtype": dtype,
            "tiny": recipe.tiny,
            "train_backbone": recipe.train_backbone,
            "backbone_lr": recipe.backbone_lr,
            "no_routing": recipe.no_routing,
            "router_supervision": recipe.router_supervision,
            "oracle_mode": recipe.oracle_mode,
            "calibration_size": recipe.calibration_size,
            "oracle_weight": recipe.oracle_weight,
            "oracle_min_gain": recipe.oracle_min_gain,
            "oracle_refresh_every": recipe.oracle_refresh_every,
            "seed": recipe.seed,
            "warmup_steps": warmup,
            "batch_size": recipe.batch_size,
            "max_length": recipe.max_length,
            "router_lr": recipe.router_lr,
            "film_lr": recipe.film_lr,
            "clip": recipe.clip,
            "policy_weight": policy_weight,
            "max_skip_mlp": recipe.max_skip_mlp,
            "assoc_stride": recipe.assoc_stride,
            "max_trigger_tokens": recipe_dict.get("max_trigger_tokens"),
            "data_hash": dataset_asset.metadata["manifest_sha256"],
            "base_hash": None if recipe.tiny else model_asset.metadata["base_hash"],  # type: ignore[union-attr]
            "tokenizer_hash": None if recipe.tiny else model_asset.metadata["tokenizer_hash"],  # type: ignore[union-attr]
            "execution_mode": execution_mode,
            "runtime_profile": settings.training_runtime_profile,
        }
        internal_resume, lineage, public_resume = _checkpoint_resume_info(
            settings,
            db,
            key,
            kind,
            body.resume_checkpoint_id,
            equality_settings,
            recipe.steps,
            "steps",
        )
        spec = {
            "kind": kind,
            "recipe": recipe_dict,
            "base_model": model_name,
            "dataset": body.dataset,
            "resume": internal_resume,
            "device": settings.training_device,
        }
        public_base_model = model_name
        public_dataset = body.dataset
        public_probe_job_id = None
    elif kind == "custom":
        if body.probe_job_id:
            raise GatewayError(400, "invalid_request", "custom 训练任务不支持 probe_job_id")
        if body.resume_checkpoint_id:
            raise GatewayError(400, "invalid_request", "custom 训练任务不支持从 checkpoint 恢复")
        script_record, script_source_dir = resolve_training_script(settings, db, key, body.script_id)
        model_name = None
        if body.base_model:
            model_asset, model_path = resolve_training_asset_path(
                settings,
                db,
                "model",
                body.base_model,
                missing_code="base_model_not_found",
                field_name="base_model",
            )
            model_name = body.base_model
        if body.dataset:
            dataset_asset, dataset_path = resolve_training_asset_path(
                settings,
                db,
                "dataset",
                body.dataset,
                missing_code="dataset_not_found",
                field_name="dataset",
            )
        equality_settings = {
            "kind": "custom",
            "script_id": script_record.id,
            "entrypoint": script_record.entrypoint,
            "script_sha256": script_record.sha256,
            "script_args": list(body.script_args),
            "recipe": recipe_dict,
            "base_model": model_name,
            "base_hash": model_asset.metadata["base_hash"] if model_asset else None,  # type: ignore[union-attr]
            "data_hash": dataset_asset.metadata["manifest_sha256"] if dataset_asset else None,  # type: ignore[union-attr]
            "device": settings.training_device,
            "runtime_profile": settings.training_runtime_profile,
        }
        internal_resume = None
        lineage = {}
        public_resume = {}
        spec = {
            "kind": kind,
            "recipe": recipe_dict,
            "base_model": model_name,
            "dataset": body.dataset,
            "script_id": script_record.id,
            "entrypoint": script_record.entrypoint,
            "script_sha256": script_record.sha256,
            "script_args": list(body.script_args),
            "resume": None,
            "device": settings.training_device,
        }
        public_base_model = model_name
        public_dataset = body.dataset
        public_probe_job_id = None
    elif kind == "assoc_retriever":
        if body.base_model or body.dataset:
            raise GatewayError(400, "invalid_request", "assoc_retriever 不接受 base_model/dataset，请使用 probe_job_id")
        if not body.probe_job_id:
            raise GatewayError(400, "invalid_request", "缺少 probe_job_id")
        probe_job = db.get_job(body.probe_job_id)
        if (
            probe_job is None
            or probe_job.kind != "assoc_probe"
            or (not key.has_scope("admin") and probe_job.key_id != key.id)
        ):
            raise GatewayError(404, "probe_not_found", "探针任务不存在")
        if probe_job.status != "succeeded":
            raise GatewayError(409, "probe_not_ready", f"探针任务尚未成功完成 (status={probe_job.status})")
        probe_info = validate_probe_job_output(settings, probe_job)
        equality_settings = {
            "hashes": probe_info["hashes"],
            "mode": recipe.mode,
            "device": settings.training_device,
            "batch_size": recipe.batch_size,
            "seed": recipe.seed,
            "hidden": recipe.hidden,
            "temperature": recipe.temperature,
            "lr": recipe.lr,
            "runtime_profile": settings.training_runtime_profile,
        }
        internal_resume, lineage, public_resume = _checkpoint_resume_info(
            settings,
            db,
            key,
            kind,
            body.resume_checkpoint_id,
            equality_settings,
            recipe.epochs,
            "epochs",
        )
        spec = {
            "kind": kind,
            "recipe": recipe_dict,
            "probe_job_id": body.probe_job_id,
            "probe_hashes": probe_info["hashes"],
            "resume": internal_resume,
            "device": settings.training_device,
        }
        public_base_model = None
        public_dataset = None
        public_probe_job_id = body.probe_job_id
    elif kind == "assoc_probe":
        assert recipe.tiny is not None
        if body.probe_job_id:
            raise GatewayError(400, "invalid_request", "assoc_probe 不支持 probe_job_id")
        if body.resume_checkpoint_id:
            raise GatewayError(400, "invalid_request", "assoc_probe 不支持从 checkpoint 恢复")
        assert dataset_asset is not None and dataset_path is not None
        splits = dataset_asset.metadata.get("splits", {})
        train_rows = int(splits.get("train", {}).get("rows", 0))
        if recipe.sequences > train_rows:
            raise GatewayError(
                400,
                "invalid_recipe",
                f"sequences ({recipe.sequences}) 超过训练集样本数 ({train_rows})",
            )
        depth = 8 if recipe.tiny else int(model_asset.metadata["depth"])  # type: ignore[union-attr]
        if recipe.blocks is not None and max(recipe.blocks) > depth:
            raise GatewayError(400, "invalid_recipe", f"blocks 必须在 1..{depth}")
        if recipe.blocks is None:
            recipe_dict["strides"] = recipe.effective_strides
            computed_blocks = sorted(
                {b for s in recipe.effective_strides for b in range(s, depth + 1, s)}
            )
            if not computed_blocks:
                raise GatewayError(400, "invalid_recipe", "strides 在当前模型深度下没有可用 block")
        else:
            recipe_dict["strides"] = None
        equality_settings = {
            "runtime_profile": settings.training_runtime_profile,
            "data_hash": dataset_asset.metadata["manifest_sha256"],
            "base_hash": None if recipe.tiny else model_asset.metadata["base_hash"],  # type: ignore[union-attr]
            "tokenizer_hash": None if recipe.tiny else model_asset.metadata["tokenizer_hash"],  # type: ignore[union-attr]
            "recipe": recipe_dict,
        }
        internal_resume = None
        lineage = {}
        public_resume = {}
        spec = {
            "kind": kind,
            "recipe": recipe_dict,
            "base_model": model_name,
            "dataset": body.dataset,
            "device": settings.training_device,
        }
        public_base_model = model_name
        public_dataset = body.dataset
        public_probe_job_id = None

    params_summary: dict[str, Any] = {
        "kind": kind,
        "runtime": runtime,
        "recipe": recipe_dict,
        "base_model": public_base_model,
        "dataset": public_dataset,
        "probe_job_id": public_probe_job_id,
        "resume_checkpoint_id": body.resume_checkpoint_id,
        "lineage": lineage,
        "timeout_seconds": requested_timeout,
    }
    if kind == "custom" and script_record is not None:
        params_summary["script_id"] = script_record.id
        params_summary["script_name"] = script_record.name
        params_summary["entrypoint"] = script_record.entrypoint
        params_summary["script_args"] = list(body.script_args)
    return {
        "kind": kind,
        "runtime": runtime,
        "spec": spec,
        "settings": equality_settings,
        "lineage": lineage,
        "public_resume": public_resume,
        "params_summary": params_summary,
        "requested_timeout": requested_timeout,
        "script_source_dir": script_source_dir,
    }


def build_training_metrics_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "event_count": len(events),
        "last_event": events[-1].get("event") if events else None,
        "last_train": None,
        "last_validation": None,
        "last_checkpoint": None,
    }
    for event in events:
        name = event.get("event")
        if name == "train":
            summary["last_train"] = {
                "step": event.get("step"),
                "epoch": event.get("epoch"),
                "task_ce": event.get("task_ce"),
                "loss": event.get("loss"),
            }
        elif name == "validation":
            summary["last_validation"] = {
                "step": event.get("step"),
                "scores": event.get("scores"),
                "greedy_trigger_rate": event.get("greedy_trigger_rate"),
            }
        elif name == "checkpoint":
            summary["last_checkpoint"] = {
                "step": event.get("step"),
                "epoch": event.get("epoch"),
                "filename": event.get("filename"),
            }
    return summary


def iter_metrics_events(
    output_dir: Path,
    *,
    max_bytes: int = _METRICS_MAX_SCAN_BYTES,
    from_tail: bool = False,
) -> Iterator[dict[str, Any]]:
    metrics_path = output_dir / "metrics.jsonl"
    if metrics_path.is_symlink() or not metrics_path.is_file():
        return
    try:
        file_size = metrics_path.stat().st_size
    except OSError:
        return
    start_offset = max(0, file_size - max_bytes) if from_tail and file_size > max_bytes else 0
    try:
        with metrics_path.open("rb") as fh:
            if start_offset:
                fh.seek(start_offset)
                fh.readline()
            bytes_read = start_offset
            for raw_line in fh:
                bytes_read += len(raw_line)
                if not from_tail and bytes_read > max_bytes:
                    break
                stripped = raw_line.decode("utf-8", errors="replace").strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except Exception:
                    continue
                if isinstance(parsed, dict):
                    yield parsed
    except Exception:
        return


def read_metrics_events(output_dir: Path, *, offset: int = 0, limit: int = 100) -> dict[str, Any]:
    metrics_path = output_dir / "metrics.jsonl"
    if metrics_path.is_symlink() or not metrics_path.is_file():
        return {"events": [], "total": 0, "offset": offset, "next_offset": offset, "truncated": False}
    try:
        scan_truncated = metrics_path.stat().st_size > _METRICS_MAX_SCAN_BYTES
    except OSError:
        scan_truncated = False
    events: list[dict[str, Any]] = []
    total = 0
    for parsed in iter_metrics_events(output_dir):
        if offset <= total < offset + limit:
            events.append(parsed)
        total += 1
    page = events
    next_offset = offset + len(page)
    return {
        "events": page,
        "total": total,
        "offset": offset,
        "next_offset": next_offset,
        "truncated": next_offset < total or scan_truncated,
    }


def read_all_metrics_events(output_dir: Path) -> list[dict[str, Any]]:
    return list(iter_metrics_events(output_dir, from_tail=True))


def build_training_metrics_summary_from_output(output_dir: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "event_count": 0,
        "last_event": None,
        "last_train": None,
        "last_validation": None,
        "last_checkpoint": None,
    }
    for event in iter_metrics_events(output_dir, from_tail=True):
        summary["event_count"] += 1
        name = event.get("event")
        summary["last_event"] = name
        if name == "train":
            summary["last_train"] = {
                "step": event.get("step"),
                "epoch": event.get("epoch"),
                "task_ce": event.get("task_ce"),
                "loss": event.get("loss"),
            }
        elif name == "validation":
            summary["last_validation"] = {
                "step": event.get("step"),
                "scores": event.get("scores"),
                "greedy_trigger_rate": event.get("greedy_trigger_rate"),
            }
        elif name == "checkpoint":
            summary["last_checkpoint"] = {
                "step": event.get("step"),
                "epoch": event.get("epoch"),
                "filename": event.get("filename"),
            }
    return summary
