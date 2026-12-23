from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from app.errors import GatewayError
from app.models import (
    ArtifactOut,
    AssignedPortOut,
    AuditEventOut,
    CONTAINER_ACTIVE_RESOURCE_STATES,
    ContainerOut,
    ContainerPortSpec,
    ContainerVolumeSpec,
    JobErrorOut,
    JobOut,
    KeyOut,
    KeyOwnerOut,
    MeResponse,
    SsoUserOut,
    TrainingAssetOut,
    TrainingScriptOut,
)

_UNSET: Any = object()


def _normalize_utc(dt: datetime | None = None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def utc_now_iso(dt: datetime | None = None) -> str:
    return _normalize_utc(dt).isoformat(timespec="seconds")


def parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    parsed = datetime.fromisoformat(ts)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def traffic_month_key(dt: datetime | None = None) -> str:
    return _normalize_utc(dt).strftime("%Y-%m")


def next_month_start_iso(dt: datetime | None = None) -> str:
    current = _normalize_utc(dt)
    if current.month == 12:
        next_dt = datetime(current.year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        next_dt = datetime(current.year, current.month + 1, 1, tzinfo=timezone.utc)
    return utc_now_iso(next_dt)


@dataclass(frozen=True)
class QuotaResetResult:
    reset_performed: bool
    pending: bool
    last_quota_reset_at: str | None
    next_quota_reset_at: str | None
    interval_days: int
    reset_keys_count: int


@dataclass
class SsoUserRecord:
    id: str
    username: str
    email: str
    name: str
    groups: list[str]
    is_admin: bool
    first_seen_at: str
    last_seen_at: str

    def to_user_out(self) -> SsoUserOut:
        return SsoUserOut(
            id=self.id,
            username=self.username,
            email=self.email,
            name=self.name,
            groups=list(self.groups),
            is_admin=self.is_admin,
            first_seen_at=self.first_seen_at,
            last_seen_at=self.last_seen_at,
        )


@dataclass
class ApiKeyRecord:
    id: str
    name: str
    key_prefix: str
    key_hash: str
    scopes: list[str]
    gpu_seconds_limit: int | None
    gpu_seconds_used: int
    max_call_seconds: int
    max_queue_wait_seconds: int
    max_upload_bytes: int
    created_at: str
    last_used_at: str | None
    revoked_at: str | None
    enabled: bool
    notes: str
    owner_id: str | None = None
    owner_username: str | None = None
    owner_email: str | None = None
    owner_name: str | None = None
    container_max_running: int | None = None
    container_max_total: int | None = None
    container_max_cpu_cores: float | None = None
    container_max_memory_mib: int | None = None
    traffic_bytes_limit: int | None = None
    traffic_bytes_bonus: int = 0
    traffic_bytes_used: int = 0
    traffic_ingress_bytes: int = 0
    traffic_egress_bytes: int = 0

    @property
    def is_revoked(self) -> bool:
        return self.revoked_at is not None

    def has_scope(self, scope: str) -> bool:
        return "admin" in self.scopes or scope in self.scopes

    def remaining_gpu_seconds(self) -> int | None:
        if self.gpu_seconds_limit is None:
            return None
        return max(0, self.gpu_seconds_limit - self.gpu_seconds_used)

    def traffic_effective_limit(self) -> int | None:
        if self.traffic_bytes_limit is None:
            return None
        return self.traffic_bytes_limit + max(0, self.traffic_bytes_bonus)

    def remaining_traffic_bytes(self) -> int | None:
        effective = self.traffic_effective_limit()
        if effective is None:
            return None
        return max(0, effective - self.traffic_bytes_used)

    def to_owner_out(self) -> KeyOwnerOut | None:
        if self.owner_id is None:
            return None
        return KeyOwnerOut(
            id=self.owner_id,
            username=self.owner_username or "",
            email=self.owner_email or "",
            name=self.owner_name or "",
        )

    def to_key_out(
        self,
        next_quota_reset_at: str | None = None,
        next_traffic_reset_at: str | None = None,
    ) -> KeyOut:
        return KeyOut(
            id=self.id,
            name=self.name,
            key_prefix=self.key_prefix,
            scopes=list(self.scopes),
            gpu_seconds_limit=self.gpu_seconds_limit,
            gpu_seconds_used=self.gpu_seconds_used,
            gpu_seconds_remaining=self.remaining_gpu_seconds(),
            traffic_bytes_limit=self.traffic_bytes_limit,
            traffic_bytes_bonus=self.traffic_bytes_bonus,
            traffic_bytes_used=self.traffic_bytes_used,
            traffic_ingress_bytes=self.traffic_ingress_bytes,
            traffic_egress_bytes=self.traffic_egress_bytes,
            traffic_bytes_remaining=self.remaining_traffic_bytes(),
            max_call_seconds=self.max_call_seconds,
            max_queue_wait_seconds=self.max_queue_wait_seconds,
            max_upload_bytes=self.max_upload_bytes,
            container_max_running=self.container_max_running,
            container_max_total=self.container_max_total,
            container_max_cpu_cores=self.container_max_cpu_cores,
            container_max_memory_mib=self.container_max_memory_mib,
            created_at=self.created_at,
            last_used_at=self.last_used_at,
            revoked_at=self.revoked_at,
            enabled=self.enabled,
            notes=self.notes,
            next_quota_reset_at=next_quota_reset_at,
            next_traffic_reset_at=next_traffic_reset_at,
            owner_id=self.owner_id,
            owner=self.to_owner_out(),
        )

    def to_me_response(
        self,
        next_quota_reset_at: str | None = None,
        next_traffic_reset_at: str | None = None,
    ) -> MeResponse:
        return MeResponse(
            id=self.id,
            name=self.name,
            key_prefix=self.key_prefix,
            scopes=list(self.scopes),
            gpu_seconds_limit=self.gpu_seconds_limit,
            gpu_seconds_used=self.gpu_seconds_used,
            gpu_seconds_remaining=self.remaining_gpu_seconds(),
            traffic_bytes_limit=self.traffic_bytes_limit,
            traffic_bytes_bonus=self.traffic_bytes_bonus,
            traffic_bytes_used=self.traffic_bytes_used,
            traffic_ingress_bytes=self.traffic_ingress_bytes,
            traffic_egress_bytes=self.traffic_egress_bytes,
            traffic_bytes_remaining=self.remaining_traffic_bytes(),
            max_call_seconds=self.max_call_seconds,
            max_queue_wait_seconds=self.max_queue_wait_seconds,
            max_upload_bytes=self.max_upload_bytes,
            container_max_running=self.container_max_running,
            container_max_total=self.container_max_total,
            container_max_cpu_cores=self.container_max_cpu_cores,
            container_max_memory_mib=self.container_max_memory_mib,
            created_at=self.created_at,
            last_used_at=self.last_used_at,
            enabled=self.enabled,
            next_quota_reset_at=next_quota_reset_at,
            next_traffic_reset_at=next_traffic_reset_at,
            owner_id=self.owner_id,
            owner=self.to_owner_out(),
        )


@dataclass
class JobRecord:
    id: str
    key_id: str
    kind: str
    status: str
    created_at: str
    started_at: str | None
    finished_at: str | None
    queued_seconds: float | None
    gpu_seconds: int
    timeout_seconds: int
    error_code: str | None
    error_message: str | None
    params_summary: dict[str, Any]
    prompt_id: str | None
    artifacts: list[dict[str, Any]]
    work_dir: str
    artifacts_cleaned_at: str | None = None

    def to_job_out(self) -> JobOut:
        err = None
        if self.error_code or self.error_message:
            err = JobErrorOut(
                code=self.error_code or "error",
                message=self.error_message or "任务失败",
            )
        return JobOut(
            id=self.id,
            key_id=self.key_id,
            kind=self.kind,  # type: ignore[arg-type]
            status=self.status,  # type: ignore[arg-type]
            created_at=self.created_at,
            started_at=self.started_at,
            finished_at=self.finished_at,
            queued_seconds=self.queued_seconds,
            gpu_seconds=self.gpu_seconds,
            timeout_seconds=self.timeout_seconds,
            error=err,
            params_summary=dict(self.params_summary),
            prompt_id=self.prompt_id,
            artifacts=[ArtifactOut(**a) for a in self.artifacts],
            artifacts_cleaned_at=self.artifacts_cleaned_at,
        )


_KEY_SELECT = """
    SELECT
        k.*,
        u.username AS owner_username,
        u.email AS owner_email,
        u.name AS owner_name
    FROM api_keys k
    LEFT JOIN sso_users u ON k.owner_id = u.id
"""


def _row_to_sso_user(row: sqlite3.Row) -> SsoUserRecord:
    return SsoUserRecord(
        id=row["id"],
        username=row["username"],
        email=row["email"],
        name=row["name"],
        groups=json.loads(row["groups"]),
        is_admin=bool(row["is_admin"]),
        first_seen_at=row["first_seen_at"],
        last_seen_at=row["last_seen_at"],
    )


def _row_to_key(row: sqlite3.Row) -> ApiKeyRecord:
    keys = row.keys()
    return ApiKeyRecord(
        id=row["id"],
        name=row["name"],
        key_prefix=row["key_prefix"],
        key_hash=row["key_hash"],
        scopes=json.loads(row["scopes"]),
        gpu_seconds_limit=row["gpu_seconds_limit"],
        gpu_seconds_used=row["gpu_seconds_used"],
        max_call_seconds=row["max_call_seconds"],
        max_queue_wait_seconds=row["max_queue_wait_seconds"],
        max_upload_bytes=row["max_upload_bytes"],
        created_at=row["created_at"],
        last_used_at=row["last_used_at"],
        revoked_at=row["revoked_at"],
        enabled=bool(row["enabled"]),
        notes=row["notes"],
        owner_id=row["owner_id"] if "owner_id" in keys else None,
        owner_username=row["owner_username"] if "owner_username" in keys else None,
        owner_email=row["owner_email"] if "owner_email" in keys else None,
        owner_name=row["owner_name"] if "owner_name" in keys else None,
        container_max_running=row["container_max_running"] if "container_max_running" in keys else None,
        container_max_total=row["container_max_total"] if "container_max_total" in keys else None,
        container_max_cpu_cores=row["container_max_cpu_cores"] if "container_max_cpu_cores" in keys else None,
        container_max_memory_mib=row["container_max_memory_mib"] if "container_max_memory_mib" in keys else None,
        traffic_bytes_limit=row["traffic_bytes_limit"] if "traffic_bytes_limit" in keys else None,
        traffic_bytes_bonus=int(row["traffic_bytes_bonus"]) if "traffic_bytes_bonus" in keys else 0,
        traffic_bytes_used=int(row["traffic_bytes_used"]) if "traffic_bytes_used" in keys else 0,
        traffic_ingress_bytes=int(row["traffic_ingress_bytes"]) if "traffic_ingress_bytes" in keys else 0,
        traffic_egress_bytes=int(row["traffic_egress_bytes"]) if "traffic_egress_bytes" in keys else 0,
    )


@dataclass
class ContainerRecord:
    id: str
    name: str
    key_id: str
    owner_id: str | None
    image: str
    command: list[str]
    args: list[str]
    working_dir: str | None
    env: dict[str, str]
    volumes: list[dict[str, Any]]
    cpu_cores: float
    memory_mib: int
    gpu_mode: str
    vram_budget_mib: int | None
    pids_limit: int
    shm_size_mib: int
    max_runtime_seconds: int
    effective_max_runtime_seconds: int | None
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
    ports: list[dict[str, Any]] = field(default_factory=list)
    assigned_ports: list[dict[str, Any]] = field(default_factory=list)
    profile: str = "test"
    persistent: bool = False
    auto_sleep_seconds: int = 600
    destroy_after_seconds: int = 3600
    last_active_at: str | None = None
    last_stop_reason: str | None = None

    def to_container_out(self) -> ContainerOut:
        return ContainerOut(
            id=self.id,
            name=self.name,
            key_id=self.key_id,
            owner_id=self.owner_id,
            image=self.image,
            command=list(self.command),
            args=list(self.args),
            working_dir=self.working_dir,
            env_keys=sorted(self.env.keys()),
            volumes=[ContainerVolumeSpec(**v) for v in self.volumes],
            ports=[ContainerPortSpec(**p) for p in self.ports],
            assigned_ports=[AssignedPortOut(**p) for p in self.assigned_ports],
            cpu_cores=self.cpu_cores,
            memory_mib=self.memory_mib,
            gpu_mode=self.gpu_mode,
            vram_budget_mib=self.vram_budget_mib,
            pids_limit=self.pids_limit,
            shm_size_mib=self.shm_size_mib,
            max_runtime_seconds=self.max_runtime_seconds,
            effective_max_runtime_seconds=self.effective_max_runtime_seconds,
            profile=self.profile,
            persistent=self.persistent,
            auto_sleep_seconds=self.auto_sleep_seconds,
            destroy_after_seconds=self.destroy_after_seconds,
            last_active_at=self.last_active_at,
            last_stop_reason=self.last_stop_reason,
            desired_state=self.desired_state,
            actual_state=self.actual_state,
            container_name=self.container_name,
            created_at=self.created_at,
            updated_at=self.updated_at,
            started_at=self.started_at,
            stopped_at=self.stopped_at,
            last_error_code=self.last_error_code,
            last_error_message=self.last_error_message,
            last_exit_code=self.last_exit_code,
        )


@dataclass
class AuditEventRecord:
    id: int
    actor_type: str
    actor_id: str
    action: str
    target_type: str
    target_id: str
    result: str
    detail: dict[str, Any]
    created_at: str

    def to_audit_out(self) -> AuditEventOut:
        return AuditEventOut(
            id=self.id,
            actor_type=self.actor_type,
            actor_id=self.actor_id,
            action=self.action,
            target_type=self.target_type,
            target_id=self.target_id,
            result=self.result,
            detail=dict(self.detail),
            created_at=self.created_at,
        )


@dataclass
class TrainingJobRecord:
    job_id: str
    kind: str
    runtime: str
    spec: dict[str, Any]
    settings: dict[str, Any]
    lineage: dict[str, Any]
    created_at: str


@dataclass
class TrainingAssetRecord:
    id: str
    kind: str
    name: str
    path: str
    size_bytes: int
    sha256: str
    metadata: dict[str, Any]
    created_at: str

    def to_out(self) -> TrainingAssetOut:
        return TrainingAssetOut(
            id=self.id,
            kind=self.kind,
            name=self.name,
            size_bytes=self.size_bytes,
            sha256=self.sha256,
            metadata=dict(self.metadata),
            created_at=self.created_at,
        )


@dataclass
class TrainingScriptRecord:
    id: str
    key_id: str
    name: str
    description: str
    entrypoint: str
    source_filename: str
    size_bytes: int
    upload_bytes: int
    sha256: str
    metadata: dict[str, Any]
    created_at: str

    def to_out(self) -> TrainingScriptOut:
        files = self.metadata.get("files", {})
        return TrainingScriptOut(
            id=self.id,
            key_id=self.key_id,
            name=self.name,
            description=self.description,
            entrypoint=self.entrypoint,
            source_filename=self.source_filename,
            size_bytes=self.size_bytes,
            upload_bytes=self.upload_bytes,
            sha256=self.sha256,
            file_count=len(files) if isinstance(files, dict) else 0,
            files=sorted(files.keys()) if isinstance(files, dict) else [],
            created_at=self.created_at,
        )


@dataclass
class TrainingCheckpointRecord:
    id: str
    job_id: str
    key_id: str
    kind: str
    filename: str
    step_or_epoch: int
    sha256: str
    size_bytes: int
    schema_version: int
    created_at: str

    def to_out(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "job_id": self.job_id,
            "kind": self.kind,
            "filename": self.filename,
            "step_or_epoch": self.step_or_epoch,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "schema_version": self.schema_version,
            "created_at": self.created_at,
        }



def _row_to_container(row: sqlite3.Row) -> ContainerRecord:
    return ContainerRecord(
        id=row["id"],
        name=row["name"],
        key_id=row["key_id"],
        owner_id=row["owner_id"],
        image=row["image"],
        command=json.loads(row["command"]),
        args=json.loads(row["args"]),
        working_dir=row["working_dir"],
        env=json.loads(row["env"]),
        volumes=json.loads(row["volumes"]),
        cpu_cores=float(row["cpu_cores"]),
        memory_mib=int(row["memory_mib"]),
        gpu_mode=row["gpu_mode"],
        vram_budget_mib=row["vram_budget_mib"],
        pids_limit=int(row["pids_limit"]),
        shm_size_mib=int(row["shm_size_mib"]),
        max_runtime_seconds=int(row["max_runtime_seconds"]),
        effective_max_runtime_seconds=row["effective_max_runtime_seconds"],
        desired_state=row["desired_state"],
        actual_state=row["actual_state"],
        container_name=row["container_name"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        started_at=row["started_at"],
        stopped_at=row["stopped_at"],
        last_error_code=row["last_error_code"],
        last_error_message=row["last_error_message"],
        last_exit_code=row["last_exit_code"],
        ports=json.loads(row["ports_json"]) if "ports_json" in row.keys() and row["ports_json"] else [],
        assigned_ports=(
            json.loads(row["assigned_ports_json"])
            if "assigned_ports_json" in row.keys() and row["assigned_ports_json"]
            else []
        ),
        profile=row["profile"] if "profile" in row.keys() and row["profile"] else "test",
        persistent=bool(row["persistent"]) if "persistent" in row.keys() else False,
        auto_sleep_seconds=(
            int(row["auto_sleep_seconds"]) if "auto_sleep_seconds" in row.keys() else 600
        ),
        destroy_after_seconds=(
            int(row["destroy_after_seconds"]) if "destroy_after_seconds" in row.keys() else 3600
        ),
        last_active_at=row["last_active_at"] if "last_active_at" in row.keys() else None,
        last_stop_reason=row["last_stop_reason"] if "last_stop_reason" in row.keys() else None,
    )


def _row_to_audit(row: sqlite3.Row) -> AuditEventRecord:
    return AuditEventRecord(
        id=int(row["id"]),
        actor_type=row["actor_type"],
        actor_id=row["actor_id"],
        action=row["action"],
        target_type=row["target_type"],
        target_id=row["target_id"],
        result=row["result"],
        detail=json.loads(row["detail"]),
        created_at=row["created_at"],
    )


def _row_to_job(row: sqlite3.Row) -> JobRecord:
    return JobRecord(
        id=row["id"],
        key_id=row["key_id"],
        kind=row["kind"],
        status=row["status"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        queued_seconds=row["queued_seconds"],
        gpu_seconds=row["gpu_seconds"],
        timeout_seconds=row["timeout_seconds"],
        error_code=row["error_code"],
        error_message=row["error_message"],
        params_summary=json.loads(row["params_summary"]),
        prompt_id=row["prompt_id"],
        artifacts=json.loads(row["artifacts"]),
        work_dir=row["work_dir"],
        artifacts_cleaned_at=row["artifacts_cleaned_at"],
    )


class Database:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            parent = self.db_path.parent
            if not parent.exists():
                parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            self._conn = conn
            try:
                os.chmod(self.db_path, 0o600)
            except OSError:
                pass
        return self._conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def init_schema(self, *, seed_quota_anchor: bool = True, now: datetime | None = None) -> None:
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS sso_users (
                        id TEXT PRIMARY KEY,
                        username TEXT NOT NULL DEFAULT '',
                        email TEXT NOT NULL DEFAULT '',
                        name TEXT NOT NULL DEFAULT '',
                        groups TEXT NOT NULL DEFAULT '[]',
                        is_admin INTEGER NOT NULL DEFAULT 0,
                        first_seen_at TEXT NOT NULL,
                        last_seen_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS api_keys (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        key_prefix TEXT NOT NULL,
                        key_hash TEXT NOT NULL UNIQUE,
                        scopes TEXT NOT NULL,
                        gpu_seconds_limit INTEGER NULL,
                        gpu_seconds_used INTEGER NOT NULL DEFAULT 0,
                        max_call_seconds INTEGER NOT NULL,
                        max_queue_wait_seconds INTEGER NOT NULL,
                        max_upload_bytes INTEGER NOT NULL,
                        created_at TEXT NOT NULL,
                        last_used_at TEXT NULL,
                        revoked_at TEXT NULL,
                        enabled INTEGER NOT NULL DEFAULT 1,
                        notes TEXT NOT NULL DEFAULT '',
                        owner_id TEXT NULL REFERENCES sso_users(id),
                        container_max_running INTEGER NULL,
                        container_max_total INTEGER NULL,
                        container_max_cpu_cores REAL NULL,
                        container_max_memory_mib INTEGER NULL,
                        traffic_bytes_limit INTEGER NULL,
                        traffic_bytes_bonus INTEGER NOT NULL DEFAULT 0,
                        traffic_bytes_used INTEGER NOT NULL DEFAULT 0,
                        traffic_ingress_bytes INTEGER NOT NULL DEFAULT 0,
                        traffic_egress_bytes INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE INDEX IF NOT EXISTS idx_api_keys_prefix ON api_keys(key_prefix);

                    CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY,
                        key_id TEXT NOT NULL REFERENCES api_keys(id),
                        kind TEXT NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        started_at TEXT NULL,
                        finished_at TEXT NULL,
                        queued_seconds REAL NULL,
                        gpu_seconds INTEGER NOT NULL DEFAULT 0,
                        timeout_seconds INTEGER NOT NULL,
                        error_code TEXT NULL,
                        error_message TEXT NULL,
                        params_summary TEXT NOT NULL DEFAULT '{}',
                        prompt_id TEXT NULL,
                        artifacts TEXT NOT NULL DEFAULT '[]',
                        artifacts_cleaned_at TEXT NULL,
                        work_dir TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_jobs_key_created ON jobs(key_id, created_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at ASC);

                    CREATE TABLE IF NOT EXISTS usage_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        kind TEXT NOT NULL,
                        key_id TEXT NOT NULL REFERENCES api_keys(id),
                        job_id TEXT NULL,
                        model TEXT NULL,
                        status TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        ended_at TEXT NOT NULL,
                        gpu_seconds INTEGER NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_usage_key_started ON usage_events(key_id, started_at DESC);

                    CREATE TABLE IF NOT EXISTS meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS containers (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        key_id TEXT NOT NULL REFERENCES api_keys(id),
                        owner_id TEXT NULL REFERENCES sso_users(id),
                        image TEXT NOT NULL,
                        command TEXT NOT NULL DEFAULT '[]',
                        args TEXT NOT NULL DEFAULT '[]',
                        working_dir TEXT NULL,
                        env TEXT NOT NULL DEFAULT '{}',
                        volumes TEXT NOT NULL DEFAULT '[]',
                        ports_json TEXT NOT NULL DEFAULT '[]',
                        assigned_ports_json TEXT NOT NULL DEFAULT '[]',
                        profile TEXT NOT NULL DEFAULT 'test',
                        persistent INTEGER NOT NULL DEFAULT 0,
                        auto_sleep_seconds INTEGER NOT NULL DEFAULT 600,
                        destroy_after_seconds INTEGER NOT NULL DEFAULT 3600,
                        last_active_at TEXT NULL,
                        last_stop_reason TEXT NULL,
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
                    CREATE INDEX IF NOT EXISTS idx_containers_key_id ON containers(key_id);
                    CREATE INDEX IF NOT EXISTS idx_containers_actual_state ON containers(actual_state);
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_containers_key_name_active
                        ON containers(key_id, name) WHERE actual_state != 'destroyed';

                    CREATE TABLE IF NOT EXISTS audit_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        actor_type TEXT NOT NULL,
                        actor_id TEXT NOT NULL,
                        action TEXT NOT NULL,
                        target_type TEXT NOT NULL,
                        target_id TEXT NOT NULL,
                        result TEXT NOT NULL,
                        detail TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_audit_target
                        ON audit_events(target_type, target_id, created_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_audit_created
                        ON audit_events(created_at DESC);

                    CREATE TABLE IF NOT EXISTS idempotency_keys (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        key_id TEXT NOT NULL REFERENCES api_keys(id),
                        idempotency_key TEXT NOT NULL,
                        method TEXT NOT NULL,
                        path TEXT NOT NULL,
                        request_hash TEXT NOT NULL,
                        state TEXT NOT NULL,
                        status_code INTEGER NULL,
                        response_json TEXT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        expires_at TEXT NULL,
                        UNIQUE(key_id, idempotency_key)
                    );
                    CREATE INDEX IF NOT EXISTS idx_idempotency_expires
                        ON idempotency_keys(expires_at);

                    CREATE TABLE IF NOT EXISTS training_jobs (
                        job_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
                        kind TEXT NOT NULL,
                        runtime TEXT NOT NULL,
                        spec_json TEXT NOT NULL DEFAULT '{}',
                        settings_json TEXT NOT NULL DEFAULT '{}',
                        lineage_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS training_assets (
                        id TEXT PRIMARY KEY,
                        kind TEXT NOT NULL,
                        name TEXT NOT NULL,
                        path TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL DEFAULT 0,
                        sha256 TEXT NOT NULL DEFAULT '',
                        metadata_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL,
                        UNIQUE(kind, name)
                    );

                    CREATE TABLE IF NOT EXISTS training_checkpoints (
                        id TEXT PRIMARY KEY,
                        job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                        key_id TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        step_or_epoch INTEGER NOT NULL,
                        sha256 TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL,
                        schema_version INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL,
                        UNIQUE(job_id, filename)
                    );
                    CREATE INDEX IF NOT EXISTS idx_training_checkpoints_job
                        ON training_checkpoints(job_id, id);

                    CREATE TABLE IF NOT EXISTS training_scripts (
                        id TEXT PRIMARY KEY,
                        key_id TEXT NOT NULL,
                        name TEXT NOT NULL,
                        description TEXT NOT NULL DEFAULT '',
                        entrypoint TEXT NOT NULL,
                        source_filename TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL DEFAULT 0,
                        upload_bytes INTEGER NOT NULL DEFAULT 0,
                        sha256 TEXT NOT NULL DEFAULT '',
                        metadata_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_training_scripts_key
                        ON training_scripts(key_id, created_at DESC);
                    """
                )
                cols = {row["name"] for row in conn.execute("PRAGMA table_info(api_keys)").fetchall()}
                if "owner_id" not in cols:
                    conn.execute("ALTER TABLE api_keys ADD COLUMN owner_id TEXT NULL REFERENCES sso_users(id)")
                for key_col, key_type in (
                    ("container_max_running", "INTEGER NULL"),
                    ("container_max_total", "INTEGER NULL"),
                    ("container_max_cpu_cores", "REAL NULL"),
                    ("container_max_memory_mib", "INTEGER NULL"),
                    ("traffic_bytes_limit", "INTEGER NULL"),
                    ("traffic_bytes_bonus", "INTEGER NOT NULL DEFAULT 0"),
                    ("traffic_bytes_used", "INTEGER NOT NULL DEFAULT 0"),
                    ("traffic_ingress_bytes", "INTEGER NOT NULL DEFAULT 0"),
                    ("traffic_egress_bytes", "INTEGER NOT NULL DEFAULT 0"),
                ):
                    if key_col not in cols:
                        conn.execute(f"ALTER TABLE api_keys ADD COLUMN {key_col} {key_type}")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_api_keys_owner ON api_keys(owner_id)")
                ct_cols = {row["name"] for row in conn.execute("PRAGMA table_info(containers)").fetchall()}
                if "owner_id" not in ct_cols:
                    conn.execute("ALTER TABLE containers ADD COLUMN owner_id TEXT NULL REFERENCES sso_users(id)")
                if "ports_json" not in ct_cols:
                    conn.execute("ALTER TABLE containers ADD COLUMN ports_json TEXT NOT NULL DEFAULT '[]'")
                if "assigned_ports_json" not in ct_cols:
                    conn.execute("ALTER TABLE containers ADD COLUMN assigned_ports_json TEXT NOT NULL DEFAULT '[]'")
                for ct_col, ct_ddl in (
                    ("profile", "profile TEXT NOT NULL DEFAULT 'test'"),
                    ("persistent", "persistent INTEGER NOT NULL DEFAULT 0"),
                    ("auto_sleep_seconds", "auto_sleep_seconds INTEGER NOT NULL DEFAULT 600"),
                    ("destroy_after_seconds", "destroy_after_seconds INTEGER NOT NULL DEFAULT 3600"),
                    ("last_active_at", "last_active_at TEXT NULL"),
                    ("last_stop_reason", "last_stop_reason TEXT NULL"),
                ):
                    if ct_col not in ct_cols:
                        conn.execute(f"ALTER TABLE containers ADD COLUMN {ct_ddl}")
                job_cols = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
                if "artifacts_cleaned_at" not in job_cols:
                    conn.execute("ALTER TABLE jobs ADD COLUMN artifacts_cleaned_at TEXT NULL")
                if seed_quota_anchor:
                    conn.execute(
                        "INSERT OR IGNORE INTO meta (key, value) VALUES ('last_quota_reset_at', ?)",
                        (utc_now_iso(now),),
                    )
                conn.execute(
                    "INSERT OR IGNORE INTO meta (key, value) VALUES ('traffic_quota_month', ?)",
                    (traffic_month_key(now),),
                )

    def upsert_sso_user(
        self,
        *,
        user_id: str,
        username: str,
        email: str,
        name: str,
        groups: list[str],
        is_admin: bool,
        now: datetime | None = None,
    ) -> SsoUserRecord:
        now_iso = utc_now_iso(now)
        groups_json = json.dumps(groups, ensure_ascii=False)
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO sso_users (
                        id, username, email, name, groups, is_admin, first_seen_at, last_seen_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        username = excluded.username,
                        email = excluded.email,
                        name = excluded.name,
                        groups = excluded.groups,
                        is_admin = excluded.is_admin,
                        last_seen_at = excluded.last_seen_at
                    """,
                    (
                        user_id,
                        username,
                        email,
                        name,
                        groups_json,
                        1 if is_admin else 0,
                        now_iso,
                        now_iso,
                    ),
                )
            row = conn.execute("SELECT * FROM sso_users WHERE id = ?", (user_id,)).fetchone()
            assert row is not None
            return _row_to_sso_user(row)

    def get_sso_user(self, user_id: str) -> SsoUserRecord | None:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute("SELECT * FROM sso_users WHERE id = ?", (user_id,)).fetchone()
            return _row_to_sso_user(row) if row else None

    def list_sso_users(self) -> list[SsoUserRecord]:
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT * FROM sso_users ORDER BY last_seen_at DESC, username ASC, id ASC"
            ).fetchall()
            return [_row_to_sso_user(r) for r in rows]

    def list_sso_users_with_key_counts(self) -> list[tuple[SsoUserRecord, int]]:
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                """
                SELECT u.*, COUNT(k.id) AS key_count
                FROM sso_users u
                LEFT JOIN api_keys k ON k.owner_id = u.id
                GROUP BY u.id
                ORDER BY u.last_seen_at DESC, u.username ASC, u.id ASC
                """
            ).fetchall()
            return [(_row_to_sso_user(r), int(r["key_count"])) for r in rows]

    def create_key(
        self,
        *,
        name: str,
        key_prefix: str,
        key_hash: str,
        scopes: list[str],
        gpu_seconds_limit: int | None,
        max_call_seconds: int,
        max_queue_wait_seconds: int,
        max_upload_bytes: int,
        notes: str = "",
        owner_id: str | None = None,
        container_max_running: int | None = None,
        container_max_total: int | None = None,
        container_max_cpu_cores: float | None = None,
        container_max_memory_mib: int | None = None,
        traffic_bytes_limit: int | None = None,
        traffic_bytes_bonus: int = 0,
    ) -> ApiKeyRecord:
        key_id = f"key_{uuid.uuid4().hex[:16]}"
        now = utc_now_iso()
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO api_keys (
                        id, name, key_prefix, key_hash, scopes,
                        gpu_seconds_limit, gpu_seconds_used,
                        max_call_seconds, max_queue_wait_seconds, max_upload_bytes,
                        created_at, last_used_at, revoked_at, enabled, notes, owner_id,
                        container_max_running, container_max_total,
                        container_max_cpu_cores, container_max_memory_mib,
                        traffic_bytes_limit, traffic_bytes_bonus
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, NULL, NULL, 1, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key_id,
                        name,
                        key_prefix,
                        key_hash,
                        json.dumps(scopes),
                        gpu_seconds_limit,
                        max_call_seconds,
                        max_queue_wait_seconds,
                        max_upload_bytes,
                        now,
                        notes,
                        owner_id,
                        container_max_running,
                        container_max_total,
                        container_max_cpu_cores,
                        container_max_memory_mib,
                        traffic_bytes_limit,
                        traffic_bytes_bonus,
                    ),
                )
            row = conn.execute(f"{_KEY_SELECT} WHERE k.id = ?", (key_id,)).fetchone()
            assert row is not None
            return _row_to_key(row)

    def get_key_by_id(self, key_id: str) -> ApiKeyRecord | None:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(f"{_KEY_SELECT} WHERE k.id = ?", (key_id,)).fetchone()
            return _row_to_key(row) if row else None

    def get_keys_by_prefix(self, key_prefix: str) -> list[ApiKeyRecord]:
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(f"{_KEY_SELECT} WHERE k.key_prefix = ?", (key_prefix,)).fetchall()
            return [_row_to_key(r) for r in rows]

    def list_keys(self, *, owner_id: str | None = None) -> list[ApiKeyRecord]:
        with self._lock:
            conn = self._get_conn()
            if owner_id is not None:
                rows = conn.execute(
                    f"{_KEY_SELECT} WHERE k.owner_id = ? ORDER BY k.created_at DESC",
                    (owner_id,),
                ).fetchall()
            else:
                rows = conn.execute(f"{_KEY_SELECT} ORDER BY k.created_at DESC").fetchall()
            return [_row_to_key(r) for r in rows]

    def update_key(
        self,
        key_id: str,
        *,
        name: str | None = None,
        scopes: list[str] | None = None,
        gpu_seconds_limit: int | None = None,
        clear_gpu_seconds_limit: bool = False,
        max_call_seconds: int | None = None,
        max_queue_wait_seconds: int | None = None,
        max_upload_bytes: int | None = None,
        enabled: bool | None = None,
        notes: str | None = None,
        owner_id: str | None = None,
        set_owner: bool = False,
        container_max_running: int | None = None,
        container_max_total: int | None = None,
        container_max_cpu_cores: float | None = None,
        container_max_memory_mib: int | None = None,
        clear_container_quota: bool = False,
        traffic_bytes_limit: int | None = None,
        traffic_bytes_bonus: int | None = None,
        clear_traffic_bytes_limit: bool = False,
    ) -> ApiKeyRecord | None:
        with self._lock:
            conn = self._get_conn()
            existing = self.get_key_by_id(key_id)
            if existing is None:
                return None

            sets: list[str] = []
            params: list[Any] = []
            if name is not None:
                sets.append("name = ?")
                params.append(name)
            if scopes is not None:
                sets.append("scopes = ?")
                params.append(json.dumps(scopes))
            if clear_gpu_seconds_limit:
                sets.append("gpu_seconds_limit = NULL")
            elif gpu_seconds_limit is not None:
                sets.append("gpu_seconds_limit = ?")
                params.append(gpu_seconds_limit)
            if clear_traffic_bytes_limit:
                sets.append("traffic_bytes_limit = NULL")
            elif traffic_bytes_limit is not None:
                sets.append("traffic_bytes_limit = ?")
                params.append(traffic_bytes_limit)
            if traffic_bytes_bonus is not None:
                sets.append("traffic_bytes_bonus = ?")
                params.append(traffic_bytes_bonus)
            if max_call_seconds is not None:
                sets.append("max_call_seconds = ?")
                params.append(max_call_seconds)
            if max_queue_wait_seconds is not None:
                sets.append("max_queue_wait_seconds = ?")
                params.append(max_queue_wait_seconds)
            if max_upload_bytes is not None:
                sets.append("max_upload_bytes = ?")
                params.append(max_upload_bytes)
            if enabled is not None:
                sets.append("enabled = ?")
                params.append(1 if enabled else 0)
            if notes is not None:
                sets.append("notes = ?")
                params.append(notes)
            if set_owner:
                sets.append("owner_id = ?")
                params.append(owner_id)
            if clear_container_quota:
                sets.extend([
                    "container_max_running = NULL",
                    "container_max_total = NULL",
                    "container_max_cpu_cores = NULL",
                    "container_max_memory_mib = NULL",
                ])
            else:
                if container_max_running is not None:
                    sets.append("container_max_running = ?")
                    params.append(container_max_running)
                if container_max_total is not None:
                    sets.append("container_max_total = ?")
                    params.append(container_max_total)
                if container_max_cpu_cores is not None:
                    sets.append("container_max_cpu_cores = ?")
                    params.append(float(container_max_cpu_cores))
                if container_max_memory_mib is not None:
                    sets.append("container_max_memory_mib = ?")
                    params.append(container_max_memory_mib)

            if sets:
                params.append(key_id)
                with conn:
                    conn.execute(f"UPDATE api_keys SET {', '.join(sets)} WHERE id = ?", params)

            return self.get_key_by_id(key_id)

    def set_key_owner(self, key_id: str, owner_id: str | None) -> ApiKeyRecord | None:
        return self.update_key(key_id, owner_id=owner_id, set_owner=True)

    def revoke_key(self, key_id: str) -> tuple[ApiKeyRecord | None, int]:
        now = utc_now_iso()
        with self._lock:
            conn = self._get_conn()
            existing = self.get_key_by_id(key_id)
            if existing is None:
                return None, 0
            with conn:
                if existing.revoked_at is None:
                    conn.execute(
                        "UPDATE api_keys SET revoked_at = ?, enabled = 0 WHERE id = ?",
                        (now, key_id),
                    )
                cur = conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'canceled', finished_at = ?, error_code = 'key_revoked', error_message = 'API Key 已吊销'
                    WHERE key_id = ? AND status = 'queued'
                    """,
                    (now, key_id),
                )
                canceled_count = cur.rowcount
            return self.get_key_by_id(key_id), canceled_count

    def reset_key_usage(self, key_id: str) -> ApiKeyRecord | None:
        with self._lock:
            conn = self._get_conn()
            if self.get_key_by_id(key_id) is None:
                return None
            with conn:
                conn.execute(
                    """
                    UPDATE api_keys
                    SET gpu_seconds_used = 0,
                        traffic_bytes_used = 0,
                        traffic_ingress_bytes = 0,
                        traffic_egress_bytes = 0
                    WHERE id = ?
                    """,
                    (key_id,),
                )
            return self.get_key_by_id(key_id)

    def touch_key_last_used(self, key_id: str) -> None:
        now = utc_now_iso()
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute("UPDATE api_keys SET last_used_at = ? WHERE id = ?", (now, key_id))

    def add_key_gpu_usage(self, key_id: str, gpu_seconds: int) -> None:
        if gpu_seconds <= 0:
            return
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    "UPDATE api_keys SET gpu_seconds_used = gpu_seconds_used + ? WHERE id = ?",
                    (gpu_seconds, key_id),
                )

    def ensure_traffic_period(self, now: datetime | None = None) -> bool:
        current_month = traffic_month_key(now)
        with self._lock:
            conn = self._get_conn()
            stored = self.get_meta("traffic_quota_month")
            if stored == current_month:
                return False
            if stored is None:
                with conn:
                    conn.execute(
                        "INSERT OR IGNORE INTO meta (key, value) VALUES ('traffic_quota_month', ?)",
                        (current_month,),
                    )
                return False
            with conn:
                conn.execute(
                    """
                    UPDATE api_keys
                    SET traffic_bytes_used = 0,
                        traffic_ingress_bytes = 0,
                        traffic_egress_bytes = 0,
                        traffic_bytes_bonus = 0
                    WHERE traffic_bytes_used != 0
                       OR traffic_ingress_bytes != 0
                       OR traffic_egress_bytes != 0
                       OR traffic_bytes_bonus != 0
                    """
                )
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('traffic_quota_month', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (current_month,),
                )
            return True

    def add_key_traffic_usage(
        self,
        key_id: str,
        ingress_bytes: int,
        egress_bytes: int,
        *,
        now: datetime | None = None,
    ) -> None:
        ingress = max(0, int(ingress_bytes))
        egress = max(0, int(egress_bytes))
        total = ingress + egress
        if total <= 0:
            return
        self.ensure_traffic_period(now)
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    UPDATE api_keys
                    SET traffic_ingress_bytes = traffic_ingress_bytes + ?,
                        traffic_egress_bytes = traffic_egress_bytes + ?,
                        traffic_bytes_used = traffic_bytes_used + ?
                    WHERE id = ?
                    """,
                    (ingress, egress, total, key_id),
                )

    def get_next_traffic_reset_at(self, now: datetime | None = None) -> str:
        return next_month_start_iso(now)

    def get_traffic_reset_status(self, now: datetime | None = None) -> dict[str, Any]:
        return {
            "month": traffic_month_key(now),
            "next_reset_at": next_month_start_iso(now),
        }

    def create_job(
        self,
        *,
        job_id: str,
        key_id: str,
        kind: str,
        timeout_seconds: int,
        params_summary: dict[str, Any],
        work_dir: str,
    ) -> JobRecord:
        now = utc_now_iso()
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO jobs (
                        id, key_id, kind, status, created_at,
                        started_at, finished_at, queued_seconds, gpu_seconds,
                        timeout_seconds, error_code, error_message,
                        params_summary, prompt_id, artifacts, work_dir
                    ) VALUES (?, ?, ?, 'queued', ?, NULL, NULL, NULL, 0, ?, NULL, NULL, ?, NULL, '[]', ?)
                    """,
                    (
                        job_id,
                        key_id,
                        kind,
                        now,
                        timeout_seconds,
                        json.dumps(params_summary, ensure_ascii=False),
                        work_dir,
                    ),
                )
            job = self.get_job(job_id)
            assert job is not None
            return job

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return _row_to_job(row) if row else None

    def list_jobs(
        self,
        *,
        key_id: str | None = None,
        key_ids: list[str] | None = None,
        owner_id: str | None = None,
        status: str | None = None,
        kinds: list[str] | tuple[str, ...] | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[JobRecord], int]:
        if key_ids is not None and len(key_ids) == 0:
            return [], 0

        joins = ""
        where: list[str] = []
        params: list[Any] = []
        if owner_id is not None:
            joins = "JOIN api_keys k ON k.id = j.key_id"
            where.append("k.owner_id = ?")
            params.append(owner_id)
        if key_id is not None:
            where.append("j.key_id = ?")
            params.append(key_id)
        if key_ids is not None:
            placeholders = ", ".join("?" for _ in key_ids)
            where.append(f"j.key_id IN ({placeholders})")
            params.extend(key_ids)
        if status is not None:
            where.append("j.status = ?")
            params.append(status)
        if kinds is not None:
            if len(kinds) == 0:
                return [], 0
            placeholders = ", ".join("?" for _ in kinds)
            where.append(f"j.kind IN ({placeholders})")
            params.extend(list(kinds))
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""

        with self._lock:
            conn = self._get_conn()
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM jobs j {joins} {where_sql}",
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = conn.execute(
                f"SELECT j.* FROM jobs j {joins} {where_sql} ORDER BY j.created_at DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            return [_row_to_job(r) for r in rows], total

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
        queued_seconds: float | None = None,
        gpu_seconds: int | None = None,
        timeout_seconds: int | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        prompt_id: str | None = None,
        artifacts: list[dict[str, Any]] | None = None,
    ) -> JobRecord | None:
        with self._lock:
            conn = self._get_conn()
            sets: list[str] = []
            params: list[Any] = []
            if status is not None:
                sets.append("status = ?")
                params.append(status)
            if started_at is not None:
                sets.append("started_at = ?")
                params.append(started_at)
            if finished_at is not None:
                sets.append("finished_at = ?")
                params.append(finished_at)
            if queued_seconds is not None:
                sets.append("queued_seconds = ?")
                params.append(queued_seconds)
            if gpu_seconds is not None:
                sets.append("gpu_seconds = ?")
                params.append(gpu_seconds)
            if timeout_seconds is not None:
                sets.append("timeout_seconds = ?")
                params.append(timeout_seconds)
            if error_code is not None:
                sets.append("error_code = ?")
                params.append(error_code)
            if error_message is not None:
                sets.append("error_message = ?")
                params.append(error_message)
            if prompt_id is not None:
                sets.append("prompt_id = ?")
                params.append(prompt_id)
            if artifacts is not None:
                sets.append("artifacts = ?")
                params.append(json.dumps(artifacts, ensure_ascii=False))
            if not sets:
                return self.get_job(job_id)
            params.append(job_id)
            with conn:
                conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", params)
            return self.get_job(job_id)

    def mark_job_running_if_queued(
        self,
        job_id: str,
        *,
        started_at: str,
        queued_seconds: float,
        timeout_seconds: int,
    ) -> bool:
        with self._lock:
            conn = self._get_conn()
            with conn:
                cur = conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'running', started_at = ?, queued_seconds = ?, timeout_seconds = ?
                    WHERE id = ? AND status = 'queued'
                    """,
                    (started_at, queued_seconds, timeout_seconds, job_id),
                )
                return cur.rowcount > 0

    def cancel_queued_job(
        self,
        job_id: str,
        error_code: str = "canceled",
        error_message: str = "任务已取消",
    ) -> bool:
        now = utc_now_iso()
        with self._lock:
            conn = self._get_conn()
            with conn:
                cur = conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'canceled', finished_at = ?, error_code = ?, error_message = ?
                    WHERE id = ? AND status = 'queued'
                    """,
                    (now, error_code, error_message, job_id),
                )
                return cur.rowcount > 0

    def recover_interrupted_jobs(self) -> list[JobRecord]:
        now = utc_now_iso()
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'failed',
                        finished_at = ?,
                        error_code = 'gateway_restarted',
                        error_message = '网关重启导致运行中任务中断'
                    WHERE status = 'running'
                    """,
                    (now,),
                )
            rows = conn.execute(
                "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at ASC"
            ).fetchall()
            return [_row_to_job(r) for r in rows]

    def list_expired_jobs(self, cutoff_iso: str) -> list[JobRecord]:
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                """
                SELECT * FROM jobs
                WHERE status IN ('succeeded', 'failed', 'canceled', 'timed_out')
                  AND kind NOT IN ('assoc_train', 'assoc_retriever', 'assoc_probe', 'custom')
                  AND COALESCE(finished_at, created_at) < ?
                """,
                (cutoff_iso,),
            ).fetchall()
            return [_row_to_job(r) for r in rows]

    def list_jobs_pending_artifact_cleanup(self, cutoff_iso: str) -> list[JobRecord]:
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                """
                SELECT * FROM jobs
                WHERE status IN ('succeeded', 'failed', 'canceled', 'timed_out')
                  AND kind NOT IN ('assoc_train', 'assoc_retriever', 'assoc_probe', 'custom')
                  AND artifacts != '[]'
                  AND artifacts_cleaned_at IS NULL
                  AND COALESCE(finished_at, created_at) < ?
                ORDER BY COALESCE(finished_at, created_at) ASC
                """,
                (cutoff_iso,),
            ).fetchall()
            return [_row_to_job(r) for r in rows]

    def mark_job_artifacts_cleaned(self, job_id: str, cleaned_at: str) -> None:
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    "UPDATE jobs SET artifacts = '[]', artifacts_cleaned_at = ? WHERE id = ?",
                    (cleaned_at, job_id),
                )

    def delete_job_record(self, job_id: str) -> None:
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))

    def record_usage_event(
        self,
        *,
        kind: str,
        key_id: str,
        job_id: str | None,
        model: str | None,
        status: str,
        started_at: str,
        ended_at: str,
        gpu_seconds: int,
    ) -> None:
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO usage_events (
                        kind, key_id, job_id, model, status, started_at, ended_at, gpu_seconds
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (kind, key_id, job_id, model, status, started_at, ended_at, gpu_seconds),
                )

    def get_usage_summary(self) -> dict[str, Any]:
        with self._lock:
            conn = self._get_conn()
            total_row = conn.execute(
                "SELECT COALESCE(SUM(gpu_seconds), 0) AS total_seconds, COUNT(*) AS event_count FROM usage_events"
            ).fetchone()
            by_kind_rows = conn.execute(
                """
                SELECT kind, COALESCE(SUM(gpu_seconds), 0) AS gpu_seconds, COUNT(*) AS count
                FROM usage_events GROUP BY kind
                """
            ).fetchall()
            job_counts_rows = conn.execute(
                "SELECT status, COUNT(*) AS count FROM jobs GROUP BY status"
            ).fetchall()
            return {
                "total_gpu_seconds": int(total_row["total_seconds"]) if total_row else 0,
                "total_usage_events": int(total_row["event_count"]) if total_row else 0,
                "by_kind": {
                    r["kind"]: {"gpu_seconds": int(r["gpu_seconds"]), "count": int(r["count"])}
                    for r in by_kind_rows
                },
                "jobs_by_status": {r["status"]: int(r["count"]) for r in job_counts_rows},
            }

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, value),
                )

    def get_next_quota_reset_at(self, interval_days: int) -> str | None:
        if interval_days <= 0:
            return None
        last_dt = parse_iso(self.get_meta("last_quota_reset_at"))
        if last_dt is None:
            return None
        return utc_now_iso(last_dt + timedelta(days=interval_days))

    def get_quota_reset_status(
        self,
        *,
        interval_days: int,
        is_busy: bool = False,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        last_str = self.get_meta("last_quota_reset_at")
        if interval_days <= 0:
            return {
                "last_quota_reset_at": last_str,
                "next_quota_reset_at": None,
                "interval_days": interval_days,
                "pending": False,
            }
        last_dt = parse_iso(last_str)
        if last_dt is None:
            return {
                "last_quota_reset_at": None,
                "next_quota_reset_at": None,
                "interval_days": interval_days,
                "pending": False,
            }
        next_dt = last_dt + timedelta(days=interval_days)
        current_dt = _normalize_utc(now)
        return {
            "last_quota_reset_at": last_str,
            "next_quota_reset_at": utc_now_iso(next_dt),
            "interval_days": interval_days,
            "pending": bool(current_dt >= next_dt and is_busy),
        }

    def try_auto_reset_quotas(
        self,
        *,
        interval_days: int,
        is_busy_fn: Callable[[], bool],
        now: datetime | None = None,
    ) -> QuotaResetResult:
        with self._lock:
            conn = self._get_conn()
            last_str = self.get_meta("last_quota_reset_at")
            if interval_days <= 0:
                return QuotaResetResult(
                    reset_performed=False,
                    pending=False,
                    last_quota_reset_at=last_str,
                    next_quota_reset_at=None,
                    interval_days=interval_days,
                    reset_keys_count=0,
                )

            current_dt = _normalize_utc(now)
            current_iso = utc_now_iso(current_dt)
            if last_str is None:
                with conn:
                    conn.execute(
                        "INSERT OR IGNORE INTO meta (key, value) VALUES ('last_quota_reset_at', ?)",
                        (current_iso,),
                    )
                last_str = self.get_meta("last_quota_reset_at")
                last_dt = parse_iso(last_str)
                next_iso = utc_now_iso(last_dt + timedelta(days=interval_days)) if last_dt else None
                return QuotaResetResult(
                    reset_performed=False,
                    pending=False,
                    last_quota_reset_at=last_str,
                    next_quota_reset_at=next_iso,
                    interval_days=interval_days,
                    reset_keys_count=0,
                )

            last_dt = parse_iso(last_str)
            assert last_dt is not None
            next_dt = last_dt + timedelta(days=interval_days)
            next_iso = utc_now_iso(next_dt)
            if current_dt < next_dt:
                return QuotaResetResult(
                    reset_performed=False,
                    pending=False,
                    last_quota_reset_at=last_str,
                    next_quota_reset_at=next_iso,
                    interval_days=interval_days,
                    reset_keys_count=0,
                )

            if is_busy_fn():
                return QuotaResetResult(
                    reset_performed=False,
                    pending=True,
                    last_quota_reset_at=last_str,
                    next_quota_reset_at=next_iso,
                    interval_days=interval_days,
                    reset_keys_count=0,
                )

            with conn:
                cur = conn.execute("UPDATE api_keys SET gpu_seconds_used = 0 WHERE gpu_seconds_used != 0")
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('last_quota_reset_at', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (current_iso,),
                )
                affected = cur.rowcount

            new_next_iso = utc_now_iso(current_dt + timedelta(days=interval_days))
            return QuotaResetResult(
                reset_performed=True,
                pending=False,
                last_quota_reset_at=current_iso,
                next_quota_reset_at=new_next_iso,
                interval_days=interval_days,
                reset_keys_count=affected,
            )

    def create_container(
        self,
        *,
        name: str,
        key_id: str,
        owner_id: str | None,
        image: str,
        command: list[str],
        args: list[str],
        working_dir: str | None,
        env: dict[str, str],
        volumes: list[dict[str, Any]],
        ports: list[dict[str, Any]] | None = None,
        cpu_cores: float,
        memory_mib: int,
        gpu_mode: str,
        vram_budget_mib: int | None,
        pids_limit: int,
        shm_size_mib: int,
        max_runtime_seconds: int,
        profile: str = "test",
        persistent: bool = False,
        auto_sleep_seconds: int = 600,
        destroy_after_seconds: int = 3600,
        now: datetime | None = None,
    ) -> ContainerRecord:
        container_id = f"ct_{uuid.uuid4().hex[:16]}"
        container_name = f"gpugw-ct-{container_id}"
        now_iso = utc_now_iso(now)
        with self._lock:
            conn = self._get_conn()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO containers (
                            id, name, key_id, owner_id, image, command, args, working_dir,
                            env, volumes, ports_json, assigned_ports_json, cpu_cores, memory_mib, gpu_mode, vram_budget_mib,
                            pids_limit, shm_size_mib, max_runtime_seconds,
                            effective_max_runtime_seconds, desired_state, actual_state,
                            container_name, created_at, updated_at, started_at, stopped_at,
                            last_error_code, last_error_message, last_exit_code,
                            profile, persistent, auto_sleep_seconds, destroy_after_seconds,
                            last_active_at, last_stop_reason
                        ) VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', ?, ?, ?, ?, ?, ?, ?,
                            NULL, 'stopped', 'stopped', ?, ?, ?, NULL, NULL, NULL, NULL, NULL,
                            ?, ?, ?, ?, NULL, NULL
                        )
                        """,
                        (
                            container_id,
                            name,
                            key_id,
                            owner_id,
                            image,
                            json.dumps(command, ensure_ascii=False),
                            json.dumps(args, ensure_ascii=False),
                            working_dir,
                            json.dumps(env, ensure_ascii=False),
                            json.dumps(volumes, ensure_ascii=False),
                            json.dumps(ports or [], ensure_ascii=False),
                            float(cpu_cores),
                            int(memory_mib),
                            gpu_mode,
                            vram_budget_mib,
                            int(pids_limit),
                            int(shm_size_mib),
                            int(max_runtime_seconds),
                            container_name,
                            now_iso,
                            now_iso,
                            profile,
                            1 if persistent else 0,
                            int(auto_sleep_seconds),
                            int(destroy_after_seconds),
                        ),
                    )
            except sqlite3.IntegrityError as exc:
                raise GatewayError(409, "container_name_exists", f"容器名称已存在: {name}") from exc
            row = conn.execute("SELECT * FROM containers WHERE id = ?", (container_id,)).fetchone()
            assert row is not None
            return _row_to_container(row)

    def get_container(self, container_id: str) -> ContainerRecord | None:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute("SELECT * FROM containers WHERE id = ?", (container_id,)).fetchone()
            return _row_to_container(row) if row else None

    def list_containers(
        self,
        *,
        key_id: str | None = None,
        owner_id: str | None = None,
        actual_state: str | None = None,
        include_destroyed: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[ContainerRecord], int]:
        where: list[str] = []
        params: list[Any] = []
        if key_id is not None:
            where.append("key_id = ?")
            params.append(key_id)
        if owner_id is not None:
            where.append("key_id IN (SELECT id FROM api_keys WHERE owner_id = ?)")
            params.append(owner_id)
        if actual_state is not None:
            where.append("actual_state = ?")
            params.append(actual_state)
        elif not include_destroyed:
            where.append("actual_state != 'destroyed'")
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""

        with self._lock:
            conn = self._get_conn()
            total_row = conn.execute(f"SELECT COUNT(*) AS cnt FROM containers {where_sql}", params).fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = conn.execute(
                f"SELECT * FROM containers {where_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            return [_row_to_container(r) for r in rows], total

    def list_all_non_destroyed_containers(self) -> list[ContainerRecord]:
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT * FROM containers WHERE actual_state != 'destroyed' ORDER BY created_at ASC"
            ).fetchall()
            return [_row_to_container(r) for r in rows]

    def get_container_resource_usage(self, *, key_id: str | None = None) -> tuple[float, int, int]:
        placeholders = ", ".join("?" for _ in CONTAINER_ACTIVE_RESOURCE_STATES)
        params: list[Any] = list(CONTAINER_ACTIVE_RESOURCE_STATES)
        where = f"actual_state IN ({placeholders})"
        if key_id is not None:
            where += " AND key_id = ?"
            params.append(key_id)
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                f"""
                SELECT
                    COALESCE(SUM(cpu_cores), 0.0) AS sum_cpu,
                    COALESCE(SUM(memory_mib), 0) AS sum_mem,
                    COUNT(*) AS cnt
                FROM containers
                WHERE {where}
                """,
                params,
            ).fetchone()
            assert row is not None
            return float(row["sum_cpu"]), int(row["sum_mem"]), int(row["cnt"])

    def get_container_quota_usage(self, key_id: str) -> dict[str, Any]:
        active = list(CONTAINER_ACTIVE_RESOURCE_STATES)
        placeholders = ", ".join("?" for _ in active)
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                f"""
                SELECT
                    SUM(CASE WHEN actual_state != 'destroyed' THEN 1 ELSE 0 END) AS total_cnt,
                    SUM(CASE WHEN actual_state IN ({placeholders}) THEN 1 ELSE 0 END) AS running_cnt,
                    COALESCE(SUM(CASE WHEN actual_state IN ({placeholders}) THEN cpu_cores ELSE 0 END), 0.0) AS active_cpu,
                    COALESCE(SUM(CASE WHEN actual_state IN ({placeholders}) THEN memory_mib ELSE 0 END), 0) AS active_mem
                FROM containers
                WHERE key_id = ?
                """,
                [*active, *active, *active, key_id],
            ).fetchone()
            assert row is not None
            return {
                "total_containers": int(row["total_cnt"] or 0),
                "running_containers": int(row["running_cnt"] or 0),
                "active_cpu_cores": float(row["active_cpu"] or 0.0),
                "active_memory_mib": int(row["active_mem"] or 0),
            }

    def update_container_spec(
        self,
        container_id: str,
        *,
        name: str | None = None,
        image: str | None = None,
        command: list[str] | None = None,
        args: list[str] | None = None,
        working_dir: Any = _UNSET,
        env: dict[str, str] | None = None,
        volumes: list[dict[str, Any]] | None = None,
        ports: list[dict[str, Any]] | None = None,
        cpu_cores: float | None = None,
        memory_mib: int | None = None,
        gpu_mode: str | None = None,
        vram_budget_mib: Any = _UNSET,
        pids_limit: int | None = None,
        shm_size_mib: int | None = None,
        max_runtime_seconds: int | None = None,
        profile: str | None = None,
        persistent: bool | None = None,
        auto_sleep_seconds: int | None = None,
        destroy_after_seconds: int | None = None,
        now: datetime | None = None,
    ) -> ContainerRecord | None:
        with self._lock:
            conn = self._get_conn()
            existing = self.get_container(container_id)
            if existing is None:
                return None

            sets: list[str] = []
            params: list[Any] = []
            if name is not None:
                sets.append("name = ?")
                params.append(name)
            if image is not None:
                sets.append("image = ?")
                params.append(image)
            if command is not None:
                sets.append("command = ?")
                params.append(json.dumps(command, ensure_ascii=False))
            if args is not None:
                sets.append("args = ?")
                params.append(json.dumps(args, ensure_ascii=False))
            if working_dir is not _UNSET:
                sets.append("working_dir = ?")
                params.append(working_dir)
            if env is not None:
                sets.append("env = ?")
                params.append(json.dumps(env, ensure_ascii=False))
            if volumes is not None:
                sets.append("volumes = ?")
                params.append(json.dumps(volumes, ensure_ascii=False))
            if ports is not None:
                sets.append("ports_json = ?")
                params.append(json.dumps(ports, ensure_ascii=False))
            if cpu_cores is not None:
                sets.append("cpu_cores = ?")
                params.append(float(cpu_cores))
            if memory_mib is not None:
                sets.append("memory_mib = ?")
                params.append(int(memory_mib))
            if gpu_mode is not None:
                sets.append("gpu_mode = ?")
                params.append(gpu_mode)
            if vram_budget_mib is not _UNSET:
                sets.append("vram_budget_mib = ?")
                params.append(vram_budget_mib)
            if pids_limit is not None:
                sets.append("pids_limit = ?")
                params.append(int(pids_limit))
            if shm_size_mib is not None:
                sets.append("shm_size_mib = ?")
                params.append(int(shm_size_mib))
            if max_runtime_seconds is not None:
                sets.append("max_runtime_seconds = ?")
                params.append(int(max_runtime_seconds))
            if profile is not None:
                sets.append("profile = ?")
                params.append(profile)
            if persistent is not None:
                sets.append("persistent = ?")
                params.append(1 if persistent else 0)
            if auto_sleep_seconds is not None:
                sets.append("auto_sleep_seconds = ?")
                params.append(int(auto_sleep_seconds))
            if destroy_after_seconds is not None:
                sets.append("destroy_after_seconds = ?")
                params.append(int(destroy_after_seconds))

            if sets:
                sets.append("updated_at = ?")
                params.append(utc_now_iso(now))
                params.append(container_id)
                try:
                    with conn:
                        conn.execute(f"UPDATE containers SET {', '.join(sets)} WHERE id = ?", params)
                except sqlite3.IntegrityError as exc:
                    raise GatewayError(409, "container_name_exists", f"容器名称已存在: {name}") from exc
            return self.get_container(container_id)

    def update_container_state(
        self,
        container_id: str,
        *,
        desired_state: str | None = None,
        actual_state: str | None = None,
        effective_max_runtime_seconds: Any = _UNSET,
        started_at: Any = _UNSET,
        stopped_at: Any = _UNSET,
        last_error_code: Any = _UNSET,
        last_error_message: Any = _UNSET,
        last_exit_code: Any = _UNSET,
        assigned_ports: Any = _UNSET,
        last_active_at: Any = _UNSET,
        last_stop_reason: Any = _UNSET,
        now: datetime | None = None,
    ) -> ContainerRecord | None:
        with self._lock:
            conn = self._get_conn()
            sets: list[str] = []
            params: list[Any] = []
            if desired_state is not None:
                sets.append("desired_state = ?")
                params.append(desired_state)
            if actual_state is not None:
                sets.append("actual_state = ?")
                params.append(actual_state)
            if effective_max_runtime_seconds is not _UNSET:
                sets.append("effective_max_runtime_seconds = ?")
                params.append(effective_max_runtime_seconds)
            if started_at is not _UNSET:
                sets.append("started_at = ?")
                params.append(started_at)
            if stopped_at is not _UNSET:
                sets.append("stopped_at = ?")
                params.append(stopped_at)
            if last_error_code is not _UNSET:
                sets.append("last_error_code = ?")
                params.append(last_error_code)
            if last_error_message is not _UNSET:
                sets.append("last_error_message = ?")
                params.append(last_error_message)
            if last_exit_code is not _UNSET:
                sets.append("last_exit_code = ?")
                params.append(last_exit_code)
            if assigned_ports is not _UNSET:
                sets.append("assigned_ports_json = ?")
                params.append(json.dumps(assigned_ports or [], ensure_ascii=False))
            if last_active_at is not _UNSET:
                sets.append("last_active_at = ?")
                params.append(last_active_at)
            if last_stop_reason is not _UNSET:
                sets.append("last_stop_reason = ?")
                params.append(last_stop_reason)
            if sets:
                sets.append("updated_at = ?")
                params.append(utc_now_iso(now))
                params.append(container_id)
                with conn:
                    conn.execute(f"UPDATE containers SET {', '.join(sets)} WHERE id = ?", params)
            return self.get_container(container_id)

    def record_audit_event(
        self,
        *,
        actor_type: str,
        actor_id: str,
        action: str,
        target_type: str,
        target_id: str,
        result: str,
        detail: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> AuditEventRecord:
        now_iso = utc_now_iso(now)
        detail_json = json.dumps(detail or {}, ensure_ascii=False)
        with self._lock:
            conn = self._get_conn()
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO audit_events (
                        actor_type, actor_id, action, target_type, target_id, result, detail, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (actor_type, actor_id, action, target_type, target_id, result, detail_json, now_iso),
                )
                row_id = cur.lastrowid
            row = conn.execute("SELECT * FROM audit_events WHERE id = ?", (row_id,)).fetchone()
            assert row is not None
            return _row_to_audit(row)

    def list_audit_events(
        self,
        *,
        target_type: str | None = None,
        target_id: str | None = None,
        action: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[AuditEventRecord], int]:
        where: list[str] = []
        params: list[Any] = []
        if target_type is not None:
            where.append("target_type = ?")
            params.append(target_type)
        if target_id is not None:
            where.append("target_id = ?")
            params.append(target_id)
        if action is not None:
            where.append("action = ?")
            params.append(action)
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""

        with self._lock:
            conn = self._get_conn()
            total_row = conn.execute(f"SELECT COUNT(*) AS cnt FROM audit_events {where_sql}", params).fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = conn.execute(
                f"SELECT * FROM audit_events {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            return [_row_to_audit(r) for r in rows], total

    def list_destroyed_containers(self) -> list[ContainerRecord]:
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT * FROM containers WHERE actual_state = 'destroyed' ORDER BY updated_at ASC"
            ).fetchall()
            return [_row_to_container(r) for r in rows]

    def begin_idempotency(
        self,
        *,
        key_id: str,
        idempotency_key: str,
        method: str,
        path: str,
        request_hash: str,
        ttl_seconds: int,
        now: datetime | None = None,
    ) -> tuple[str, tuple[int, dict[str, Any]] | None]:
        cur_dt = _normalize_utc(now)
        now_iso = utc_now_iso(cur_dt)
        expires_iso = (
            utc_now_iso(cur_dt + timedelta(seconds=ttl_seconds)) if ttl_seconds > 0 else None
        )
        with self._lock:
            conn = self._get_conn()
            with conn:
                row = conn.execute(
                    "SELECT * FROM idempotency_keys WHERE key_id = ? AND idempotency_key = ?",
                    (key_id, idempotency_key),
                ).fetchone()
                if row is not None:
                    exp_dt = parse_iso(row["expires_at"])
                    if exp_dt is not None and exp_dt <= cur_dt:
                        conn.execute("DELETE FROM idempotency_keys WHERE id = ?", (row["id"],))
                    else:
                        if row["request_hash"] != request_hash:
                            return "conflict", None
                        if row["state"] == "pending":
                            return "in_progress", None
                        if row["state"] == "completed":
                            payload = json.loads(row["response_json"]) if row["response_json"] else {}
                            return "replay", (int(row["status_code"] or 200), payload)

                conn.execute(
                    """
                    INSERT INTO idempotency_keys (
                        key_id, idempotency_key, method, path, request_hash,
                        state, status_code, response_json, created_at, updated_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, 'pending', NULL, NULL, ?, ?, ?)
                    """,
                    (key_id, idempotency_key, method, path, request_hash, now_iso, now_iso, expires_iso),
                )
                return "acquired", None

    def complete_idempotency(
        self,
        *,
        key_id: str,
        idempotency_key: str,
        status_code: int,
        response_payload: dict[str, Any],
        ttl_seconds: int,
        now: datetime | None = None,
    ) -> None:
        cur_dt = _normalize_utc(now)
        now_iso = utc_now_iso(cur_dt)
        expires_iso = (
            utc_now_iso(cur_dt + timedelta(seconds=ttl_seconds)) if ttl_seconds > 0 else None
        )
        resp_json = json.dumps(response_payload, ensure_ascii=False)
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    UPDATE idempotency_keys
                    SET state = 'completed',
                        status_code = ?,
                        response_json = ?,
                        updated_at = ?,
                        expires_at = ?
                    WHERE key_id = ? AND idempotency_key = ?
                    """,
                    (status_code, resp_json, now_iso, expires_iso, key_id, idempotency_key),
                )

    def abort_idempotency(
        self,
        *,
        key_id: str,
        idempotency_key: str,
        request_hash: str,
    ) -> None:
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    DELETE FROM idempotency_keys
                    WHERE key_id = ? AND idempotency_key = ? AND state = 'pending' AND request_hash = ?
                    """,
                    (key_id, idempotency_key, request_hash),
                )

    def cleanup_expired_idempotency_keys(self, *, now: datetime | None = None) -> int:
        cur_dt = _normalize_utc(now)
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT id, expires_at FROM idempotency_keys WHERE expires_at IS NOT NULL"
            ).fetchall()
            expired_ids = [
                int(r["id"])
                for r in rows
                if (exp_dt := parse_iso(r["expires_at"])) is not None and exp_dt <= cur_dt
            ]
            if not expired_ids:
                return 0
            placeholders = ", ".join("?" for _ in expired_ids)
            with conn:
                cur = conn.execute(f"DELETE FROM idempotency_keys WHERE id IN ({placeholders})", expired_ids)
                return cur.rowcount

    def create_training_job(
        self,
        *,
        job_id: str,
        kind: str,
        runtime: str,
        spec: dict[str, Any],
        settings: dict[str, Any],
        lineage: dict[str, Any] | None = None,
    ) -> TrainingJobRecord:
        now = utc_now_iso()
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO training_jobs (
                        job_id, kind, runtime, spec_json, settings_json, lineage_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        kind,
                        runtime,
                        json.dumps(spec, ensure_ascii=False),
                        json.dumps(settings, ensure_ascii=False),
                        json.dumps(lineage or {}, ensure_ascii=False),
                        now,
                    ),
                )
            rec = self.get_training_job(job_id)
            assert rec is not None
            return rec

    def get_training_job(self, job_id: str) -> TrainingJobRecord | None:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute("SELECT * FROM training_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            return TrainingJobRecord(
                job_id=row["job_id"],
                kind=row["kind"],
                runtime=row["runtime"],
                spec=json.loads(row["spec_json"]),
                settings=json.loads(row["settings_json"]),
                lineage=json.loads(row["lineage_json"]),
                created_at=row["created_at"],
            )

    def register_training_asset(
        self,
        *,
        kind: str,
        name: str,
        path: str,
        size_bytes: int,
        sha256: str,
        metadata: dict[str, Any],
    ) -> TrainingAssetRecord:
        asset_id = f"{kind}_{name}"
        now = utc_now_iso()
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO training_assets (
                        id, kind, name, path, size_bytes, sha256, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(kind, name) DO UPDATE SET
                        path = excluded.path,
                        size_bytes = excluded.size_bytes,
                        sha256 = excluded.sha256,
                        metadata_json = excluded.metadata_json,
                        created_at = excluded.created_at
                    """,
                    (
                        asset_id,
                        kind,
                        name,
                        path,
                        int(size_bytes),
                        sha256,
                        json.dumps(metadata, ensure_ascii=False),
                        now,
                    ),
                )
            row = conn.execute(
                "SELECT * FROM training_assets WHERE kind = ? AND name = ?", (kind, name)
            ).fetchone()
            assert row is not None
            return self._row_to_training_asset(row)

    def get_training_asset(self, kind: str, name: str) -> TrainingAssetRecord | None:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT * FROM training_assets WHERE kind = ? AND name = ?", (kind, name)
            ).fetchone()
            return self._row_to_training_asset(row) if row else None

    def list_training_assets(self, *, kind: str | None = None) -> list[TrainingAssetRecord]:
        with self._lock:
            conn = self._get_conn()
            if kind is None:
                rows = conn.execute(
                    "SELECT * FROM training_assets ORDER BY kind ASC, name ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM training_assets WHERE kind = ? ORDER BY name ASC", (kind,)
                ).fetchall()
            return [self._row_to_training_asset(row) for row in rows]

    @staticmethod
    def _row_to_training_asset(row: sqlite3.Row) -> TrainingAssetRecord:
        return TrainingAssetRecord(
            id=row["id"],
            kind=row["kind"],
            name=row["name"],
            path=row["path"],
            size_bytes=row["size_bytes"],
            sha256=row["sha256"],
            metadata=json.loads(row["metadata_json"]),
            created_at=row["created_at"],
        )

    def create_training_script(
        self,
        *,
        script_id: str,
        key_id: str,
        name: str,
        description: str,
        entrypoint: str,
        source_filename: str,
        size_bytes: int,
        upload_bytes: int,
        sha256: str,
        metadata: dict[str, Any],
    ) -> TrainingScriptRecord:
        now = utc_now_iso()
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO training_scripts (
                        id, key_id, name, description, entrypoint, source_filename,
                        size_bytes, upload_bytes, sha256, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        script_id,
                        key_id,
                        name,
                        description,
                        entrypoint,
                        source_filename,
                        int(size_bytes),
                        int(upload_bytes),
                        sha256,
                        json.dumps(metadata, ensure_ascii=False),
                        now,
                    ),
                )
            row = conn.execute("SELECT * FROM training_scripts WHERE id = ?", (script_id,)).fetchone()
            assert row is not None
            return self._row_to_training_script(row)

    def get_training_script(self, script_id: str) -> TrainingScriptRecord | None:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute("SELECT * FROM training_scripts WHERE id = ?", (script_id,)).fetchone()
            return self._row_to_training_script(row) if row else None

    def list_training_scripts(self, *, key_id: str | None = None) -> list[TrainingScriptRecord]:
        with self._lock:
            conn = self._get_conn()
            if key_id is None:
                rows = conn.execute(
                    "SELECT * FROM training_scripts ORDER BY created_at DESC, id ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM training_scripts WHERE key_id = ? ORDER BY created_at DESC, id ASC",
                    (key_id,),
                ).fetchall()
            return [self._row_to_training_script(row) for row in rows]

    def delete_training_script(self, script_id: str) -> bool:
        with self._lock:
            conn = self._get_conn()
            with conn:
                cur = conn.execute("DELETE FROM training_scripts WHERE id = ?", (script_id,))
            return cur.rowcount > 0

    @staticmethod
    def _row_to_training_script(row: sqlite3.Row) -> TrainingScriptRecord:
        return TrainingScriptRecord(
            id=row["id"],
            key_id=row["key_id"],
            name=row["name"],
            description=row["description"],
            entrypoint=row["entrypoint"],
            source_filename=row["source_filename"],
            size_bytes=row["size_bytes"],
            upload_bytes=row["upload_bytes"],
            sha256=row["sha256"],
            metadata=json.loads(row["metadata_json"]),
            created_at=row["created_at"],
        )

    def register_training_checkpoint(
        self,
        *,
        job_id: str,
        key_id: str,
        kind: str,
        filename: str,
        step_or_epoch: int,
        sha256: str,
        size_bytes: int,
        schema_version: int = 1,
    ) -> TrainingCheckpointRecord:
        now = utc_now_iso()
        with self._lock:
            conn = self._get_conn()
            with conn:
                existing = conn.execute(
                    "SELECT id FROM training_checkpoints WHERE job_id = ? AND filename = ?",
                    (job_id, filename),
                ).fetchone()
                if existing is not None:
                    ckpt_id = existing["id"]
                    conn.execute(
                        """
                        UPDATE training_checkpoints
                        SET step_or_epoch = ?, sha256 = ?, size_bytes = ?, schema_version = ?, created_at = ?
                        WHERE id = ?
                        """,
                        (int(step_or_epoch), sha256, int(size_bytes), int(schema_version), now, ckpt_id),
                    )
                else:
                    ckpt_id = f"tckpt_{uuid.uuid4().hex[:16]}"
                    conn.execute(
                        """
                        INSERT INTO training_checkpoints (
                            id, job_id, key_id, kind, filename, step_or_epoch,
                            sha256, size_bytes, schema_version, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ckpt_id,
                            job_id,
                            key_id,
                            kind,
                            filename,
                            int(step_or_epoch),
                            sha256,
                            int(size_bytes),
                            int(schema_version),
                            now,
                        ),
                    )
            row = conn.execute(
                "SELECT * FROM training_checkpoints WHERE id = ?", (ckpt_id,)
            ).fetchone()
            assert row is not None
            return self._row_to_training_checkpoint(row)

    def get_training_checkpoint(self, checkpoint_id: str) -> TrainingCheckpointRecord | None:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT * FROM training_checkpoints WHERE id = ?", (checkpoint_id,)
            ).fetchone()
            return self._row_to_training_checkpoint(row) if row else None

    def list_training_checkpoints(self, job_id: str) -> list[TrainingCheckpointRecord]:
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT * FROM training_checkpoints WHERE job_id = ? ORDER BY step_or_epoch ASC, id ASC",
                (job_id,),
            ).fetchall()
            return [self._row_to_training_checkpoint(row) for row in rows]

    @staticmethod
    def _row_to_training_checkpoint(row: sqlite3.Row) -> TrainingCheckpointRecord:
        return TrainingCheckpointRecord(
            id=row["id"],
            job_id=row["job_id"],
            key_id=row["key_id"],
            kind=row["kind"],
            filename=row["filename"],
            step_or_epoch=row["step_or_epoch"],
            sha256=row["sha256"],
            size_bytes=row["size_bytes"],
            schema_version=row["schema_version"],
            created_at=row["created_at"],
        )
