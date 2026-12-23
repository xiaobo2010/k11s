from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, load_settings, reset_settings_cache
from app.db import ApiKeyRecord, Database
from app.main import create_app
from app.security import generate_api_key


@pytest.fixture()
def temp_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("GPU_GATEWAY_DATA_DIR", str(data_dir))
    monkeypatch.setenv("SSO_ALLOW_UNVERIFIED_HEADERS", "true")
    monkeypatch.setenv("USE_SUDO_SYSTEMCTL", "false")
    monkeypatch.setenv("COMFYUI_POLL_INTERVAL_SECONDS", "0.02")
    monkeypatch.setenv("SERVICE_START_TIMEOUT_SECONDS", "5")
    reset_settings_cache()
    yield data_dir
    reset_settings_cache()


@pytest.fixture()
def settings(temp_data_dir: Path) -> Settings:
    return load_settings()


@pytest.fixture()
def db(settings: Settings) -> Iterator[Database]:
    database = Database(settings.db_path)
    database.init_schema()
    yield database
    database.close()


def make_key(
    db: Database,
    *,
    name: str = "test-key",
    scopes: list[str] | None = None,
    gpu_seconds_limit: int | None = 1000,
    traffic_bytes_limit: int | None = None,
    traffic_bytes_bonus: int = 0,
    max_call_seconds: int = 300,
    max_queue_wait_seconds: int = 10,
    max_upload_bytes: int = 10 * 1024 * 1024,
) -> tuple[ApiKeyRecord, str]:
    plaintext, prefix, key_hash = generate_api_key()
    rec = db.create_key(
        name=name,
        key_prefix=prefix,
        key_hash=key_hash,
        scopes=scopes or ["blender", "comfyui", "ollama"],
        gpu_seconds_limit=gpu_seconds_limit,
        traffic_bytes_limit=traffic_bytes_limit,
        traffic_bytes_bonus=traffic_bytes_bonus,
        max_call_seconds=max_call_seconds,
        max_queue_wait_seconds=max_queue_wait_seconds,
        max_upload_bytes=max_upload_bytes,
    )
    return rec, plaintext


@pytest.fixture()
def client(settings: Settings) -> Iterator[TestClient]:
    application = create_app(settings)
    with TestClient(application) as tc:
        yield tc
