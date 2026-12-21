from __future__ import annotations

import asyncio
import os
import sys
import time
import textwrap
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from app.backends import llama_assoc as llama_assoc_module
from app.config import LlamaAssocModel, Settings, load_settings
from app.db import Database
from app.main import create_app
from tests.conftest import make_key

_ENDPOINT = "/v1/llama-assoc/infer"

_FAKE_SERVER = textwrap.dedent(
    r"""
    import json
    import os
    import subprocess
    import sys
    import time

    STATE_PATH = __STATE_PATH__

    def record():
        with open(STATE_PATH, "a", encoding="utf-8") as fh:
            fh.write(f"{os.getpid()} {child.pid}\n")
            fh.flush()

    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"]
    )
    record()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except Exception:
            sys.stdout.write('{"error":"invalid request JSON"}\n')
            sys.stdout.flush()
            continue
        if request == {"ping": True}:
            sys.stdout.write('{"pong":true}\n')
            sys.stdout.flush()
            continue
        ids = request.get("ids", [])
        if 111 in ids:
            time.sleep(3)
        if 222 in ids:
            os._exit(3)
        if 333 in ids:
            sys.stdout.write("not json\n")
            sys.stdout.flush()
            continue
        if 444 in ids:
            sys.stdout.write(json.dumps({"junk": "x" * 100000}) + "\n")
            sys.stdout.flush()
            continue
        if 555 in ids:
            sys.stdout.write(
                json.dumps(
                    {"error": {"code": "invalid_request", "message": "invalid token ID"}},
                    separators=(",", ":"),
                )
                + "\n"
            )
            sys.stdout.flush()
            continue
        if 666 in ids:
            sys.stdout.write('{"error":"decode failed"}\n')
            sys.stdout.flush()
            continue
        if 777 in ids:
            sys.stdout.write("[" * 1500 + "]" * 1500 + "\n")
            sys.stdout.flush()
            continue
        if 888 in ids:
            sys.stdout.write(
                json.dumps(
                    {
                        "ids": ids,
                        "generated": [42],
                        "trace": [],
                        "path": [],
                        "stopped": True,
                        "timings": {"window_ms": 1.5},
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
            sys.stdout.flush()
            continue
        count = request.get("generate", 2)
        response = {
            "ids": ids,
            "generated": [42] * count,
            "trace": [],
            "path": [],
        }
        sys.stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
        sys.stdout.flush()

    try:
        child.terminate()
        child.wait(timeout=2)
    except Exception:
        pass
"""
)


def _make_fake_server(tmp_path: Path) -> tuple[Path, Path]:
    state_path = tmp_path / "fake-server-state.txt"
    script_path = tmp_path / "fake-llama-assoc.py"
    script_path.write_text(
        f"#!{sys.executable}\n" + _FAKE_SERVER.replace("__STATE_PATH__", repr(str(state_path))),
        encoding="utf-8",
    )
    script_path.chmod(0o755)
    return script_path, state_path


def _enabled_settings(settings: Settings, tmp_path: Path) -> tuple[Settings, Path]:
    binary, state_path = _make_fake_server(tmp_path)
    backbone = tmp_path / "backbone.gguf"
    backbone.write_bytes(b"fake-backbone")
    sidecar = tmp_path / "association.gguf"
    sidecar.write_bytes(b"fake-sidecar")
    cfg = replace(
        settings,
        llama_assoc_enabled=True,
        llama_assoc_binary=binary,
        llama_assoc_backbone=backbone,
        llama_assoc_sidecar=str(sidecar),
        llama_assoc_threads=2,
        llama_assoc_max_body_bytes=1024,
        llama_assoc_max_prompt_tokens=8,
        llama_assoc_max_generate_tokens=4,
        llama_assoc_max_total_tokens=10,
        llama_assoc_max_response_bytes=4096,
    )
    return cfg, state_path


def _spawn_lines(state_path: Path) -> list[tuple[int, int]]:
    if not state_path.is_file():
        return []
    result: list[tuple[int, int]] = []
    for line in state_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parent, child = line.split()
        result.append((int(parent), int(child)))
    return result


def _pid_gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        state = stat.rsplit(")", 1)[1].split()[0]
        return state == "Z"
    except OSError:
        return True


async def _wait_pid_gone(pid: int, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _pid_gone(pid):
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"pid {pid} still alive")


def test_llama_assoc_disabled_by_default(settings: Settings) -> None:
    assert settings.llama_assoc_enabled is False
    app = create_app(settings)

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            _, token = make_key(db, scopes=["ollama"])
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                response = await client.post(
                    _ENDPOINT,
                    headers={"Authorization": f"Bearer {token}"},
                    json={"ids": [1, 2], "generate": 1},
                )
                assert response.status_code == 503
                assert response.json()["error"]["code"] == "llama_assoc_disabled"
                assert app.state.arbiter.current_lease is None

    asyncio.run(_run())


def test_llama_assoc_auth_scope_and_input_validation(settings: Settings, tmp_path: Path) -> None:
    cfg, state_path = _enabled_settings(settings, tmp_path)
    app = create_app(cfg)

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            rec, token = make_key(db, scopes=["ollama"])
            _, limited_token = make_key(db, scopes=["blender"])
            headers = {"Authorization": f"Bearer {token}"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                missing = await client.post(_ENDPOINT, json={"ids": [1]})
                assert missing.status_code == 401
                assert missing.json()["error"]["code"] == "unauthorized"

                wrong_scope = await client.post(
                    _ENDPOINT,
                    headers={"Authorization": f"Bearer {limited_token}"},
                    json={"ids": [1]},
                )
                assert wrong_scope.status_code == 403
                assert wrong_scope.json()["error"]["code"] == "insufficient_scope"

                bad_bodies = [
                    b"{",
                    b"[]",
                    b'{"prompt":"hello"}',
                    b'{"ids":[1],"prompt":"hello"}',
                    b'{"ids":[1],"text":"hello"}',
                    b'{"ids":[1],"stream":true}',
                    b'{"ids":[1],"details":true}',
                    b'{"ids":[1],"logits":true}',
                    b'{"ids":[1],"force":[[0,0]]}',
                    b'{"ids":[]}',
                    b'{"ids":[true]}',
                    b'{"ids":[1.0]}',
                    b'{"ids":[-1]}',
                    b'{"ids":["1"]}',
                    b'{"ids":[1,2,3,4,5,6,7,8,9]}',
                    b'{"ids":[1],"generate":0}',
                    b'{"ids":[1],"generate":5}',
                    b'{"ids":[1],"generate":"2"}',
                    b'{"ids":[1,2,3,4,5,6,7],"generate":4}',
                    b'{"ids":[NaN]}',
                ]
                for body in bad_bodies:
                    response = await client.post(
                        _ENDPOINT,
                        headers={**headers, "Content-Type": "application/json"},
                        content=body,
                    )
                    assert response.status_code == 400, (body, response.text)
                    assert response.json()["error"]["code"] == "invalid_request"

                oversized = await client.post(
                    _ENDPOINT,
                    headers={**headers, "Content-Type": "application/json"},
                    content=b'{"ids":[1]}' + b" " * 2000,
                )
                assert oversized.status_code == 413
                assert oversized.json()["error"]["code"] == "payload_too_large"

                bad_timeout = await client.post(
                    _ENDPOINT,
                    headers={**headers, "X-Timeout-Seconds": "abc"},
                    json={"ids": [1]},
                )
                assert bad_timeout.status_code == 400
                assert bad_timeout.json()["error"]["code"] == "invalid_timeout"

                assert _spawn_lines(state_path) == []
                fresh = db.get_key_by_id(rec.id)
                assert fresh is not None
                assert fresh.gpu_seconds_used == 0
                assert app.state.arbiter.current_lease is None

    asyncio.run(_run())


def test_llama_assoc_success_reuses_persistent_process_and_bills(
    settings: Settings, tmp_path: Path
) -> None:
    cfg, state_path = _enabled_settings(settings, tmp_path)
    app = create_app(cfg)

    async def _run() -> None:
        spawned: list[tuple[int, int]] = []
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            rec, token = make_key(db, scopes=["ollama"], gpu_seconds_limit=100)
            headers = {"Authorization": f"Bearer {token}"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                first = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [1, 2], "generate": 2}
                )
                assert first.status_code == 200, first.text
                body = first.json()
                assert set(body) == {"ids", "generated", "trace", "path"}
                assert body["ids"] == [1, 2]
                assert body["generated"] == [42, 42]
                assert "text" not in body and "logits" not in body
                assert "text/event-stream" not in first.headers.get("content-type", "")
                assert "application/json" in first.headers.get("content-type", "")
                assert app.state.arbiter.current_lease is None
                assert db.get_key_by_id(rec.id).gpu_seconds_used >= 1

                second = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [3]}
                )
                assert second.status_code == 200
                assert second.json()["generated"] == [42, 42]
                lines = _spawn_lines(state_path)
                assert len(lines) == 1
                assert lines[0][0] == lines[0][0]
                assert db.get_key_by_id(rec.id).gpu_seconds_used >= 2
                assert app.state.arbiter.current_lease is None

                spawned = list(lines)
        parent_pid, child_pid = spawned[0]
        await _wait_pid_gone(parent_pid)
        await _wait_pid_gone(child_pid)

    asyncio.run(_run())


def test_llama_assoc_fifo_busy_and_queue_wait(settings: Settings, tmp_path: Path) -> None:
    cfg, state_path = _enabled_settings(settings, tmp_path)
    app = create_app(cfg)

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            rec, token = make_key(
                db,
                scopes=["ollama"],
                gpu_seconds_limit=100,
                max_call_seconds=10,
                max_queue_wait_seconds=0,
            )
            waiting_rec, waiting_token = make_key(
                db,
                scopes=["ollama"],
                gpu_seconds_limit=100,
                max_call_seconds=10,
                max_queue_wait_seconds=5,
            )
            headers = {"Authorization": f"Bearer {token}"}
            waiting_headers = {"Authorization": f"Bearer {waiting_token}"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                held = await app.state.arbiter.acquire(kind="blender", key_id=rec.id)
                try:
                    busy = await client.post(
                        _ENDPOINT, headers=headers, json={"ids": [1]}
                    )
                    assert busy.status_code == 503
                    assert busy.json()["error"]["code"] == "gpu_busy"
                    assert busy.headers["retry-after"] == "5"
                    assert _spawn_lines(state_path) == []
                finally:
                    held.release(status="succeeded", bill=False)

                held_again = await app.state.arbiter.acquire(kind="blender", key_id=rec.id)
                task = asyncio.create_task(
                    client.post(_ENDPOINT, headers=waiting_headers, json={"ids": [2]})
                )
                await asyncio.sleep(0.1)
                assert not task.done()
                assert _spawn_lines(state_path) == []
                held_again.release(status="succeeded", bill=False)
                response = await task
                assert response.status_code == 200
                assert response.json()["ids"] == [2]
                assert app.state.arbiter.current_lease is None
                assert db.get_key_by_id(waiting_rec.id).gpu_seconds_used >= 1

    asyncio.run(_run())


def test_llama_assoc_timeout_kills_process_group_and_recovers(
    settings: Settings, tmp_path: Path
) -> None:
    cfg, state_path = _enabled_settings(settings, tmp_path)
    app = create_app(cfg)

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            rec, token = make_key(
                db,
                scopes=["ollama"],
                gpu_seconds_limit=100,
                max_call_seconds=1,
            )
            headers = {"Authorization": f"Bearer {token}"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                warm = await client.post(_ENDPOINT, headers=headers, json={"ids": [1]})
                assert warm.status_code == 200
                first_parent, first_child = _spawn_lines(state_path)[0]

                timed_out = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [111]}
                )
                assert timed_out.status_code == 504
                assert timed_out.json()["error"]["code"] == "backend_timeout"
                assert app.state.arbiter.current_lease is None
                assert db.get_key_by_id(rec.id).gpu_seconds_used >= 2
                await _wait_pid_gone(first_parent)
                await _wait_pid_gone(first_child)

                recovered = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [2]}
                )
                assert recovered.status_code == 200
                lines = _spawn_lines(state_path)
                assert len(lines) == 2
                assert lines[1][0] != first_parent
                assert app.state.arbiter.current_lease is None

    asyncio.run(_run())


def test_llama_assoc_crash_protocol_errors_and_child_errors(
    settings: Settings, tmp_path: Path
) -> None:
    cfg, state_path = _enabled_settings(settings, tmp_path)
    app = create_app(cfg)

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            rec, token = make_key(
                db,
                scopes=["ollama"],
                gpu_seconds_limit=100,
                max_call_seconds=10,
            )
            headers = {"Authorization": f"Bearer {token}"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                crash_started = time.monotonic()
                crash = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [222]}
                )
                assert time.monotonic() - crash_started < 2.0
                assert crash.status_code == 502
                assert crash.json()["error"]["code"] == "backend_unavailable"
                assert app.state.arbiter.current_lease is None
                crash_parent, crash_child = _spawn_lines(state_path)[0]
                await _wait_pid_gone(crash_parent)
                await _wait_pid_gone(crash_child)

                recovered1 = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [1]}
                )
                assert recovered1.status_code == 200
                assert len(_spawn_lines(state_path)) == 2

                bad_json = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [333]}
                )
                assert bad_json.status_code == 502
                assert bad_json.json()["error"]["code"] == "backend_unavailable"
                assert app.state.arbiter.current_lease is None
                assert len(_spawn_lines(state_path)) == 2
                await _wait_pid_gone(_spawn_lines(state_path)[1][0])

                recovered2 = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [2]}
                )
                assert recovered2.status_code == 200
                assert len(_spawn_lines(state_path)) == 3

                oversized = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [444]}
                )
                assert oversized.status_code == 502
                assert oversized.json()["error"]["code"] == "backend_unavailable"
                assert app.state.arbiter.current_lease is None
                assert len(_spawn_lines(state_path)) == 3
                await _wait_pid_gone(_spawn_lines(state_path)[2][0])

                recovered3 = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [3]}
                )
                assert recovered3.status_code == 200
                assert len(_spawn_lines(state_path)) == 4
                kept_parent, kept_child = _spawn_lines(state_path)[3]

                rejected = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [555]}
                )
                assert rejected.status_code == 400
                assert rejected.json()["error"]["code"] == "invalid_request"
                assert app.state.arbiter.current_lease is None
                assert db.get_key_by_id(rec.id).gpu_seconds_used >= 4

                backend_error = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [666]}
                )
                assert backend_error.status_code == 502
                assert backend_error.json()["error"]["code"] == "backend_unavailable"
                assert app.state.arbiter.current_lease is None

                still_alive = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [4]}
                )
                assert still_alive.status_code == 200
                assert len(_spawn_lines(state_path)) == 4
                assert os.kill(kept_parent, 0) is None
                assert os.kill(kept_child, 0) is None

    asyncio.run(_run())


def test_llama_assoc_startup_failures_and_quota(settings: Settings, tmp_path: Path) -> None:
    cfg, state_path = _enabled_settings(settings, tmp_path)

    async def _exercise(config: Settings) -> None:
        app = create_app(config)
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            _, token = make_key(db, scopes=["ollama"])
            headers = {"Authorization": f"Bearer {token}"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                response = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [1]}
                )
                assert response.status_code == 503
                assert response.json()["error"]["code"] == "backend_unavailable"
                assert app.state.arbiter.current_lease is None

    async def _run() -> None:
        await _exercise(replace(cfg, llama_assoc_binary=tmp_path / "missing-bin"))
        assert _spawn_lines(state_path) == []
        await _exercise(replace(cfg, llama_assoc_backbone=tmp_path / "missing-backbone.gguf"))
        assert _spawn_lines(state_path) == []
        await _exercise(replace(cfg, llama_assoc_sidecar=str(tmp_path / "missing-sidecar.gguf")))
        assert _spawn_lines(state_path) == []

        failing = tmp_path / "failing-llama-assoc.sh"
        failing.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        failing.chmod(0o755)
        await _exercise(replace(cfg, llama_assoc_binary=failing))
        assert _spawn_lines(state_path) == []

        quota_app = create_app(cfg)
        async with quota_app.router.lifespan_context(quota_app):
            db: Database = quota_app.state.db
            _, zero_token = make_key(db, scopes=["ollama"], gpu_seconds_limit=0)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=quota_app), base_url="http://test"
            ) as client:
                response = await client.post(
                    _ENDPOINT,
                    headers={"Authorization": f"Bearer {zero_token}"},
                    json={"ids": [1]},
                )
                assert response.status_code == 402
                assert response.json()["error"]["code"] == "quota_exceeded"
                assert quota_app.state.arbiter.current_lease is None
                assert _spawn_lines(state_path) == []

    asyncio.run(_run())


def test_llama_assoc_cancellation_recycles_process(settings: Settings, tmp_path: Path) -> None:
    cfg, state_path = _enabled_settings(settings, tmp_path)
    app = create_app(cfg)

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            _, token = make_key(
                db, scopes=["ollama"], gpu_seconds_limit=100, max_call_seconds=10
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                task = asyncio.create_task(
                    client.post(
                        _ENDPOINT,
                        headers={"Authorization": f"Bearer {token}"},
                        json={"ids": [111]},
                    )
                )
                deadline = time.monotonic() + 3.0
                while not _spawn_lines(state_path) and time.monotonic() < deadline:
                    await asyncio.sleep(0.05)
                assert _spawn_lines(state_path)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert app.state.arbiter.current_lease is None
                parent_pid, child_pid = _spawn_lines(state_path)[0]
                await _wait_pid_gone(parent_pid)
                await _wait_pid_gone(child_pid)

                recovered = await client.post(
                    _ENDPOINT,
                    headers={"Authorization": f"Bearer {token}"},
                    json={"ids": [1]},
                )
                assert recovered.status_code == 200
                assert len(_spawn_lines(state_path)) == 2

    asyncio.run(_run())


def test_llama_assoc_deep_json_maps_to_client_and_protocol_errors(
    settings: Settings, tmp_path: Path
) -> None:
    cfg, state_path = _enabled_settings(settings, tmp_path)
    cfg = replace(cfg, llama_assoc_max_body_bytes=8192)
    app = create_app(cfg)

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            _, token = make_key(
                db, scopes=["ollama"], gpu_seconds_limit=100, max_call_seconds=10
            )
            headers = {"Authorization": f"Bearer {token}"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                nested = await client.post(
                    _ENDPOINT,
                    headers={**headers, "Content-Type": "application/json"},
                    content=b"[" * 1500 + b"]" * 1500,
                )
                assert nested.status_code == 400
                assert nested.json()["error"]["code"] == "invalid_request"
                assert _spawn_lines(state_path) == []
                assert app.state.arbiter.current_lease is None

                bad_response = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [777]}
                )
                assert bad_response.status_code == 502
                assert bad_response.json()["error"]["code"] == "backend_unavailable"
                assert app.state.arbiter.current_lease is None
                parent_pid, child_pid = _spawn_lines(state_path)[0]
                await _wait_pid_gone(parent_pid)
                await _wait_pid_gone(child_pid)

                recovered = await client.post(
                    _ENDPOINT, headers=headers, json={"ids": [1]}
                )
                assert recovered.status_code == 200
                assert len(_spawn_lines(state_path)) == 2

    asyncio.run(_run())


def test_llama_assoc_stop_process_is_bounded(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llama_assoc_module, "_TERM_WAIT_SECONDS", 0.02)
    monkeypatch.setattr(llama_assoc_module, "_KILL_WAIT_SECONDS", 0.02)
    monkeypatch.setattr(llama_assoc_module, "_FINAL_WAIT_SECONDS", 0.02)
    app = create_app(settings)

    class _HangingProc:
        pid = 999999999
        stdin = None
        returncode = None

        def send_signal(self, sig: int) -> None:
            pass

        def kill(self) -> None:
            pass

        async def wait(self) -> int:
            await asyncio.sleep(3600)
            return 0

    async def _run() -> None:
        backend = app.state.llama_assoc_backend
        started = time.monotonic()
        await asyncio.wait_for(
            backend._discard_process(_HangingProc()), timeout=0.5
        )
        assert time.monotonic() - started < 0.5
        assert backend._proc is None

    asyncio.run(_run())


def test_llama_assoc_invalid_config_when_disabled_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (
        "LLAMA_ASSOC_ENABLED",
        "LLAMA_ASSOC_BINARY",
        "LLAMA_ASSOC_BACKBONE",
        "LLAMA_ASSOC_SIDECAR",
        "LLAMA_ASSOC_THREADS",
        "LLAMA_ASSOC_MAX_RESIDENT_MODELS",
        "LLAMA_ASSOC_MAX_BODY_BYTES",
        "LLAMA_ASSOC_MAX_PROMPT_TOKENS",
        "LLAMA_ASSOC_MAX_GENERATE_TOKENS",
        "LLAMA_ASSOC_MAX_TOTAL_TOKENS",
        "LLAMA_ASSOC_MAX_RESPONSE_BYTES",
        "LLAMA_ASSOC_TOKENIZER",
        "LLAMA_ASSOC_MODELS",
    ):
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / "disabled.env"
    env_file.write_text(
        "\n".join(
            [
                f"GPU_GATEWAY_DATA_DIR={tmp_path / 'data'}",
                "LLAMA_ASSOC_ENABLED=false",
                "LLAMA_ASSOC_BINARY=",
                "LLAMA_ASSOC_BACKBONE=relative/backbone.gguf",
                "LLAMA_ASSOC_SIDECAR=relative/sidecar.gguf",
                "LLAMA_ASSOC_THREADS=abc",
                "LLAMA_ASSOC_MAX_RESIDENT_MODELS=bad",
                "LLAMA_ASSOC_MAX_BODY_BYTES=nope",
                "LLAMA_ASSOC_MAX_PROMPT_TOKENS=bad",
                "LLAMA_ASSOC_MAX_GENERATE_TOKENS=bad",
                "LLAMA_ASSOC_MAX_TOTAL_TOKENS=bad",
                "LLAMA_ASSOC_MAX_RESPONSE_BYTES=bad",
                "LLAMA_ASSOC_TOKENIZER=relative/tokenizer.json",
                "LLAMA_ASSOC_MODELS={not-json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = load_settings(env_file=env_file)
    assert cfg.llama_assoc_enabled is False
    assert cfg.llama_assoc_binary == Path("/usr/local/bin/llama-assoc")
    assert cfg.llama_assoc_backbone is None
    assert cfg.llama_assoc_sidecar == "-"
    assert cfg.llama_assoc_threads == 0
    assert cfg.llama_assoc_max_resident_models == 2
    assert cfg.llama_assoc_max_body_bytes == 1048576
    assert cfg.llama_assoc_tokenizer is None
    assert cfg.llama_assoc_models == {}

    enabled_file = tmp_path / "enabled.env"
    enabled_file.write_text(
        f"GPU_GATEWAY_DATA_DIR={tmp_path / 'data'}\n"
        "LLAMA_ASSOC_ENABLED=true\n"
        "LLAMA_ASSOC_BINARY=\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_settings(env_file=enabled_file)
