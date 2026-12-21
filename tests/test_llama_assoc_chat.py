from __future__ import annotations

import asyncio
import json
import os
import sys
import textwrap
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from app.config import LlamaAssocModel, Settings, load_settings
from app.db import Database
from app.main import create_app
from tests.conftest import make_key

_CHAT = "/v1/llama-assoc/chat"
_MODELS = "/v1/llama-assoc/models"

_FAKE_SERVER = textwrap.dedent(
    r"""
    import json
    import os
    import subprocess
    import sys

    STATE_PATH = __STATE_PATH__

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    with open(STATE_PATH, "a", encoding="utf-8") as fh:
        fh.write(f"{os.getpid()} {child.pid}\n")
        fh.flush()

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
        count = request.get("generate", 2)
        if 888 in ids:
            response = {
                "ids": ids,
                "generated": [42],
                "trace": [{"accepted": True, "b": 6, "proposed": 1, "target": 7, "action_gap": 0, "slot_gap": 0}],
                "path": [[6, 1]],
                "stopped": True,
                "timings": {"window_ms": 1.5},
            }
        else:
            response = {
                "ids": ids,
                "generated": [42] * count,
                "trace": [{"accepted": True, "b": 6, "proposed": 1, "target": 7, "action_gap": 0, "slot_gap": 0}],
                "path": [[6, 1]],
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


class _FakeTokenizer:
    def __init__(self) -> None:
        self.inputs: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = False):
        self.inputs.append(text)
        if "EOS" in text:
            return SimpleNamespace(ids=[888])
        return SimpleNamespace(ids=[10, 11])

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " / ".join(f"tok{token}" for token in ids)


def _make_fake_server(tmp_path: Path) -> tuple[Path, Path]:
    state_path = tmp_path / "fake-chat-state.txt"
    script_path = tmp_path / "fake-chat-server.py"
    script_path.write_text(
        f"#!{sys.executable}\n" + _FAKE_SERVER.replace("__STATE_PATH__", repr(str(state_path))),
        encoding="utf-8",
    )
    script_path.chmod(0o755)
    return script_path, state_path


def _spawn_lines(state_path: Path) -> list[tuple[int, int]]:
    if not state_path.is_file():
        return []
    return [
        (int(parent), int(child))
        for parent, child in (
            line.split() for line in state_path.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    ]


def _chat_settings(settings: Settings, tmp_path: Path, *, two_models: bool = False):
    binary, state_path = _make_fake_server(tmp_path)
    joint_backbone = tmp_path / "joint.gguf"
    joint_backbone.write_bytes(b"joint")
    joint_sidecar = tmp_path / "assoc.gguf"
    joint_sidecar.write_bytes(b"assoc")
    models = {
        "joint": LlamaAssocModel(
            id="joint",
            backbone=joint_backbone,
            sidecar=str(joint_sidecar),
            title="Joint 1.7B",
            subtitle="关联路由",
        )
    }
    if two_models:
        dense_backbone = tmp_path / "dense.gguf"
        dense_backbone.write_bytes(b"dense")
        models["dense"] = LlamaAssocModel(
            id="dense",
            backbone=dense_backbone,
            sidecar="-",
            title="1.7B 后训练",
            subtitle="dense",
        )
    cfg = replace(
        settings,
        llama_assoc_enabled=True,
        llama_assoc_binary=binary,
        llama_assoc_backbone=joint_backbone,
        llama_assoc_sidecar=str(joint_sidecar),
        llama_assoc_threads=2,
        llama_assoc_max_body_bytes=4096,
        llama_assoc_max_prompt_tokens=64,
        llama_assoc_max_generate_tokens=8,
        llama_assoc_max_total_tokens=128,
        llama_assoc_max_response_bytes=8192,
        llama_assoc_models=models,
    )
    return cfg, state_path


def test_llama_assoc_models_config_parsing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "LLAMA_ASSOC_ENABLED",
        "LLAMA_ASSOC_BINARY",
        "LLAMA_ASSOC_BACKBONE",
        "LLAMA_ASSOC_SIDECAR",
        "LLAMA_ASSOC_TOKENIZER",
        "LLAMA_ASSOC_MODELS",
    ):
        monkeypatch.delenv(name, raising=False)
    models_json = json.dumps(
        {
            "joint": {
                "backbone": str(tmp_path / "joint.gguf"),
                "sidecar": str(tmp_path / "assoc.gguf"),
                "title": "Joint",
                "subtitle": "assoc",
            },
            "base": {"backbone": str(tmp_path / "base.gguf")},
        }
    )
    env_file = tmp_path / "chat.env"
    env_file.write_text(
        f"GPU_GATEWAY_DATA_DIR={tmp_path / 'data'}\n"
        "LLAMA_ASSOC_ENABLED=true\n"
        f"LLAMA_ASSOC_BINARY={tmp_path / 'llama-assoc'}\n"
        f"LLAMA_ASSOC_TOKENIZER={tmp_path / 'tokenizer.json'}\n"
        f"LLAMA_ASSOC_MODELS={models_json}\n",
        encoding="utf-8",
    )
    cfg = load_settings(env_file=env_file)
    assert cfg.llama_assoc_tokenizer == tmp_path / "tokenizer.json"
    assert set(cfg.llama_assoc_models) == {"joint", "base"}
    assert cfg.llama_assoc_models["joint"].sidecar == str(tmp_path / "assoc.gguf")
    assert cfg.llama_assoc_models["joint"].assoc is True
    assert cfg.llama_assoc_models["base"].sidecar == "-"
    assert cfg.llama_assoc_models["base"].assoc is False

    bad_models = tmp_path / "bad.env"
    bad_models.write_text(
        f"GPU_GATEWAY_DATA_DIR={tmp_path / 'data'}\n"
        "LLAMA_ASSOC_ENABLED=true\n"
        f"LLAMA_ASSOC_BINARY={tmp_path / 'llama-assoc'}\n"
        'LLAMA_ASSOC_MODELS={"joint":{"backbone":"relative.gguf"}}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_settings(env_file=bad_models)


def test_llama_assoc_chat_disabled_and_scope(settings: Settings, tmp_path: Path) -> None:
    async def _run() -> None:
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            _, token = make_key(db, scopes=["ollama"])
            headers = {"Authorization": f"Bearer {token}"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                models = await client.get(_MODELS, headers=headers)
                assert models.status_code == 503
                assert models.json()["error"]["code"] == "llama_assoc_disabled"
                chat = await client.post(_CHAT, headers=headers, json={"model": "joint", "prompt": "hi"})
                assert chat.status_code == 503
                assert chat.json()["error"]["code"] == "llama_assoc_disabled"

        cfg, _ = _chat_settings(settings, tmp_path)
        app = create_app(cfg)
        async with app.router.lifespan_context(app):
            db = app.state.db
            _, token = make_key(db, scopes=["ollama"])
            _, blender_token = make_key(db, scopes=["blender"])
            headers = {"Authorization": f"Bearer {token}"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                assert (await client.get(_MODELS)).status_code == 401
                assert (await client.post(_CHAT, json={"model": "joint", "prompt": "hi"})).status_code == 401
                wrong = await client.get(
                    _MODELS, headers={"Authorization": f"Bearer {blender_token}"}
                )
                assert wrong.status_code == 403
                assert wrong.json()["error"]["code"] == "insufficient_scope"
                listed = await client.get(_MODELS, headers=headers)
                assert listed.status_code == 200
                item = listed.json()["models"][0]
                assert item["id"] == "joint"
                assert item["title"] == "Joint 1.7B"
                assert item["subtitle"] == "关联路由"
                assert item["assoc"] is True
                assert item["available"] is True

    asyncio.run(_run())


def test_llama_assoc_chat_success_template_sampling_and_stop(
    settings: Settings, tmp_path: Path
) -> None:
    cfg, state_path = _chat_settings(settings, tmp_path)
    app = create_app(cfg)
    tokenizer = _FakeTokenizer()

    async def _run() -> None:
        app.state.llama_assoc_backend._tokenizer = tokenizer
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            rec, token = make_key(db, scopes=["ollama"], gpu_seconds_limit=100)
            headers = {"Authorization": f"Bearer {token}"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                first = await client.post(
                    _CHAT,
                    headers=headers,
                    json={"model": "joint", "prompt": "你好", "generate": 4},
                )
                assert first.status_code == 200, first.text
                body = first.json()
                assert set(body) == {
                    "model",
                    "text",
                    "generated",
                    "generated_tokens",
                    "stopped",
                    "elapsed_ms",
                    "window_ms",
                    "path",
                    "trace",
                }
                assert body["model"] == "joint"
                assert body["text"] == "tok42 / tok42 / tok42 / tok42"
                assert body["generated"] == [42, 42, 42, 42]
                assert body["generated_tokens"] == 4
                assert body["stopped"] is False
                assert body["path"] == [[6, 1]]
                assert body["trace"][0]["b"] == 6
                assert body["window_ms"] is None
                assert tokenizer.inputs[-1].startswith("<|im_start|>user\n你好")
                assert " thinking\n\n</think>\n\n" in tokenizer.inputs[-1]
                assert app.state.arbiter.current_lease is None
                assert db.get_key_by_id(rec.id).gpu_seconds_used >= 1

                second = await client.post(
                    _CHAT,
                    headers=headers,
                    json={
                        "model": "joint",
                        "prompt": "1+1=?\n答案：",
                        "generate": 2,
                        "format": "chat",
                        "temperature": 0,
                        "repeat_penalty": 1.0,
                    },
                )
                assert second.status_code == 200, second.text
                assert second.json()["text"] == "tok42 / tok42"
                assert tokenizer.inputs[-1] == "1+1=?\n答案："
                assert len(_spawn_lines(state_path)) == 1

                stopped = await client.post(
                    _CHAT,
                    headers=headers,
                    json={"model": "joint", "prompt": "EOS", "generate": 4, "format": "raw"},
                )
                assert stopped.status_code == 200, stopped.text
                stopped_body = stopped.json()
                assert stopped_body["generated"] == [42]
                assert stopped_body["generated_tokens"] == 1
                assert stopped_body["stopped"] is True
                assert stopped_body["window_ms"] == 1.5
                assert tokenizer.inputs[-1] == "EOS"
                assert len(_spawn_lines(state_path)) == 1

    asyncio.run(_run())


def test_llama_assoc_chat_validation_and_model_switch(
    settings: Settings, tmp_path: Path
) -> None:
    cfg, state_path = _chat_settings(settings, tmp_path, two_models=True)
    cfg = replace(cfg, llama_assoc_max_resident_models=1)
    app = create_app(cfg)
    tokenizer = _FakeTokenizer()

    async def _run() -> None:
        app.state.llama_assoc_backend._tokenizer = tokenizer
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            _, token = make_key(db, scopes=["ollama"])
            headers = {"Authorization": f"Bearer {token}"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                bad_bodies = [
                    b"{",
                    b"[]",
                    b'{"prompt":"hi"}',
                    b'{"model":"missing","prompt":"hi"}',
                    b'{"model":"joint"}',
                    b'{"model":"joint","prompt":""}',
                    b'{"model":"joint","prompt":123}',
                    b'{"model":"joint","prompt":"hi","extra":1}',
                    b'{"model":"joint","prompt":"hi","format":"xml"}',
                    b'{"model":"joint","prompt":"hi","think":"yes"}',
                    b'{"model":"joint","prompt":"hi","generate":0}',
                    b'{"model":"joint","prompt":"hi","generate":9}',
                    b'{"model":"joint","prompt":"hi","generate":true}',
                    b'{"model":"joint","prompt":"hi","temperature":-1}',
                    b'{"model":"joint","prompt":"hi","temperature":NaN}',
                    b'{"model":"joint","prompt":"hi","top_p":0}',
                    b'{"model":"joint","prompt":"hi","top_k":1.5}',
                    b'{"model":"joint","prompt":"hi","repeat_penalty":0}',
                ]
                for raw in bad_bodies:
                    response = await client.post(
                        _CHAT,
                        headers={**headers, "Content-Type": "application/json"},
                        content=raw,
                    )
                    assert response.status_code == 400, (raw, response.text)
                    code = response.json()["error"]["code"]
                    if b'"missing"' in raw:
                        assert code == "model_not_found"
                    else:
                        assert code == "invalid_request"
                assert _spawn_lines(state_path) == []
                assert app.state.arbiter.current_lease is None

                first = await client.post(
                    _CHAT,
                    headers=headers,
                    json={"model": "joint", "prompt": "hi", "generate": 1},
                )
                assert first.status_code == 200, first.text
                assert len(_spawn_lines(state_path)) == 1

                switched = await client.post(
                    _CHAT,
                    headers=headers,
                    json={"model": "dense", "prompt": "hi", "generate": 1},
                )
                assert switched.status_code == 200, switched.text
                assert switched.json()["model"] == "dense"
                lines = _spawn_lines(state_path)
                assert len(lines) == 2
                assert lines[0][0] != lines[1][0]
                parent, child = lines[0]
                deadline = asyncio.get_event_loop().time() + 3.0
                while asyncio.get_event_loop().time() < deadline:
                    try:
                        os.kill(parent, 0)
                    except ProcessLookupError:
                        break
                    await asyncio.sleep(0.05)
                else:
                    raise AssertionError("old llama-assoc process was not stopped")

    asyncio.run(_run())


def test_llama_assoc_chat_model_cache_reuses_resident_processes(
    settings: Settings, tmp_path: Path
) -> None:
    cfg, state_path = _chat_settings(settings, tmp_path, two_models=True)
    cfg = replace(cfg, llama_assoc_max_resident_models=2)
    app = create_app(cfg)
    tokenizer = _FakeTokenizer()

    async def _run() -> None:
        app.state.llama_assoc_backend._tokenizer = tokenizer
        lines: list[tuple[int, int]] = []
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            _, token = make_key(db, scopes=["ollama"])
            headers = {"Authorization": f"Bearer {token}"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                first = await client.post(
                    _CHAT, headers=headers, json={"model": "joint", "prompt": "hi", "generate": 1}
                )
                assert first.status_code == 200, first.text
                switched = await client.post(
                    _CHAT, headers=headers, json={"model": "dense", "prompt": "hi", "generate": 1}
                )
                assert switched.status_code == 200, switched.text
                lines = _spawn_lines(state_path)
                assert len(lines) == 2
                for parent, child in lines:
                    os.kill(parent, 0)
                    os.kill(child, 0)

                back = await client.post(
                    _CHAT, headers=headers, json={"model": "joint", "prompt": "hi", "generate": 1}
                )
                assert back.status_code == 200, back.text
                assert back.json()["model"] == "joint"
                assert _spawn_lines(state_path) == lines
                still = await client.post(
                    _CHAT, headers=headers, json={"model": "dense", "prompt": "hi", "generate": 1}
                )
                assert still.status_code == 200, still.text
                assert _spawn_lines(state_path) == lines

        deadline = asyncio.get_event_loop().time() + 3.0
        pending = {pid for pair in lines for pid in pair}
        while pending and asyncio.get_event_loop().time() < deadline:
            for pid in list(pending):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    pending.discard(pid)
            if pending:
                await asyncio.sleep(0.05)
        assert not pending, f"resident llama-assoc processes were not stopped on close: {sorted(pending)}"

    asyncio.run(_run())
