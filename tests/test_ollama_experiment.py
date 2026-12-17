from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from app.config import Settings, load_settings, reset_settings_cache
from app.db import Database
from app.main import create_app
from tests.conftest import make_key


def _settings_with(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    reset_settings_cache()
    return load_settings()


def test_ollama_inference_params_native_openai_completion_and_header(
    temp_data_dir, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[tuple[str, dict]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.6.0-mod"})
        if request.url.path == "/props":
            return httpx.Response(200, json={"mod": "llama.cpp-ollama"})
        payload = json.loads(request.content.decode("utf-8"))
        if payload.get("keep_alive") == 0:
            return httpx.Response(200, json={"done": True})
        captured.append((request.url.path, payload))
        return httpx.Response(200, json={"ok": True, "path": request.url.path})

    settings = _settings_with(
        monkeypatch,
        OLLAMA_DEFAULT_OPTIONS='{"temperature": 0.7, "num_ctx": 4096}',
        OLLAMA_EXTRA_READONLY_PATHS="/props",
        OLLAMA_SERVICE_NAME="llama-mod.service",
    )
    app = create_app(settings, ollama_transport=httpx.MockTransport(handler))

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            rec, token = make_key(db, scopes=["ollama"], gpu_seconds_limit=100)
            headers = {"Authorization": f"Bearer {token}"}

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                # Extra readonly path allowed, no lease/billing
                r_props = await client.get("/v1/ollama/props", headers=headers)
                assert r_props.status_code == 200
                assert r_props.json()["mod"] == "llama.cpp-ollama"
                assert app.state.arbiter.current_lease is None

                # Native Ollama: defaults < existing options < header < body inference_params
                r_native = await client.post(
                    "/v1/ollama/api/generate",
                    headers={**headers, "X-Inference-Params": '{"seed": 7, "temperature": 0.9}'},
                    json={
                        "model": "qwen-mod:test",
                        "prompt": "hi",
                        "stream": False,
                        "options": {"temperature": 0.1, "top_k": 40},
                        "inference_params": {
                            "temperature": 0.25,
                            "min_p": 0.05,
                            "custom_exp_scale": 1.5,
                            "custom_flags": ["a", "b"],
                        },
                    },
                )
                assert r_native.status_code == 200
                path, payload = captured[-1]
                assert path == "/api/generate"
                assert "inference_params" not in payload
                assert payload["model"] == "qwen-mod:test"
                assert payload["prompt"] == "hi"
                assert payload["options"] == {
                    "temperature": 0.25,
                    "num_ctx": 4096,
                    "top_k": 40,
                    "min_p": 0.05,
                    "custom_exp_scale": 1.5,
                    "custom_flags": ["a", "b"],
                    "seed": 7,
                }

                # OpenAI-compatible endpoint: top-level params + num_predict -> max_tokens
                r_openai = await client.post(
                    "/v1/ollama/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": "qwen-mod:test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": False,
                        "inference_params": {
                            "num_predict": 32,
                            "temperature": 0.2,
                            "top_k": 40,
                            "custom_flag": True,
                        },
                    },
                )
                assert r_openai.status_code == 200
                path, payload = captured[-1]
                assert path == "/v1/chat/completions"
                assert "inference_params" not in payload
                assert payload["max_tokens"] == 32
                assert "num_predict" not in payload
                assert payload["temperature"] == 0.2
                assert payload["top_k"] == 40
                assert payload["custom_flag"] is True
                assert payload["num_ctx"] == 4096

                # llama.cpp native /completion endpoint: params merged top-level
                r_completion = await client.post(
                    "/v1/ollama/completion",
                    headers=headers,
                    json={
                        "prompt": "hi",
                        "n_predict": 8,
                        "inference_params": {"temperature": 0.3, "n_predict": 16, "typical_p": 0.9},
                    },
                )
                assert r_completion.status_code == 200
                path, payload = captured[-1]
                assert path == "/completion"
                assert payload["n_predict"] == 16
                assert payload["temperature"] == 0.3
                assert payload["typical_p"] == 0.9
                assert payload["prompt"] == "hi"

                # Validation failures
                r_bad_header = await client.post(
                    "/v1/ollama/api/generate",
                    headers={**headers, "X-Inference-Params": "{bad json"},
                    json={"model": "m", "prompt": "hi", "stream": False},
                )
                assert r_bad_header.status_code == 400
                assert r_bad_header.json()["error"]["code"] == "invalid_inference_params"

                r_reserved = await client.post(
                    "/v1/ollama/api/generate",
                    headers=headers,
                    json={
                        "model": "m",
                        "prompt": "hi",
                        "stream": False,
                        "inference_params": {"model": "evil"},
                    },
                )
                assert r_reserved.status_code == 400
                assert r_reserved.json()["error"]["code"] == "invalid_inference_params"

                r_bad_val = await client.post(
                    "/v1/ollama/api/generate",
                    headers=headers,
                    json={
                        "model": "m",
                        "prompt": "hi",
                        "stream": False,
                        "inference_params": {"nested": {"x": 1}},
                    },
                )
                assert r_bad_val.status_code == 400
                assert r_bad_val.json()["error"]["code"] == "invalid_inference_params"

    asyncio.run(_run())


def test_ollama_inference_params_disabled_and_service_name_config(
    temp_data_dir, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "mod"})
        payload = json.loads(request.content.decode("utf-8"))
        if payload.get("keep_alive") == 0:
            return httpx.Response(200, json={"done": True})
        captured.append(payload)
        return httpx.Response(200, json={"ok": True})

    settings = _settings_with(monkeypatch, OLLAMA_PARAM_INJECTION_ENABLED="false")
    app = create_app(settings, ollama_transport=httpx.MockTransport(handler))

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            _, token = make_key(db, scopes=["ollama"], gpu_seconds_limit=100)
            headers = {"Authorization": f"Bearer {token}"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                r_blocked = await client.post(
                    "/v1/ollama/api/generate",
                    headers=headers,
                    json={
                        "model": "m",
                        "prompt": "hi",
                        "stream": False,
                        "inference_params": {"temperature": 0.1},
                    },
                )
                assert r_blocked.status_code == 400
                assert r_blocked.json()["error"]["code"] == "inference_params_disabled"

                r_header_blocked = await client.post(
                    "/v1/ollama/api/generate",
                    headers={**headers, "X-Inference-Params": '{"temperature": 0.1}'},
                    json={"model": "m", "prompt": "hi", "stream": False},
                )
                assert r_header_blocked.status_code == 400
                assert r_header_blocked.json()["error"]["code"] == "inference_params_disabled"

                r_ok = await client.post(
                    "/v1/ollama/api/generate",
                    headers=headers,
                    json={"model": "m", "prompt": "hi", "stream": False, "options": {"temperature": 0.5}},
                )
                assert r_ok.status_code == 200
                assert captured[-1]["options"] == {"temperature": 0.5}

    asyncio.run(_run())
