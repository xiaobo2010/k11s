from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.config import Settings
from app.db import Database
from app.main import create_app
from tests.conftest import make_key


def test_ollama_whitelist_readonly_streaming_and_unload(settings: Settings, monkeypatch) -> None:
    seen_requests: list[tuple[str, str, dict[str, str], bytes]] = []
    systemd_actions: list[tuple[str, str]] = []

    async def fake_systemctl(self, action: str, service: str, timeout: float = 30.0):
        systemd_actions.append((action, service))
        return 0, "", ""

    from app.backends.systemd import SystemdController

    monkeypatch.setattr(SystemdController, "systemctl", fake_systemctl)

    async def ollama_handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, request.url.path, dict(request.headers), request.content))
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.5.0"})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": "qwen2.5:7b"}]})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b"}]})
        if request.url.path == "/v1/chat/completions":
            payload = json.loads(request.content.decode("utf-8"))
            if payload.get("stream"):
                async def _sse():
                    yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                    await asyncio.sleep(0.02)
                    yield b"data: [DONE]\n\n"

                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream", "connection": "keep-alive"},
                    content=_sse(),
                )
            return httpx.Response(
                200,
                headers={"content-type": "application/json", "transfer-encoding": "chunked"},
                json={"choices": [{"message": {"content": "hello"}}]},
            )
        if request.url.path == "/api/generate":
            payload = json.loads(request.content.decode("utf-8"))
            if payload.get("keep_alive") == 0:
                return httpx.Response(200, json={"done": True})
            await asyncio.sleep(1.3)
            return httpx.Response(200, json={"response": "late"})
        return httpx.Response(404)

    app = create_app(settings, ollama_transport=httpx.MockTransport(ollama_handler))

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            rec, token = make_key(db, scopes=["ollama"], gpu_seconds_limit=100, max_call_seconds=1)
            headers = {"Authorization": f"Bearer {token}"}

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                for forbidden in (
                    ("POST", "/v1/ollama/api/pull"),
                    ("DELETE", "/v1/ollama/api/delete"),
                    ("POST", "/v1/ollama/api/create"),
                    ("POST", "/v1/ollama/api/push"),
                    ("GET", "/v1/ollama/api/blobs/sha256:abc"),
                    ("DELETE", "/v1/ollama/api/tags"),
                ):
                    r_bad = await client.request(forbidden[0], forbidden[1], headers=headers)
                    assert r_bad.status_code == 403

                r_ro = await client.get("/v1/ollama/v1/models", headers=headers)
                assert r_ro.status_code == 200
                assert r_ro.json()["data"][0]["id"] == "qwen2.5:7b"
                assert db.get_key_by_id(rec.id).gpu_seconds_used == 0

                r_chat = await client.post(
                    "/v1/ollama/v1/chat/completions",
                    headers=headers,
                    json={"model": "qwen2.5:7b", "messages": [{"role": "user", "content": "hi"}], "stream": False},
                )
                assert r_chat.status_code == 200
                assert r_chat.json()["choices"][0]["message"]["content"] == "hello"
                assert "transfer-encoding" not in r_chat.headers
                assert db.get_key_by_id(rec.id).gpu_seconds_used >= 1

                async with client.stream(
                    "POST",
                    "/v1/ollama/v1/chat/completions",
                    headers=headers,
                    json={"model": "qwen2.5:7b", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                ) as sresp:
                    assert sresp.status_code == 200
                    body = (await sresp.aread()).decode("utf-8")
                    assert "data: [DONE]" in body

                assert app.state.arbiter.current_lease is None

                unload_calls = [
                    req for req in seen_requests
                    if req[1] == "/api/generate" and json.loads(req[3].decode()).get("keep_alive") == 0
                ]
                assert len(unload_calls) >= 2

                for _, _, req_headers, _ in seen_requests:
                    assert "authorization" not in {k.lower() for k in req_headers}

                r_to = await client.post(
                    "/v1/ollama/api/generate",
                    headers=headers,
                    json={"model": "qwen2.5:7b", "prompt": "slow", "stream": False},
                )
                assert r_to.status_code == 504
                assert r_to.json()["error"]["code"] == "backend_timeout"
                assert app.state.arbiter.current_lease is None

    asyncio.run(_run())


def test_ollama_stream_timeout_disconnect_and_gpu_busy(settings: Settings, monkeypatch) -> None:
    async def fake_systemctl(self, action: str, service: str, timeout: float = 30.0):
        return 0, "", ""

    from app.backends.systemd import SystemdController

    monkeypatch.setattr(SystemdController, "systemctl", fake_systemctl)

    async def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.5.0"})
        if request.url.path == "/api/generate":
            payload = json.loads(request.content.decode("utf-8"))
            if payload.get("keep_alive") == 0:
                return httpx.Response(200, json={"done": True})

            async def _slow_ndjson():
                yield b'{"response":"chunk1","done":false}\n'
                await asyncio.sleep(1.3)
                yield b'{"response":"chunk2","done":true}\n'

            return httpx.Response(200, headers={"content-type": "application/x-ndjson"}, content=_slow_ndjson())
        return httpx.Response(404)

    app = create_app(settings, ollama_transport=httpx.MockTransport(ollama_handler))

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            rec, token = make_key(db, scopes=["ollama"], gpu_seconds_limit=100, max_call_seconds=1, max_queue_wait_seconds=1)
            headers = {"Authorization": f"Bearer {token}"}

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                async with client.stream(
                    "POST",
                    "/v1/ollama/api/generate",
                    headers=headers,
                    json={"model": "qwen2.5:7b", "prompt": "stream-slow", "stream": True},
                ) as sresp:
                    assert sresp.status_code == 200
                    body = await sresp.aread()
                    assert b"chunk1" in body
                    assert b"chunk2" not in body

                assert app.state.arbiter.current_lease is None

                async with client.stream(
                    "POST",
                    "/v1/ollama/api/generate",
                    headers=headers,
                    json={"model": "qwen2.5:7b", "prompt": "disconnect", "stream": True},
                ) as sresp2:
                    assert sresp2.status_code == 200
                    first = await sresp2.aiter_bytes().__anext__()
                    assert b"chunk1" in first

                assert app.state.arbiter.current_lease is None

                lease = await app.state.arbiter.acquire(kind="blender", key_id=rec.id)
                try:
                    busy = await client.post(
                        "/v1/ollama/api/generate",
                        headers=headers,
                        json={"model": "qwen2.5:7b", "prompt": "hi", "stream": False},
                    )
                    assert busy.status_code == 503
                    assert busy.json()["error"]["code"] == "gpu_busy"
                    assert "retry-after" in busy.headers
                finally:
                    lease.release(status="succeeded", bill=False)

    asyncio.run(_run())


def test_ollama_readonly_auto_start_and_failures(settings: Settings, monkeypatch) -> None:
    from dataclasses import replace
    from app.backends.systemd import SystemdController

    state = {"running": False, "start_rc": 0, "never_ready": False}
    systemd_actions: list[tuple[str, str]] = []

    async def fake_systemctl(self, action: str, service: str, timeout: float = 30.0):
        systemd_actions.append((action, service))
        if action == "start" and state["start_rc"] == 0 and not state["never_ready"]:
            state["running"] = True
        return state["start_rc"], "", "boom" if state["start_rc"] != 0 else ""

    monkeypatch.setattr(SystemdController, "systemctl", fake_systemctl)

    async def ollama_handler(request: httpx.Request) -> httpx.Response:
        if not state["running"]:
            raise httpx.ConnectError("connection refused", request=request)
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.5.0"})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": "qwen2.5:7b"}]})
        return httpx.Response(404)

    async def _run() -> None:
        app1 = create_app(settings, ollama_transport=httpx.MockTransport(ollama_handler))
        async with app1.router.lifespan_context(app1):
            db: Database = app1.state.db
            rec, token = make_key(db, scopes=["ollama"], gpu_seconds_limit=100)
            headers = {"Authorization": f"Bearer {token}"}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app1), base_url="http://test") as client:
                r_ok = await client.get("/v1/ollama/v1/models", headers=headers)
                assert r_ok.status_code == 200
                assert r_ok.json()["data"][0]["id"] == "qwen2.5:7b"
                assert ("start", "ollama.service") in systemd_actions
                assert db.get_key_by_id(rec.id).gpu_seconds_used == 0
                assert app1.state.arbiter.current_lease is None

                state["running"] = False
                state["start_rc"] = 1
                r_fail = await client.get("/v1/ollama/v1/models", headers=headers)
                assert r_fail.status_code == 503
                assert r_fail.json()["error"]["code"] == "backend_unavailable"

        state["running"] = False
        state["start_rc"] = 0
        cfg_no_auto = replace(settings, ollama_auto_start=False)
        app2 = create_app(cfg_no_auto, ollama_transport=httpx.MockTransport(ollama_handler))
        async with app2.router.lifespan_context(app2):
            _, token2 = make_key(app2.state.db, scopes=["ollama"])
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://test") as client2:
                r_no_auto = await client2.get("/v1/ollama/v1/models", headers={"Authorization": f"Bearer {token2}"})
                assert r_no_auto.status_code == 503
                assert r_no_auto.json()["error"]["code"] == "backend_unavailable"

        state["running"] = False
        state["never_ready"] = True
        cfg_short_to = replace(settings, service_start_timeout_seconds=0.1)
        app3 = create_app(cfg_short_to, ollama_transport=httpx.MockTransport(ollama_handler))
        async with app3.router.lifespan_context(app3):
            _, token3 = make_key(app3.state.db, scopes=["ollama"])
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app3), base_url="http://test") as client3:
                r_to = await client3.get("/v1/ollama/v1/models", headers={"Authorization": f"Bearer {token3}"})
                assert r_to.status_code == 504
                assert r_to.json()["error"]["code"] == "backend_timeout"

    asyncio.run(_run())
