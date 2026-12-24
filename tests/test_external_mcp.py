from __future__ import annotations

import dataclasses
from typing import Any

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database
from app.main import create_app
from tests.conftest import make_key


class _Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


def _make_transport(seen: list[dict[str, Any]]) -> httpx.MockTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        seen.append(
            {
                "method": request.method,
                "url": str(request.url),
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "body": body.decode("utf-8") if body else "",
            }
        )
        if request.url.path.endswith("/status"):
            return httpx.Response(200, json={"status": "ok", "upstream": {"ok": True}})
        if request.url.path.endswith("/mcp"):
            chunks = [
                b'event: message\ndata: {"jsonrpc":"2.0","id":1,',
                b'"result":{"ok":true}}\n\n',
            ]
            return httpx.Response(
                200,
                headers={
                    "content-type": "text/event-stream",
                    "mcp-session-id": "sess-123",
                    "cache-control": "no-cache",
                },
                stream=_Chunks(chunks),
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def _client(settings: Settings, transport: httpx.MockTransport) -> TestClient:
    cfg = dataclasses.replace(
        settings,
        agy_mcp_token="agy-upstream-secret",
        memory_mcp_token="mem-upstream-secret",
    )
    return TestClient(create_app(cfg, mcp_proxy_transport=transport))


def test_agy_mcp_proxy_auth_scope_and_streaming(settings: Settings) -> None:
    seen: list[dict[str, Any]] = []
    with _client(settings, _make_transport(seen)) as tc:
        db: Database = tc.app.state.db
        _, admin_token = make_key(db, name="admin", scopes=["admin"], gpu_seconds_limit=None)
        _, agy_token = make_key(db, name="agy", scopes=["agy"])
        _, memory_token = make_key(db, name="memory", scopes=["memory"])

        no_key = tc.post("/v1/agy/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert no_key.status_code == 401

        wrong_scope = tc.post(
            "/v1/agy/mcp",
            headers={"Authorization": f"Bearer {memory_token}"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert wrong_scope.status_code == 403
        assert wrong_scope.json()["error"]["code"] == "insufficient_scope"

        resp = tc.post(
            "/v1/agy/mcp",
            headers={
                "Authorization": f"Bearer {agy_token}",
                "Accept": "application/json, text/event-stream",
                "Mcp-Session-Id": "client-session",
                "MCP-Protocol-Version": "2025-03-26",
            },
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers["mcp-session-id"] == "sess-123"
        assert 'data: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}' in resp.text
        assert len(seen) == 1
        forwarded = seen[0]
        assert forwarded["method"] == "POST"
        assert forwarded["url"].startswith("http://127.0.0.1:8765/mcp")
        assert forwarded["headers"]["authorization"] == "Bearer agy-upstream-secret"
        assert forwarded["headers"]["mcp-session-id"] == "client-session"
        assert forwarded["headers"]["mcp-protocol-version"] == "2025-03-26"
        assert forwarded["headers"]["accept"] == "application/json, text/event-stream"
        assert "tools/list" in forwarded["body"]
        assert forwarded["body"].count("tools/list") == 1

        # admin key also satisfies scope
        admin_resp = tc.post(
            "/v1/agy/mcp",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"jsonrpc": "2.0", "id": 3, "method": "ping"},
        )
        assert admin_resp.status_code == 200


def test_memory_mcp_and_status_proxy(settings: Settings) -> None:
    seen: list[dict[str, Any]] = []
    with _client(settings, _make_transport(seen)) as tc:
        db: Database = tc.app.state.db
        memory_key, memory_token = make_key(db, name="memory", scopes=["memory"])
        _, agy_token = make_key(db, name="agy", scopes=["agy"])
        headers = {"Authorization": f"Bearer {memory_token}"}

        wrong_scope = tc.post(
            "/v1/memory/mcp",
            headers={"Authorization": f"Bearer {agy_token}"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert wrong_scope.status_code == 403

        resp = tc.post(
            "/v1/memory/mcp",
            headers=headers,
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert resp.status_code == 200
        assert seen[-1]["url"].startswith("http://127.0.0.1:4748/mcp")
        assert seen[-1]["headers"]["authorization"] == "Bearer mem-upstream-secret"

        status = tc.get("/v1/memory/status", headers=headers)
        assert status.status_code == 200
        assert status.json()["status"] == "ok"
        assert seen[-1]["url"].startswith("http://127.0.0.1:4748/status")

        # quota middleware counts streaming/plain traffic for these routes as well
        after = db.get_key_by_id(memory_key.id)
        assert after is not None
        assert after.traffic_ingress_bytes > 0
        assert after.traffic_egress_bytes > 0


def test_agy_proxy_paused_fails_closed_without_upstream(settings: Settings) -> None:
    seen: list[dict[str, Any]] = []
    cfg = dataclasses.replace(settings, agy_dispatch_paused=True, agy_mcp_token="agy-upstream-secret")
    with TestClient(create_app(cfg, mcp_proxy_transport=_make_transport(seen))) as tc:
        db: Database = tc.app.state.db
        _, agy_token = make_key(db, name="agy", scopes=["agy"])
        for method in ("POST", "GET", "DELETE"):
            resp = tc.request(
                method,
                "/v1/agy/mcp",
                headers={"Authorization": f"Bearer {agy_token}"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"} if method == "POST" else None,
            )
            assert resp.status_code == 503
            body = resp.json()
            assert body["error"]["code"] == "agy_dispatch_paused"
            assert body["error"]["message"] == "远端 AGY 调度暂停"
    assert seen == []


def test_memory_proxy_without_relay_rejects_profile_without_upstream(settings: Settings) -> None:
    seen: list[dict[str, Any]] = []
    with TestClient(create_app(dataclasses.replace(settings, memory_relay_tag=""), mcp_proxy_transport=_make_transport(seen))) as tc:
        db: Database = tc.app.state.db
        _, memory_token = make_key(db, name="memory", scopes=["memory"])
        headers = {"Authorization": f"Bearer {memory_token}"}
        resp = tc.post(
            "/v1/memory/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "memory_profile", "arguments": {}},
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["error"]["code"] == -32602
        assert "memory_profile" in body["error"]["message"]
        assert "本机用户全局画像" in body["error"]["message"]
        batch = tc.post(
            "/v1/memory/mcp",
            headers=headers,
            json=[
                {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "memory_profile", "arguments": {}}}
            ],
        )
        assert batch.status_code == 200
        assert batch.json()["error"]["code"] == -32602
    assert seen == []
