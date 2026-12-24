from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.memory_relay import (
    MemoryRelay,
    RelayBusy,
    RelayDataError,
    RelayOffline,
    RelayReplyRejected,
    RelayTimeout,
    sanitize_relay_data,
    validate_tool_arguments,
)
from tests.conftest import make_key

RELAY_TAG = "opencode_project_11eb7869349d9949"
PROJECT_PATH = "/home/xiaobo2010"


def _never_transport(calls: list[str]) -> httpx.MockTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(500, json={"error": "must not call upstream"})

    return httpx.MockTransport(handler)


def _relay_app(settings: Settings, tag: str = RELAY_TAG, calls: list[str] | None = None):
    cfg = dataclasses.replace(settings, memory_relay_tag=tag)
    recorded = calls if calls is not None else []
    return create_app(cfg, mcp_proxy_transport=_never_transport(recorded)), recorded


def _init_call(req_id: Any = 1, version: str = "2025-03-26") -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "initialize",
        "params": {"protocolVersion": version, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
    }


def _tool_call(
    tool: str,
    arguments: dict[str, Any] | None = None,
    req_id: Any = 2,
) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {"name": tool, "arguments": arguments or {}},
    }


def _item(mem_id: str, **extra: Any) -> dict[str, Any]:
    base = {
        "type": "memory",
        "id": mem_id,
        "content": f"content-{mem_id}",
        "memoryType": "note",
        "tags": ["demo"],
        "similarity": 0.75,
        "createdAt": "2026-12-24T00:00:00Z",
        "updatedAt": "2026-12-24T01:00:00Z",
        "displayName": "demo",
        "projectPath": PROJECT_PATH,
        "projectName": "xiaobo2010",
        "gitRepoUrl": None,
        "isPinned": False,
        "linkedPromptId": None,
        "sessionId": "sess-1",
        "linkedMemoryId": None,
    }
    base.update(extra)
    return base


def test_memory_relay_scopes_status_and_offline_protocol(settings: Settings) -> None:
    app, calls = _relay_app(settings)
    with TestClient(app) as tc:
        db = tc.app.state.db
        _, memory_token = make_key(db, name="memory", scopes=["memory"])
        _, relay_token = make_key(db, name="relay", scopes=["memory_relay"])
        memory_headers = {"Authorization": f"Bearer {memory_token}"}
        relay_headers = {"Authorization": f"Bearer {relay_token}"}

        assert tc.post("/v1/memory/mcp", json=_init_call()).status_code == 401
        assert tc.get("/v1/memory/relay/next", headers=memory_headers).status_code == 403
        assert tc.post("/v1/memory/relay/reply", headers=memory_headers, json={}).status_code == 403
        assert tc.post("/v1/memory/mcp", headers=relay_headers, json=_init_call()).status_code == 403
        assert tc.get("/v1/memory/status", headers=relay_headers).status_code == 403

        status = tc.get("/v1/memory/status", headers=memory_headers)
        assert status.status_code == 200
        payload = status.json()
        assert set(payload) == {"status", "relay"}
        assert payload["status"] == "ok"
        assert payload["relay"]["online"] is False
        assert payload["relay"]["pending"] == 0
        assert payload["relay"]["inflight"] == 0
        assert RELAY_TAG not in json.dumps(payload)
        assert calls == []

        init = tc.post("/v1/memory/mcp", headers=memory_headers, json=_init_call(1))
        assert init.status_code == 200
        result = init.json()["result"]
        assert result["protocolVersion"] == "2025-03-26"
        assert result["capabilities"] == {"tools": {"listChanged": False}}

        notify = tc.post(
            "/v1/memory/mcp",
            headers=memory_headers,
            json={"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        )
        assert notify.status_code == 202
        assert notify.content == b""

        listed = tc.post(
            "/v1/memory/mcp",
            headers=memory_headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        )
        assert listed.status_code == 200
        tools = listed.json()["result"]["tools"]
        assert [tool["name"] for tool in tools] == ["memory_search", "memory_list", "memory_profile"]
        for tool in tools:
            properties = tool["inputSchema"]["properties"]
            assert "projectPath" not in properties
            assert "includePrompts" not in properties
            assert tool["inputSchema"]["additionalProperties"] is False

        offline = tc.post(
            "/v1/memory/mcp",
            headers=memory_headers,
            json=_tool_call("memory_search", {"query": "hello"}),
        )
        assert offline.status_code == 503
        assert offline.json()["error"]["code"] == "memory_relay_offline"

        assert tc.get("/v1/memory/mcp", headers=memory_headers).status_code == 405
        assert tc.delete("/v1/memory/mcp", headers=memory_headers).status_code == 204
        assert calls == []


def test_memory_relay_forbidden_calls_and_arguments(settings: Settings) -> None:
    app, calls = _relay_app(settings)
    with TestClient(app) as tc:
        db = tc.app.state.db
        _, memory_token = make_key(db, name="memory", scopes=["memory"])
        headers = {"Authorization": f"Bearer {memory_token}"}

        forbidden_calls = [
            _tool_call("memory_store", {"content": "x", "containerTag": RELAY_TAG}),
            _tool_call("memory_get", {"id": "mem_1"}),
            _tool_call("memory_tags"),
            _tool_call("memory_stats"),
            _tool_call("unknown_tool"),
        ]
        for call in forbidden_calls:
            resp = tc.post("/v1/memory/mcp", headers=headers, json=call)
            assert resp.status_code == 200
            body = resp.json()
            assert "error" in body
            assert body["error"]["code"] == -32602

        bad_arguments = [
            _tool_call("memory_search", {}),
            _tool_call("memory_search", {"query": "  "}),
            _tool_call("memory_search", {"query": "x", "projectPath": PROJECT_PATH}),
            _tool_call("memory_search", {"query": "x", "tag": "opencode_project_other"}),
            _tool_call("memory_search", {"query": "x", "tag": [RELAY_TAG, "opencode_project_other"]}),
            _tool_call("memory_search", {"query": "x", "includePrompts": False}),
            _tool_call("memory_search", {"query": "x", "unknown": 1}),
            _tool_call("memory_search", {"query": "x", "page": 0}),
            _tool_call("memory_search", {"query": "x", "page": True}),
            _tool_call("memory_list", {"includePrompts": False}),
            _tool_call("memory_list", {"projectPath": PROJECT_PATH}),
            _tool_call("memory_list", {"query": "x"}),
            _tool_call("memory_list", {"tag": ["other"]}),
            _tool_call("memory_list", {"pageSize": "abc"}),
        ]
        for call in bad_arguments:
            resp = tc.post("/v1/memory/mcp", headers=headers, json=call)
            assert resp.status_code == 200
            body = resp.json()
            assert "error" in body
            assert body["error"]["code"] == -32602

        matching_tag = tc.post(
            "/v1/memory/mcp",
            headers=headers,
            json=_tool_call("memory_search", {"query": "x", "tag": [RELAY_TAG], "pageSize": 100}),
        )
        assert matching_tag.status_code == 503
        assert matching_tag.json()["error"]["code"] == "memory_relay_offline"

        batch = tc.post("/v1/memory/mcp", headers=headers, json=[_init_call()])
        assert batch.status_code == 200
        assert batch.json()["error"]["code"] == -32600

        unknown = tc.post(
            "/v1/memory/mcp",
            headers=headers,
            json={"jsonrpc": "2.0", "id": 9, "method": "nope"},
        )
        assert unknown.status_code == 200
        assert unknown.json()["error"]["code"] == -32601

        status = tc.get("/v1/memory/status", headers=headers).json()
        assert status["relay"]["pending"] == 0
        assert status["relay"]["inflight"] == 0
        assert calls == []


def test_memory_relay_long_poll_flow_and_reply_validation(settings: Settings) -> None:
    async def scenario() -> None:
        app, calls = _relay_app(settings)
        app.state.memory_relay = MemoryRelay(RELAY_TAG, max_waiters=1, request_timeout=2.0)
        db = app.state.db
        db.init_schema()
        try:
            _, memory_token = make_key(db, name="memory", scopes=["memory"])
            _, relay_token = make_key(db, name="relay", scopes=["memory_relay"])
            memory_headers = {"Authorization": f"Bearer {memory_token}"}
            relay_headers = {"Authorization": f"Bearer {relay_token}"}
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                next_task = asyncio.create_task(
                    ac.get("/v1/memory/relay/next", params={"wait": 5}, headers=relay_headers)
                )
                await asyncio.sleep(0.02)
                waiters_full = await ac.get(
                    "/v1/memory/relay/next", params={"wait": 1}, headers=relay_headers
                )
                assert waiters_full.status_code == 503
                assert waiters_full.json()["error"]["code"] == "memory_relay_busy"
                call_task = asyncio.create_task(
                    ac.post(
                        "/v1/memory/mcp",
                        headers=memory_headers,
                        json=_tool_call(
                            "memory_search",
                            {"query": "hello", "page": 2, "pageSize": 80, "tag": RELAY_TAG},
                        ),
                    )
                )
                next_resp = await asyncio.wait_for(next_task, 2.0)
                assert next_resp.status_code == 200
                job = next_resp.json()
                assert set(job) == {"id", "tool", "arguments", "tag"}
                assert job["tool"] == "memory_search"
                assert job["arguments"] == {"query": "hello", "page": 2, "pageSize": 50}
                assert job["tag"] == RELAY_TAG

                second_poll = await ac.get(
                    "/v1/memory/relay/next", params={"wait": 0}, headers=relay_headers
                )
                assert second_poll.status_code == 204

                bad_reply = await ac.post(
                    "/v1/memory/relay/reply",
                    headers=relay_headers,
                    json={"id": job["id"], "ok": True, "data": {"items": [], "extra": 1}},
                )
                assert bad_reply.status_code == 400
                assert bad_reply.json()["error"]["code"] == "invalid_relay_data"

                reply_data = {
                    "items": [
                        _item("mem_keep", containerTag=RELAY_TAG, secret="drop"),
                        _item("mem_missing_marker", secret="drop"),
                        _item("mem_wrong_marker", containerTag="opencode_project_wrong"),
                        _item("mem_wrong_type", type="note", containerTag=RELAY_TAG),
                        _item("mem_prompt", type="prompt", containerTag=RELAY_TAG),
                        _item("mem_empty_content", content="", containerTag=RELAY_TAG),
                        _item("mem_blank_content", content="   ", containerTag=RELAY_TAG),
                    ],
                    "total": 7,
                    "page": 2,
                    "pageSize": 50,
                    "totalPages": 1,
                }
                reply = await ac.post(
                    "/v1/memory/relay/reply",
                    headers=relay_headers,
                    json={"id": job["id"], "ok": True, "data": reply_data},
                )
                assert reply.status_code == 200
                assert reply.json() == {"ok": True}

                call_resp = await asyncio.wait_for(call_task, 2.0)
                assert call_resp.status_code == 200
                result = call_resp.json()["result"]
                assert "isError" not in result
                data = json.loads(result["content"][0]["text"])
                assert [item["id"] for item in data["items"]] == ["mem_keep"]
                for item in data["items"]:
                    assert set(item) == {
                        "id",
                        "type",
                        "content",
                        "memoryType",
                        "similarity",
                        "createdAt",
                        "updatedAt",
                    }
                    assert item["type"] == "memory"
                assert data["page"] == 2
                assert data["pageSize"] == 50

                duplicate = await ac.post(
                    "/v1/memory/relay/reply",
                    headers=relay_headers,
                    json={"id": job["id"], "ok": True, "data": {"items": []}},
                )
                assert duplicate.status_code == 409
                assert duplicate.json()["error"]["code"] == "relay_reply_rejected"

                status = (await ac.get("/v1/memory/status", headers=memory_headers)).json()
                assert status["status"] == "ok"
                assert status["relay"]["pending"] == 0
                assert status["relay"]["inflight"] == 0
                assert status["relay"]["counts"]["completed"] == 1
                assert status["relay"]["counts"]["claimed"] == 1
                assert calls == []
        finally:
            db.close()

    asyncio.run(scenario())


def test_memory_relay_timeout_cleanup_and_no_replay(settings: Settings) -> None:
    async def scenario() -> None:
        app, calls = _relay_app(settings)
        app.state.memory_relay = MemoryRelay(RELAY_TAG, request_timeout=0.15, online_grace=5.0)
        db = app.state.db
        db.init_schema()
        try:
            _, memory_token = make_key(db, name="memory", scopes=["memory"])
            _, relay_token = make_key(db, name="relay", scopes=["memory_relay"])
            memory_headers = {"Authorization": f"Bearer {memory_token}"}
            relay_headers = {"Authorization": f"Bearer {relay_token}"}
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                next_task = asyncio.create_task(
                    ac.get("/v1/memory/relay/next", params={"wait": 5}, headers=relay_headers)
                )
                await asyncio.sleep(0.02)
                call_task = asyncio.create_task(
                    ac.post(
                        "/v1/memory/mcp",
                        headers=memory_headers,
                        json=_tool_call("memory_list", {"page": 1}),
                    )
                )
                job = (await asyncio.wait_for(next_task, 2.0)).json()
                assert job["tool"] == "memory_list"
                assert job["arguments"] == {"page": 1, "pageSize": 20}

                call_resp = await asyncio.wait_for(call_task, 2.0)
                assert call_resp.status_code == 504
                assert call_resp.json()["error"]["code"] == "memory_relay_timeout"

                late = await ac.post(
                    "/v1/memory/relay/reply",
                    headers=relay_headers,
                    json={"id": job["id"], "ok": True, "data": {"items": []}},
                )
                assert late.status_code == 409

                replay_poll = await ac.get(
                    "/v1/memory/relay/next", params={"wait": 0}, headers=relay_headers
                )
                assert replay_poll.status_code == 204

                status = (await ac.get("/v1/memory/status", headers=memory_headers)).json()
                assert status["relay"]["pending"] == 0
                assert status["relay"]["inflight"] == 0
                assert status["relay"]["counts"]["timed_out"] >= 1
                assert calls == []
        finally:
            db.close()

    asyncio.run(scenario())


def test_memory_relay_bounded_queue_and_restart_discard() -> None:
    async def scenario() -> None:
        relay = MemoryRelay(
            RELAY_TAG,
            max_pending=1,
            max_inflight=1,
            request_timeout=0.25,
            online_grace=5.0,
        )
        with pytest.raises(RelayOffline):
            await relay.enqueue("memory_search", {"query": "offline"})
        assert await relay.next(0) is None

        first = asyncio.create_task(relay.enqueue("memory_search", {"query": "one"}))
        await asyncio.sleep(0)
        job_one = await relay.next(0)
        assert job_one is not None

        second = asyncio.create_task(relay.enqueue("memory_list", {"page": 1, "pageSize": 20}))
        await asyncio.sleep(0)
        with pytest.raises(RelayBusy):
            await relay.enqueue("memory_search", {"query": "three"})

        payload = {"id": job_one["id"], "ok": True, "data": {"items": []}}
        await relay.reply(job_one["id"], payload)
        assert await asyncio.wait_for(first, 1.0) == payload
        with pytest.raises(RelayReplyRejected):
            await relay.reply(job_one["id"], payload)

        job_two = await relay.next(0)
        assert job_two is not None and job_two["tool"] == "memory_list"
        with pytest.raises(RelayTimeout):
            await asyncio.wait_for(second, 1.0)
        with pytest.raises(RelayReplyRejected):
            await relay.reply(job_two["id"], payload)

        status = await relay.status()
        assert status["pending"] == 0
        assert status["inflight"] == 0
        assert status["counts"]["timed_out"] >= 1
        assert RELAY_TAG not in json.dumps(status)

        restarted = MemoryRelay(RELAY_TAG)
        fresh = await restarted.status()
        assert fresh["online"] is False
        assert fresh["pending"] == 0
        assert fresh["inflight"] == 0
        assert all(value == 0 for value in fresh["counts"].values())

    asyncio.run(scenario())


def test_memory_relay_argument_and_data_sanitizers() -> None:
    normalized = validate_tool_arguments(
        "memory_search",
        {"query": "  hello ", "page": "2", "pageSize": 99, "tag": [RELAY_TAG]},
        RELAY_TAG,
    )
    assert normalized == {"query": "hello", "page": 2, "pageSize": 50}
    with pytest.raises(Exception):
        validate_tool_arguments("memory_search", {"query": "x", "projectPath": PROJECT_PATH}, RELAY_TAG)
    with pytest.raises(Exception):
        validate_tool_arguments("memory_list", {"includePrompts": False}, RELAY_TAG)
    with pytest.raises(Exception):
        validate_tool_arguments("memory_store", {"content": "x"}, RELAY_TAG)

    data = sanitize_relay_data(
        {
            "items": [
                _item("a", containerTag=RELAY_TAG, secret="drop"),
                _item("b", containerTag="other", projectPath=PROJECT_PATH),
                _item("c", type="note", containerTag=RELAY_TAG),
                _item("d", type="prompt", containerTag=RELAY_TAG),
                _item("e", content="", containerTag=RELAY_TAG),
                _item("f", content=123, containerTag=RELAY_TAG),
                _item("g"),
            ],
            "total": 7,
            "page": 1,
            "pageSize": 10,
            "totalPages": 1,
        },
        RELAY_TAG,
    )
    assert [item["id"] for item in data["items"]] == ["a"]
    assert set(data["items"][0]) == {
        "id",
        "type",
        "content",
        "memoryType",
        "similarity",
        "createdAt",
        "updatedAt",
    }
    assert data["items"][0]["type"] == "memory"
    with pytest.raises(RelayDataError):
        sanitize_relay_data({"items": [], "unknown": True}, RELAY_TAG)
    assert sanitize_relay_data({"items": ["bad"]}, RELAY_TAG) == {"items": []}


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "memory_relay.py"


@pytest.fixture()
def relay_script():
    name = "memory_relay_script_under_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    try:
        yield module
    finally:
        sys.modules.pop(name, None)


def _script_config(module: Any, tmp_path: Path, **env_overrides: str) -> Any:
    key_file = tmp_path / "relay-key"
    key_file.write_text("relay-secret-value\n", encoding="utf-8")
    env = {
        "K11S_BASE_URL": "https://gpuapi.example.test/",
        "K11S_RELAY_KEY_FILE": str(key_file),
        "K11S_RELAY_TAG": RELAY_TAG,
        "K11S_RELAY_PROJECT_PATH": PROJECT_PATH,
    }
    env.update(env_overrides)
    return module.load_config(env)


def test_memory_relay_waiter_limit_and_abort_cleanup() -> None:
    async def scenario() -> None:
        relay = MemoryRelay(RELAY_TAG, max_waiters=1, request_timeout=0.05, online_grace=1.0)
        first_waiter = asyncio.create_task(relay.next(0.05))
        await asyncio.sleep(0)
        with pytest.raises(RelayBusy):
            await relay.next(0.05)
        assert await asyncio.wait_for(first_waiter, 1.0) is None

        async def caller() -> None:
            with pytest.raises(RelayTimeout):
                await relay.enqueue("memory_search", {"query": "timeout"})

        task = asyncio.create_task(caller())
        await asyncio.sleep(0)
        claimed = await relay.next(0)
        assert claimed is not None
        await asyncio.wait_for(task, 1.0)
        status = await relay.status()
        assert status["pending"] == 0
        assert status["inflight"] == 0
        assert status["counts"]["timed_out"] >= 1

        queued = asyncio.create_task(caller())
        await asyncio.wait_for(queued, 1.0)
        status = await relay.status()
        assert status["pending"] == 0
        assert status["inflight"] == 0

    asyncio.run(scenario())


def test_script_config_tag_derivation_and_rejections(relay_script: Any, tmp_path: Path) -> None:
    assert relay_script.derive_project_tag(PROJECT_PATH) == RELAY_TAG
    expected = "opencode_project_" + hashlib.sha256(f"path:{PROJECT_PATH}".encode()).hexdigest()[:16]
    assert expected == RELAY_TAG

    cfg = _script_config(relay_script, tmp_path)
    assert cfg.base_url == "https://gpuapi.example.test"
    assert cfg.tag == RELAY_TAG
    assert cfg.project_path == PROJECT_PATH
    assert cfg.key == "relay-secret-value"
    assert "relay-secret-value" not in repr(cfg)

    loopback = relay_script.validate_base_url("http://127.0.0.1:8787/")
    assert loopback == "http://127.0.0.1:8787"
    assert relay_script.validate_base_url("http://localhost:8787") == "http://localhost:8787"

    with pytest.raises(relay_script.ConfigError):
        relay_script.validate_base_url("http://gpuapi.example.test")

    with pytest.raises(relay_script.ConfigError):
        _script_config(relay_script, tmp_path, K11S_RELAY_TAG="")
    with pytest.raises(relay_script.ConfigError):
        _script_config(relay_script, tmp_path, K11S_RELAY_PROJECT_PATH="")
    with pytest.raises(relay_script.ConfigError):
        _script_config(
            relay_script,
            tmp_path,
            K11S_RELAY_PROJECT_PATH="/tmp/other-project",
        )
    with pytest.raises(relay_script.ConfigError):
        _script_config(
            relay_script,
            tmp_path,
            K11S_RELAY_PROJECT_PATH="/tmp/other-project",
            K11S_RELAY_TAG="opencode_project_" + hashlib.sha256(b"path:/home/xiaobo2010").hexdigest()[:16],
        )
    with pytest.raises(relay_script.ConfigError):
        _script_config(relay_script, tmp_path, K11S_RELAY_PROJECT_PATH="relative/project")


def test_script_job_validation_and_bridge_request_rebuild(relay_script: Any, tmp_path: Path) -> None:
    cfg = _script_config(relay_script, tmp_path)
    valid_job = {
        "id": "a" * 32,
        "tool": "memory_search",
        "arguments": {"query": "hello", "page": 2, "tag": RELAY_TAG},
        "tag": RELAY_TAG,
    }
    job_id, tool, arguments = relay_script.validate_job(cfg, valid_job)
    assert job_id == "a" * 32
    assert tool == "memory_search"
    assert arguments == {"tag": RELAY_TAG, "query": "hello", "page": 2, "pageSize": 10}
    bridge_payload = relay_script.build_bridge_payload(tool, arguments)
    assert bridge_payload == {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "memory_search",
            "arguments": {"query": "hello", "page": 2, "pageSize": 10, "tag": RELAY_TAG},
        },
    }

    list_job = {
        "id": "b" * 32,
        "tool": "memory_list",
        "arguments": {"page": 1, "pageSize": 70},
        "tag": RELAY_TAG,
    }
    _, list_tool, list_args = relay_script.validate_job(cfg, list_job)
    list_payload = relay_script.build_bridge_payload(list_tool, list_args)
    assert list_payload["params"]["arguments"] == {
        "page": 1,
        "pageSize": 50,
        "includePrompts": False,
        "tag": RELAY_TAG,
    }

    bad_jobs = [
        {**valid_job, "tag": "opencode_project_other"},
        {**valid_job, "tag": ""},
        {"id": "c" * 32, "tool": "memory_store", "arguments": {"content": "x"}, "tag": RELAY_TAG},
        {**valid_job, "arguments": {"query": "x", "projectPath": PROJECT_PATH}},
        {**valid_job, "arguments": {"query": "x", "includePrompts": True}},
        {**valid_job, "arguments": {"query": "x", "tag": "opencode_project_other"}},
        {**valid_job, "arguments": {"query": "x", "unknown": 1}},
        {**valid_job, "arguments": {}},
        {**valid_job, "extra": True},
        {**valid_job, "id": "../evil"},
    ]
    for bad in bad_jobs:
        with pytest.raises(relay_script.RelayJobError):
            relay_script.validate_job(cfg, bad)


def test_script_filters_real_data_shape_and_only_necessary_fields(
    relay_script: Any, tmp_path: Path
) -> None:
    cfg = _script_config(relay_script, tmp_path)
    payload = {
        "items": [
            _item("mem_real", content="kept", extraField="drop"),
            _item("mem_other_project", projectPath="/tmp/other"),
            _item("mem_relative_path", projectPath="home/xiaobo2010"),
            _item("mem_tilde_path", projectPath="~/home/xiaobo2010"),
            _item("mem_trailing_slash", projectPath=PROJECT_PATH + "/"),
            _item("mem_missing_path", projectPath=None),
            _item("mem_with_tag", containerTag=RELAY_TAG, projectPath=PROJECT_PATH),
            _item("mem_tag_wrong_path", containerTag=RELAY_TAG, projectPath="/tmp/other"),
            _item("mem_wrong_tag", containerTag="opencode_project_other", projectPath=PROJECT_PATH),
            _item("mem_prompt", type="prompt"),
            _item("mem_note_type", type="note"),
            _item("mem_empty_content", content=""),
            _item("mem_blank_content", content="   "),
            _item("mem_bad_content", content=123),
            _item("mem_linked_prompt", linkedPromptId="prompt_1"),
        ],
        "total": 15,
        "page": 1,
        "pageSize": 20,
        "totalPages": 1,
        "serverExtra": "drop",
    }
    filtered = relay_script.filter_payload(payload, cfg)
    assert set(filtered) == {"items", "total", "page", "pageSize", "totalPages"}
    assert [item["id"] for item in filtered["items"]] == [
        "mem_real",
        "mem_with_tag",
        "mem_linked_prompt",
    ]
    for item in filtered["items"]:
        assert set(item) == {
            "id",
            "type",
            "content",
            "memoryType",
            "similarity",
            "createdAt",
            "updatedAt",
            "containerTag",
        }
        assert item["type"] == "memory"
        assert item["containerTag"] == RELAY_TAG
        for forbidden in (
            "projectPath",
            "sessionId",
            "gitRepoUrl",
            "linkedPromptId",
            "linkedMemoryId",
            "tags",
            "displayName",
            "extraField",
        ):
            assert forbidden not in item

    with pytest.raises(relay_script.RelayDataError):
        relay_script.filter_payload({"items": "bad"}, cfg)
    with pytest.raises(relay_script.RelayDataError):
        relay_script.filter_payload({"items": [], "total": True}, cfg)


def test_script_run_once_rebuilds_whitelist_and_never_contacts_real_services(
    relay_script: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _script_config(relay_script, tmp_path)
    calls: list[dict[str, Any]] = []

    job = {
        "id": "f" * 32,
        "tool": "memory_list",
        "arguments": {"page": 1, "pageSize": 20},
        "tag": RELAY_TAG,
    }
    bridge_result = {
        "items": [
            _item("mem_keep", content="local content", secret="never"),
            _item("mem_other", projectPath="/tmp/other", content="other secret"),
            _item("mem_prompt", type="prompt", content="prompt secret"),
            _item("mem_note", type="note", content="note secret"),
        ],
        "total": 4,
        "page": 1,
        "pageSize": 20,
        "totalPages": 1,
    }

    def fake_http(
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        timeout: float = 10.0,
    ) -> tuple[int, dict[str, str], bytes]:
        calls.append(
            {
                "method": method,
                "url": url,
                "headers": dict(headers or {}),
                "body": body.decode("utf-8") if body else "",
                "timeout": timeout,
            }
        )
        if url.startswith(cfg.base_url + "/v1/memory/relay/next"):
            return 200, {}, json.dumps(job).encode("utf-8")
        if url == "http://127.0.0.1:4748/mcp":
            text = json.dumps(bridge_result, ensure_ascii=False)
            response = {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {"content": [{"type": "text", "text": text}]},
            }
            return 200, {"content-type": "application/json"}, json.dumps(response).encode("utf-8")
        if url.startswith(cfg.base_url + "/v1/memory/relay/reply"):
            return 200, {}, b'{"ok":true}'
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr(relay_script, "http_request", fake_http)
    assert relay_script.run_once(cfg) is True
    assert len(calls) == 3
    gateway_next, bridge_call, gateway_reply = calls

    assert gateway_next["method"] == "GET"
    assert gateway_next["url"] == "https://gpuapi.example.test/v1/memory/relay/next?wait=25"
    assert gateway_next["headers"]["Authorization"] == "Bearer relay-secret-value"
    assert bridge_call["method"] == "POST"
    assert bridge_call["url"] == "http://127.0.0.1:4748/mcp"
    assert "Authorization" not in bridge_call["headers"]
    assert "relay-secret-value" not in bridge_call["body"]
    bridge_body = json.loads(bridge_call["body"])
    assert bridge_body["params"]["name"] == "memory_list"
    assert bridge_body["params"]["arguments"] == {
        "page": 1,
        "pageSize": 20,
        "includePrompts": False,
        "tag": RELAY_TAG,
    }
    assert "projectPath" not in bridge_body["params"]["arguments"]

    assert gateway_reply["method"] == "POST"
    assert gateway_reply["url"] == "https://gpuapi.example.test/v1/memory/relay/reply"
    assert gateway_reply["headers"]["Authorization"] == "Bearer relay-secret-value"
    reply = json.loads(gateway_reply["body"])
    assert reply["id"] == "f" * 32
    assert reply["ok"] is True
    assert set(reply) == {"id", "ok", "data"}
    assert set(reply["data"]) == {"items", "total", "page", "pageSize", "totalPages"}
    assert [item["id"] for item in reply["data"]["items"]] == ["mem_keep"]
    kept_item = reply["data"]["items"][0]
    assert kept_item["content"] == "local content"
    assert kept_item["containerTag"] == RELAY_TAG
    assert set(kept_item) == {
        "id",
        "type",
        "content",
        "memoryType",
        "similarity",
        "createdAt",
        "updatedAt",
        "containerTag",
    }
    assert "projectPath" not in kept_item
    assert "sessionId" not in kept_item
    serialized = json.dumps(reply, ensure_ascii=False)
    assert "other secret" not in serialized
    assert "prompt secret" not in serialized
    assert "note secret" not in serialized


def test_script_rejects_bad_tag_job_without_bridge_call(
    relay_script: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _script_config(relay_script, tmp_path)
    calls: list[str] = []

    def fake_http(
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        timeout: float = 10.0,
    ) -> tuple[int, dict[str, str], bytes]:
        calls.append(url)
        if url.endswith("/v1/memory/relay/next?wait=25"):
            return (
                200,
                {},
                json.dumps(
                    {
                        "id": "d" * 32,
                        "tool": "memory_search",
                        "arguments": {"query": "x"},
                        "tag": "opencode_project_other",
                    }
                ).encode("utf-8"),
            )
        if url.endswith("/v1/memory/relay/reply"):
            reply = json.loads(body.decode("utf-8"))
            assert reply == {"id": "d" * 32, "ok": False, "error": "中继任务校验失败"}
            return 200, {}, b'{"ok":true}'
        raise AssertionError("bridge must not be called for mismatched tag job")

    monkeypatch.setattr(relay_script, "http_request", fake_http)
    assert relay_script.run_once(cfg) is True
    assert len(calls) == 2
    assert all(call.startswith(cfg.base_url) for call in calls)

    monkeypatch.setattr(relay_script, "http_request", lambda *args, **kwargs: (302, {}, b""))
    with pytest.raises(relay_script.RelayClientError):
        relay_script.gateway_request(cfg, "GET", "/v1/memory/relay/next?wait=0")


def test_script_bridge_error_reply_does_not_echo_body(
    relay_script: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _script_config(relay_script, tmp_path)
    job = {
        "id": "e" * 32,
        "tool": "memory_list",
        "arguments": {"page": 1, "pageSize": 20},
        "tag": RELAY_TAG,
    }

    def fake_http(
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        timeout: float = 10.0,
    ) -> tuple[int, dict[str, str], bytes]:
        if url == "http://127.0.0.1:4748/mcp":
            return 500, {"content-type": "text/plain"}, b"SECRET-CONTENT-PROMPT"
        raise AssertionError("unexpected call")

    monkeypatch.setattr(relay_script, "http_request", fake_http)
    reply = relay_script.process_job(cfg, job)
    assert reply == {"id": "e" * 32, "ok": False, "error": "本机记忆服务调用失败"}
    assert "SECRET-CONTENT-PROMPT" not in json.dumps(reply)

    sse = b'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n\n'
    parsed = relay_script._parse_mcp_payload({"content-type": "text/event-stream"}, sse)
    assert parsed == {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}


def _profile_bridge_payload() -> dict[str, Any]:
    preferences = {
        "total": 60,
        "returned": 8,
        "items": [
            {
                "category": "workflow",
                "description": "偏好中文回复",
                "frequency": 4,
                "confidence": 0.9,
                "evidence": ["large evidence should be dropped"],
            },
            {
                "category": "contact",
                "description": "owner@example.com",
                "frequency": 1,
                "confidence": 0.5,
            },
            {
                "category": "secret",
                "description": "token sk-abcdefghijklmnop password=hunter2 {\"api_key\": \"quoted-secret-value\"} phone 13800138000 IP 10.0.0.5 http://192.168.10.20:8080/x /home/xiaobo2010",
                "frequency": 2,
                "confidence": 0.7,
            },
            {"category": "bad-cat", "description": "drop", "frequency": True},
            {"category": 123, "description": "bad category type"},
            {"category": "bad-freq", "description": "bad frequency type", "frequency": "3"},
            {"category": "bad-conf", "description": "confidence out of range", "confidence": 2},
            {"category": "bad-conf-type", "description": "confidence type", "confidence": "high"},
            {"category": "empty", "description": "   "},
        ]
        + [
            {"category": f"c{i}", "description": f"item-{i}", "frequency": i, "confidence": 0.5}
            for i in range(80)
        ],
    }
    return {
        "exists": True,
        "id": "profile_1",
        "userId": "user-1",
        "displayName": "tester",
        "userName": "tester",
        "userEmail": "owner@example.com",
        "version": 7,
        "createdAt": "2026-12-24T00:00:00Z",
        "lastAnalyzedAt": "2026-12-24T01:00:00Z",
        "totalPromptsAnalyzed": 100,
        "message": "internal note",
        "profileData": {
            "preferences": preferences,
            "patterns": {
                "total": 1,
                "returned": 1,
                "items": [{"category": "p", "description": "pattern"}],
            },
            "workflows": {
                "total": 1,
                "returned": 1,
                "items": [{"category": "w", "description": "workflow", "confidence": 0.5}],
            },
            "secrets": {"total": 1, "returned": 1, "items": [{"category": "x", "description": "drop me"}]},
        },
        "truncated": False,
    }


def test_memory_relay_profile_sanitizer_strict_types_bounds_and_secrets() -> None:
    from app.memory_relay import (
        MAX_PROFILE_DESCRIPTION_BYTES,
        MAX_PROFILE_ITEMS_PER_SECTION,
        sanitize_profile_data,
    )

    cleaned = sanitize_profile_data(_profile_bridge_payload())
    assert set(cleaned) == {"profileData", "truncated"}
    assert set(cleaned["profileData"]) == {"preferences", "patterns", "workflows"}
    assert "secrets" not in cleaned["profileData"]
    serialized = json.dumps(cleaned, ensure_ascii=False)
    for forbidden in (
        "owner@example.com",
        "user-1",
        "profile_1",
        "userId",
        "userEmail",
        "displayName",
        "hunter2",
        "sk-abcdefghijklmnop",
        "password=hunter2",
        "10.0.0.5",
        "192.168.10.20",
        "quoted-secret-value",
        "13800138000",
        "/home/xiaobo2010",
        "evidence",
        "drop me",
    ):
        assert forbidden not in serialized
    prefs = cleaned["profileData"]["preferences"]
    assert prefs["total"] == 60
    assert prefs["returned"] == len(prefs["items"]) <= MAX_PROFILE_ITEMS_PER_SECTION
    assert prefs["total"] > prefs["returned"]
    assert cleaned["truncated"] is True
    first = prefs["items"][0]
    assert first == {"category": "workflow", "description": "偏好中文回复", "frequency": 4, "confidence": 0.9}
    for item in prefs["items"]:
        assert set(item) <= {"category", "description", "frequency", "confidence"}
        assert isinstance(item["category"], str) and isinstance(item["description"], str)
        if "frequency" in item:
            assert isinstance(item["frequency"], int) and not isinstance(item["frequency"], bool)
        if "confidence" in item:
            assert isinstance(item["confidence"], (int, float)) and not isinstance(item["confidence"], bool)
        assert len(item["description"].encode("utf-8")) <= MAX_PROFILE_DESCRIPTION_BYTES
        assert "[redacted]" in item["description"] or item["description"].strip()
    assert cleaned["profileData"]["patterns"]["items"] == [{"category": "p", "description": "pattern"}]

    from app.memory_relay import RelayDataError

    with pytest.raises(RelayDataError):
        sanitize_profile_data({"profileData": []})
    with pytest.raises(RelayDataError):
        sanitize_profile_data({"profileData": {"preferences": {"items": "bad"}}})
    with pytest.raises(RelayDataError):
        sanitize_relay_data({"profileData": {"preferences": {"items": []}}, "id": "leak"}, RELAY_TAG)


def test_memory_relay_profile_tool_flow_and_tag_enforcement(settings: Settings) -> None:
    async def scenario() -> None:
        app, calls = _relay_app(settings)
        app.state.memory_relay = MemoryRelay(RELAY_TAG, request_timeout=2.0)
        db = app.state.db
        db.init_schema()
        try:
            _, memory_token = make_key(db, name="memory", scopes=["memory"])
            _, relay_token = make_key(db, name="relay", scopes=["memory_relay"])
            memory_headers = {"Authorization": f"Bearer {memory_token}"}
            relay_headers = {"Authorization": f"Bearer {relay_token}"}
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                ready = await ac.get("/v1/memory/relay/next", params={"wait": 0}, headers=relay_headers)
                assert ready.status_code == 204
                next_task = asyncio.create_task(
                    ac.get("/v1/memory/relay/next", params={"wait": 5}, headers=relay_headers)
                )
                await asyncio.sleep(0.02)
                call_task = asyncio.create_task(
                    ac.post(
                        "/v1/memory/mcp",
                        headers=memory_headers,
                        json=_tool_call("memory_profile", {"tag": RELAY_TAG}),
                    )
                )
                job = (await asyncio.wait_for(next_task, 2.0)).json()
                assert job["tool"] == "memory_profile"
                assert job["arguments"] == {}
                assert job["tag"] == RELAY_TAG

                reply_data = {
                    "profileData": {
                        "preferences": {
                            "total": 2,
                            "returned": 2,
                            "items": [
                                {"category": "a", "description": "keep me", "frequency": 1, "confidence": 0.5},
                                {"category": "b", "description": "mail boss@example.com", "frequency": 2},
                            ],
                        }
                    },
                    "truncated": False,
                }
                reply = await ac.post(
                    "/v1/memory/relay/reply",
                    headers=relay_headers,
                    json={"id": job["id"], "ok": True, "data": reply_data},
                )
                assert reply.status_code == 200
                call_resp = await asyncio.wait_for(call_task, 2.0)
                assert call_resp.status_code == 200
                result = call_resp.json()["result"]
                assert "isError" not in result
                data = json.loads(result["content"][0]["text"])
                assert set(data) == {"profileData", "truncated"}
                assert set(data["profileData"]) == {"preferences"}
                text = result["content"][0]["text"]
                assert "keep me" in text
                assert "boss@example.com" not in text

                for bad_args in (
                    {"tag": "opencode_project_other"},
                    {"user": "other"},
                    {"userId": "user-1"},
                    {"containerTag": RELAY_TAG},
                    {"projectPath": PROJECT_PATH},
                    {"includePrompts": False},
                ):
                    resp = await ac.post(
                        "/v1/memory/mcp",
                        headers=memory_headers,
                        json=_tool_call("memory_profile", bad_args),
                    )
                    assert resp.status_code == 200
                    assert resp.json()["error"]["code"] == -32602

                init = await ac.post("/v1/memory/mcp", headers=memory_headers, json=_init_call())
                assert "memory_profile" in init.json()["result"]["instructions"]
                assert calls == []
        finally:
            db.close()

    asyncio.run(scenario())


def test_script_profile_job_filter_and_budget(relay_script: Any, tmp_path: Path) -> None:
    cfg = _script_config(relay_script, tmp_path)
    job = {"id": "1" * 32, "tool": "memory_profile", "arguments": {"tag": RELAY_TAG}, "tag": RELAY_TAG}
    job_id, tool, arguments = relay_script.validate_job(cfg, job)
    assert job_id == "1" * 32 and tool == "memory_profile"
    assert arguments == {"tag": RELAY_TAG}
    bridge_payload = relay_script.build_bridge_payload(tool, arguments)
    assert bridge_payload["params"] == {"name": "memory_profile", "arguments": {"tag": RELAY_TAG}}
    for bad in (
        {**job, "arguments": {"tag": "opencode_project_other"}},
        {**job, "arguments": {"user": "other"}},
        {**job, "arguments": {"projectPath": PROJECT_PATH}},
        {**job, "arguments": {"includePrompts": False}},
        {**job, "arguments": {"query": "x"}},
    ):
        with pytest.raises(relay_script.RelayJobError):
            relay_script.validate_job(cfg, bad)

    cleaned = relay_script.filter_payload(_profile_bridge_payload(), cfg, "memory_profile")
    assert set(cleaned) == {"profileData", "truncated"}
    assert set(cleaned["profileData"]) == {"preferences", "patterns", "workflows"}
    serialized = json.dumps(cleaned, ensure_ascii=False)
    for forbidden in (
        "owner@example.com",
        "user-1",
        "profile_1",
        "userId",
        "hunter2",
        "sk-abcdefghijklmnop",
        "10.0.0.5",
        "192.168.10.20",
        "quoted-secret-value",
        "13800138000",
        "/home/xiaobo2010",
        "evidence",
    ):
        assert forbidden not in serialized
    prefs = cleaned["profileData"]["preferences"]
    assert prefs["returned"] <= relay_script.MAX_PROFILE_ITEMS_PER_SECTION
    assert cleaned["truncated"] is True
    assert len(json.dumps(cleaned, ensure_ascii=False).encode("utf-8")) <= relay_script.MAX_PROFILE_BYTES

    def fake_call_bridge(config: Any, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        assert tool_name == "memory_profile"
        assert args == {"tag": RELAY_TAG}
        return _profile_bridge_payload()

    original = relay_script.call_bridge
    relay_script.call_bridge = fake_call_bridge
    try:
        reply = relay_script.process_job(cfg, job)
    finally:
        relay_script.call_bridge = original
    assert reply["ok"] is True
    assert set(reply["data"]) == {"profileData", "truncated"}
    assert "owner@example.com" not in json.dumps(reply, ensure_ascii=False)


def test_script_search_list_utf8_budget_and_sensitive_redaction(
    relay_script: Any, tmp_path: Path
) -> None:
    cfg = _script_config(relay_script, tmp_path)
    multibyte = "中" * 3000
    payload = {
        "items": [
            _item("mem_big", content="a" * 10000),
            _item("mem_utf8", content=multibyte),
            _item("mem_secret", content="contact owner@example.com token=supersecret sk-abcdefghijklmnop 10.0.0.5"),
        ],
        "total": 3,
        "page": 1,
        "pageSize": 20,
        "totalPages": 1,
    }
    filtered = relay_script.filter_payload(payload, cfg, "memory_list")
    big = filtered["items"][0]["content"]
    assert len(big.encode("utf-8")) <= relay_script.MAX_CONTENT_BYTES
    utf8 = filtered["items"][1]["content"]
    assert len(utf8.encode("utf-8")) <= relay_script.MAX_CONTENT_BYTES
    assert utf8 and set(utf8) == {"中"}
    secret = filtered["items"][2]["content"]
    for forbidden in ("owner@example.com", "supersecret", "sk-abcdefghijklmnop", "10.0.0.5"):
        assert forbidden not in secret
    assert "[redacted]" in secret

    many = {
        "items": [_item(f"mem_{i:03d}", content="x" * 4000) for i in range(50)],
        "total": 50,
        "page": 1,
        "pageSize": 50,
        "totalPages": 1,
    }
    bounded = relay_script.filter_payload(many, cfg, "memory_search")
    assert len(json.dumps(bounded, ensure_ascii=False).encode("utf-8")) <= relay_script.MAX_RESULT_BYTES
    assert all(len(item["content"].encode("utf-8")) <= relay_script.MAX_CONTENT_BYTES for item in bounded["items"])


def _large_profile_bridge_payload() -> dict[str, Any]:
    preferences = [
        {
            "category": f"pref-{i}",
            "description": f"偏好说明 {i} " + "内容" * 100,
            "frequency": i + 1,
            "confidence": 0.5,
        }
        for i in range(50)
    ]
    patterns = [
        {
            "category": f"pattern-{i}",
            "description": f"模式说明 {i} " + "重复" * 100,
            "frequency": i + 1,
            "confidence": 0.4,
        }
        for i in range(35)
    ]
    workflows = [
        {
            "description": "端到端工作流 " + "流程" * 100,
            "frequency": 3,
            "confidence": 0.8,
        }
    ]
    return {
        "exists": True,
        "id": "profile_big",
        "userId": "user-big",
        "profileData": {
            "preferences": {"total": 50, "returned": 50, "items": preferences},
            "patterns": {"total": 35, "returned": 35, "items": patterns},
            "workflows": {"total": 1, "returned": 1, "items": workflows},
        },
        "truncated": False,
    }


def test_large_profile_keeps_workflows_without_category_and_trims_fair(
    relay_script: Any, tmp_path: Path
) -> None:
    from app.memory_relay import MAX_PROFILE_BYTES, MAX_PROFILE_ITEMS_PER_SECTION, sanitize_profile_data

    raw = _large_profile_bridge_payload()
    cfg = _script_config(relay_script, tmp_path)
    gateway = sanitize_profile_data(raw)
    scripted = relay_script.filter_payload(raw, cfg, "memory_profile")
    for cleaned in (gateway, scripted):
        sections = cleaned["profileData"]
        assert set(sections) == {"preferences", "patterns", "workflows"}
        for name in ("preferences", "patterns", "workflows"):
            assert sections[name]["items"], name
        assert len(sections["preferences"]["items"]) <= MAX_PROFILE_ITEMS_PER_SECTION
        assert len(sections["patterns"]["items"]) <= MAX_PROFILE_ITEMS_PER_SECTION
        assert len(sections["workflows"]["items"]) == 1
        workflow = sections["workflows"]["items"][0]
        assert "category" not in workflow
        assert set(workflow) == {"description", "frequency", "confidence"}
        assert isinstance(workflow["description"], str)
        assert isinstance(workflow["frequency"], int)
        assert isinstance(workflow["confidence"], float)
        assert cleaned["truncated"] is True
        assert len(json.dumps(cleaned, ensure_ascii=False).encode("utf-8")) <= MAX_PROFILE_BYTES
    prefs_count = gateway["profileData"]["preferences"]["returned"]
    patterns_count = gateway["profileData"]["patterns"]["returned"]
    assert prefs_count < 50 and patterns_count < 35
    assert abs(prefs_count - patterns_count) <= 1
    assert gateway["profileData"]["preferences"]["total"] == 50
    assert gateway["profileData"]["patterns"]["total"] == 35
    assert gateway["profileData"]["workflows"]["total"] == 1
