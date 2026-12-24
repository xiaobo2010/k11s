from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MCP_DIR = ROOT / "mcp" / "k11s-mcp"
if str(MCP_DIR) not in sys.path:
    sys.path.insert(0, str(MCP_DIR))

import mcp_transport
import remote_tools


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("K11S_BASE_URL", "http://127.0.0.1:1")
    for name in (
        "K11S_API_KEY_FILE",
        "K11S_API_KEY",
        "K11S_MEMORY_TOKEN",
        "K11S_MEMORY_MCP_URL",
        "K11S_AGY_MCP_URL",
        "K11S_MEMORY_PROJECT_ALIASES",
        "K11S_AGY_KEY_FILE",
        "K11S_AGY_API_KEY_FILE",
        "K11S_DISPATCHER_KEY_FILE",
        "K11S_DISPATCHER_API_KEY_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    mcp_transport.SESSIONS.clear()
    yield


class FakeResponse:
    def __init__(self, status=200, headers=None, body=b"", lines=None):
        self.status = status
        self.headers = dict(headers or {})
        self._body = body
        self._pos = 0
        self._lines = list(lines or [])
        self.initial_lines = len(self._lines)
        self.lines_read = 0
        self.closed = False

    def getheaders(self):
        return list(self.headers.items())

    def readline(self, limit=-1):
        self.lines_read += 1
        if not self._lines:
            return b""
        line = self._lines.pop(0)
        if limit is not None and limit > 0 and len(line) > limit:
            self._lines.insert(0, line[limit:])
            return line[:limit]
        return line

    def read(self, amt=None):
        if amt is None:
            data = self._body[self._pos:]
            self._pos = len(self._body)
            return data
        data = self._body[self._pos:self._pos + amt]
        self._pos += len(data)
        return data

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, responses):
        self._responses = list(responses)
        self.requests = []
        self.closed = False

    def request(self, method, path, body=None, headers=None):
        self.requests.append(
            {
                "method": method,
                "path": path,
                "body": json.loads(body.decode("utf-8")) if body else None,
                "headers": dict(headers or {}),
            }
        )

    def getresponse(self):
        assert self._responses, "unexpected http request"
        return self._responses.pop(0)

    def close(self):
        self.closed = True


def install_fake_connection(monkeypatch, responses, timeouts=None):
    conn = FakeConnection(responses)

    def factory(url, timeout):
        if timeouts is not None:
            timeouts.append(timeout)
        return conn

    monkeypatch.setattr(mcp_transport, "_open_connection", factory)
    return conn


def sse_response(events, session=None):
    headers = {"content-type": "text/event-stream"}
    if session:
        headers["mcp-session-id"] = session
    lines = []
    for event in events:
        if isinstance(event, bytes):
            lines.append(event)
        else:
            lines.append(("data: " + json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
            lines.append(b"\n")
    return FakeResponse(200, headers, lines=lines)


def json_response(payload, status=200):
    return FakeResponse(status, {"content-type": "application/json"}, body=json.dumps(payload).encode("utf-8"))


def empty_response(status=202):
    return FakeResponse(status, {}, body=b"")


def test_transport_sse_line_parse_id_match_notifications_and_session(monkeypatch):
    tool_event = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"content": [{"type": "text", "text": '{"ok": true}'}]},
    }
    lines = [
        b": keepalive\n",
        b"event: message\n",
        b'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{}}\n',
        b"\n",
        b'data: {"jsonrpc":"2.0","id":999,"result":{"wrong":true}}\n',
        b"\n",
        ("data: " + json.dumps(tool_event) + "\n").encode(),
        b"\n",
        b'data: {"jsonrpc":"2.0","id":1,"result":{"extra":true}}\n',
        b"\n",
    ]
    responses = [
        sse_response(
            [
                {"jsonrpc": "2.0", "method": "notifications/progress", "params": {}},
                {"jsonrpc": "2.0", "id": "__init__", "result": {"ok": True}},
            ],
            session="sess-1",
        ),
        empty_response(),
        FakeResponse(200, {"content-type": "text/event-stream"}, lines=lines),
    ]
    conn = install_fake_connection(monkeypatch, responses)
    url = "http://127.0.0.1:1/mcp"
    result = mcp_transport.mcp_call_tool(
        url,
        "memory_search",
        {"query": "hi"},
        token="tok",
        timeout=5,
        safe_retry=True,
    )
    assert result == {"ok": True}
    tool_requests = [item for item in conn.requests if item["body"].get("method") == "tools/call"]
    assert len(tool_requests) == 1
    assert tool_requests[0]["headers"]["Mcp-Session-Id"] == "sess-1"
    assert tool_requests[0]["headers"]["Authorization"] == "Bearer tok"
    assert mcp_transport.SESSIONS[url] == "sess-1"
    assert responses[0].closed is True
    sse_resp = responses[2]
    assert sse_resp.lines_read < sse_resp.initial_lines


def test_transport_404_rehandshake_only_safe_reads_once(monkeypatch):
    url = "http://127.0.0.1:1/mcp"
    responses = [
        sse_response([{"jsonrpc": "2.0", "id": "__init__", "result": {}}], session="s1"),
        empty_response(),
        FakeResponse(404, {"content-type": "text/html"}, body=b"<html>gone</html>"),
        sse_response([{"jsonrpc": "2.0", "id": "__init__", "result": {}}], session="s2"),
        empty_response(),
        sse_response(
            [{"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "ok"}]}}]
        ),
    ]
    conn = install_fake_connection(monkeypatch, responses)
    assert mcp_transport.mcp_call_tool(url, "memory_search", {"query": "x"}, timeout=5, safe_retry=True) == "ok"
    tool_requests = [item for item in conn.requests if item["body"].get("method") == "tools/call"]
    assert len(tool_requests) == 2
    assert tool_requests[0]["headers"]["Mcp-Session-Id"] == "s1"
    assert tool_requests[1]["headers"]["Mcp-Session-Id"] == "s2"
    assert mcp_transport.SESSIONS[url] == "s2"
    init_requests = [item for item in conn.requests if item["body"].get("method") == "initialize"]
    assert len(init_requests) == 2


def test_transport_404_never_retries_writes_or_repeats_retry(monkeypatch):
    url = "http://127.0.0.1:1/mcp"
    responses = [
        sse_response([{"jsonrpc": "2.0", "id": "__init__", "result": {}}], session="s1"),
        empty_response(),
        FakeResponse(404, {}, body=b"<html>secret-url</html>"),
    ]
    conn = install_fake_connection(monkeypatch, responses)
    with pytest.raises(mcp_transport.McpError) as excinfo:
        mcp_transport.mcp_call_tool(url, "memory_store", {"content": "x"}, timeout=5, safe_retry=False)
    assert excinfo.value.status == 404
    text = str(excinfo.value)
    assert "status=404" in text and "type=http" in text
    assert "<html>" not in text and "127.0.0.1" not in text
    assert len(conn.requests) == 3

    mcp_transport.SESSIONS.clear()
    responses2 = [
        sse_response([{"jsonrpc": "2.0", "id": "__init__", "result": {}}], session="s1"),
        empty_response(),
        FakeResponse(404, {}, body=b""),
        sse_response([{"jsonrpc": "2.0", "id": "__init__", "result": {}}], session="s2"),
        empty_response(),
        FakeResponse(404, {}, body=b""),
    ]
    conn2 = install_fake_connection(monkeypatch, responses2)
    with pytest.raises(mcp_transport.McpError):
        mcp_transport.mcp_call_tool(url, "memory_search", {"query": "x"}, timeout=5, safe_retry=True)
    assert len([item for item in conn2.requests if item["body"].get("method") == "initialize"]) == 2
    assert len([item for item in conn2.requests if item["body"].get("method") == "tools/call"]) == 2


def test_transport_wait_timeout_and_sanitized_errors(monkeypatch):
    assert mcp_transport.parse_wait_seconds("1m30s") == 90.0
    assert mcp_transport.coordinate_timeout(60, {"wait": "3m"}) == 210
    assert mcp_transport.coordinate_timeout(120, {"wait": "30s"}) == 120

    calls = []
    timeouts = []

    def fake_call(url, tool_name, arguments, **kwargs):
        calls.append((url, tool_name, arguments, kwargs))
        return {"ok": True}

    result = remote_tools.call_agy_tool(
        "agy_remote_wait",
        {"job_id": "j", "wait": "4m"},
        surface="local",
        agy_url="http://127.0.0.1:1/v1/agy/mcp",
        agy_cwd="/base",
        token_provider=lambda: "tok",
        error_cls=remote_tools.RemoteToolError,
        transport_call=fake_call,
    )
    assert result == {"ok": True}
    assert calls[-1][3]["timeout"] >= 240

    responses = [
        sse_response([{"jsonrpc": "2.0", "id": "__init__", "result": {}}], session="s1"),
        empty_response(),
        FakeResponse(200, {"content-type": "text/html"}, body=b"<html>sensitive-url</html>"),
    ]
    install_fake_connection(monkeypatch, responses, timeouts)
    with pytest.raises(mcp_transport.McpError) as excinfo:
        mcp_transport.mcp_call_tool("http://127.0.0.1:1/mcp", "memory_list", {}, timeout=5)
    text = str(excinfo.value)
    assert "type=json_error" in text
    assert "<html>" not in text and "sensitive" not in text and "127.0.0.1" not in text

    mcp_transport.SESSIONS.clear()
    responses2 = [FakeResponse(502, {"content-type": "text/html"}, body=b"<html>sensitive</html>")]
    install_fake_connection(monkeypatch, responses2)
    with pytest.raises(mcp_transport.McpError) as excinfo:
        mcp_transport.mcp_call_tool("http://127.0.0.1:1/mcp", "memory_list", {}, timeout=5)
    text2 = str(excinfo.value)
    assert "status=502" in text2 and "type=http" in text2
    assert "<html>" not in text2 and "sensitive" not in text2 and "127.0.0.1" not in text2

    mcp_transport.SESSIONS.clear()

    def broken_factory(url, timeout):
        raise OSError("sensitive-url")

    monkeypatch.setattr(mcp_transport, "_open_connection", broken_factory)
    with pytest.raises(mcp_transport.McpError) as excinfo:
        mcp_transport.mcp_call_tool("http://127.0.0.1:1/mcp", "memory_list", {}, timeout=5)
    text3 = str(excinfo.value)
    assert "type=OSError" in text3
    assert "sensitive" not in text3 and "127.0.0.1" not in text3

    mcp_transport.SESSIONS.clear()
    waits = []
    install_fake_connection(
        monkeypatch,
        [
            sse_response([{"jsonrpc": "2.0", "id": "__init__", "result": {}}], session="s1"),
            empty_response(),
            json_response({"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "done"}]}}),
        ],
        waits,
    )
    assert mcp_transport.mcp_call_tool("http://127.0.0.1:1/mcp", "agy_wait", {"job_id": "j", "wait": "4m"}, timeout=60) == "done"
    assert max(waits) >= 240


def test_surface_schema_instructions_and_no_education_copy():
    gpu = [{"name": "overview"}]
    workspace = [{"name": "ws_ok"}]
    local = remote_tools.surface_tools("local", gpu, workspace)
    local_names = [tool["name"] for tool in local]
    assert local_names[0] == "overview"
    assert "ws_ok" in local_names
    for name in remote_tools.MEMORY_TOOL_NAMES:
        assert name in local_names
    for name in remote_tools.AGY_REMOTE_TOOL_NAMES:
        assert name in local_names
    remote_tools_list = remote_tools.surface_tools("remote", gpu, workspace)
    assert [tool["name"] for tool in remote_tools_list] == ["memory_search", "memory_list", "memory_profile"]
    for tool in remote_tools_list:
        props = tool["inputSchema"]["properties"]
        assert "projectPath" not in props
        assert "tag" not in props
        assert "includePrompts" not in props
        assert tool["inputSchema"].get("additionalProperties") is False
    dispatcher = remote_tools.surface_tools("dispatcher", gpu, workspace)
    assert [tool["name"] for tool in dispatcher] == list(remote_tools.AGY_REMOTE_TOOL_NAMES)
    assert remote_tools.surface_tools("invalid", gpu, workspace) == []
    assert remote_tools.resolve_surface("remtoe")[0] == "invalid"
    assert remote_tools.resolve_surface(" Remote ")[0] == "remote"
    local_text = remote_tools.instructions("local")
    remote_text = remote_tools.instructions("remote")
    dispatcher_text = remote_tools.instructions("dispatcher")
    assert "Shared RTX 4090" in local_text
    assert "本机 bridge" in local_text and "不是跨机共享" in local_text
    assert "默认不得自动启用远端" in local_text
    assert "网络中断先查询原任务" in local_text and "禁止重复下发" in local_text
    assert "工具可见不代表服务就绪" in local_text
    assert "memory_search" in remote_text and "memory_list" in remote_text and "xiaobo2010" in remote_text
    assert "不写入" in remote_text and "不递归" in remote_text
    assert "默认不得自动启用远端" in remote_text
    assert "仅负责调度" in dispatcher_text
    assert "明确授权" in dispatcher_text and "禁止重复下发" in dispatcher_text
    assert "工具可见不代表服务就绪" in dispatcher_text
    blob = json.dumps(
        [remote_tools.MEMORY_TOOLS, remote_tools.REMOTE_MEMORY_TOOLS, remote_tools.AGY_REMOTE_TOOLS]
        + [{"instructions": remote_tools.instructions(surface)} for surface in ("local", "remote", "dispatcher", "invalid")],
        ensure_ascii=False,
    )
    assert "教育" not in blob
    assert "http://" not in blob and "https://" not in blob and "gpuapi" not in blob


def test_remote_arguments_defaults_rejections_and_local_store_project_path():
    aliases = remote_tools.memory_aliases()
    args = remote_tools.resolve_memory_project("memory_search", {"query": "q"}, surface="remote", aliases=aliases)
    assert args["tag"] == "opencode_project_11eb7869349d9949"
    calls = []
    provider_calls = []

    def fake_transport(url, tool_name, arguments, **kwargs):
        calls.append((url, tool_name, arguments, kwargs))
        return {"ok": True}

    def provider():
        provider_calls.append(True)
        return "mem-token"

    out = remote_tools.call_memory_tool(
        "memory_search",
        {"query": "q", "page": 1},
        surface="remote",
        memory_url="http://127.0.0.1:1/v1/memory/mcp",
        token_provider=provider,
        aliases=aliases,
        error_cls=remote_tools.RemoteToolError,
        transport_call=fake_transport,
    )
    assert out == {"ok": True}
    assert calls[-1][2]["tag"] == "opencode_project_11eb7869349d9949"
    assert calls[-1][3]["safe_retry"] is True
    for bad in ({"query": "x", "projectPath": "/x"}, {"query": "x", "tag": "t"}, {"query": "x", "includePrompts": False}, {"query": "x", "extra": 1}, {"content": "x"}):
        with pytest.raises(remote_tools.RemoteToolError):
            remote_tools.call_memory_tool(
                "memory_store" if "content" in bad else "memory_search",
                bad,
                surface="remote",
                memory_url="http://127.0.0.1:1/v1/memory/mcp",
                token_provider=provider,
                aliases=aliases,
                error_cls=remote_tools.RemoteToolError,
                transport_call=fake_transport,
            )
    assert len(calls) == 1
    assert len(provider_calls) == 1

    stored = remote_tools.prepare_memory_arguments(
        "memory_store",
        {"content": "x", "project": "xiaobo2010"},
        surface="local",
        aliases=aliases,
        error_cls=remote_tools.RemoteToolError,
    )
    assert stored["containerTag"] == "opencode_project_11eb7869349d9949"
    assert stored["projectPath"] == "/home/xiaobo2010"
    custom_aliases = dict(aliases)
    custom_aliases["xiaobo2010"] = "custom-tag"
    stored_custom = remote_tools.prepare_memory_arguments(
        "memory_store",
        {"content": "x", "project": "xiaobo2010"},
        surface="local",
        aliases=custom_aliases,
        error_cls=remote_tools.RemoteToolError,
    )
    assert stored_custom["containerTag"] == "custom-tag"
    assert "projectPath" not in stored_custom
    with pytest.raises(remote_tools.RemoteToolError):
        remote_tools.prepare_memory_arguments(
            "memory_store",
            {"content": "x"},
            surface="local",
            aliases=aliases,
            error_cls=remote_tools.RemoteToolError,
        )


def test_dispatcher_cwd_rules_and_local_defaults():
    calls = []

    def fake_transport(url, tool_name, arguments, **kwargs):
        calls.append((url, tool_name, arguments, kwargs))
        return {"ok": True}

    base = "/ssd/7a40/opencode-workspace"
    common = {
        "surface": "dispatcher",
        "agy_url": "http://127.0.0.1:1/v1/agy/mcp",
        "agy_cwd": base,
        "token_provider": lambda: "agy-token",
        "error_cls": remote_tools.RemoteToolError,
        "transport_call": fake_transport,
    }
    for bad_args in (
        {"prompt": "x"},
        {"prompt": "x", "cwd": "relative/path/work"},
        {"prompt": "x", "cwd": "/etc/task/work"},
        {"prompt": "x", "cwd": f"{base}/a/b/work"},
        {"prompt": "x", "cwd": f"{base}/../work"},
        {"prompt": "x", "cwd": f"{base}/task/other"},
        {"prompt": "x", "cwd": f"{base}/task/work", "dirs": ["/tmp"]},
        {"prompt": "x", "cwd": f"{base}/task/work", "dirs": []},
    ):
        with pytest.raises(remote_tools.RemoteToolError):
            remote_tools.call_agy_tool("agy_remote_run", bad_args, **common)
    assert calls == []

    remote_tools.call_agy_tool("agy_remote_run", {"prompt": "x", "cwd": f"{base}/task-1/work"}, **common)
    assert calls[-1][1] == "agy_run"
    assert calls[-1][2]["cwd"] == f"{base}/task-1/work"
    assert calls[-1][3]["token"] == "agy-token"
    assert calls[-1][3]["safe_retry"] is False
    with pytest.raises(remote_tools.RemoteToolError):
        remote_tools.call_agy_tool(
            "agy_remote_run_sync",
            {"prompt": "x", "cwd": f"{base}/task-1/work/.."},
            **common,
        )
    remote_tools.call_agy_tool("agy_remote_wait", {"job_id": "j", "wait": "5m"}, **common)
    assert calls[-1][1] == "agy_wait"
    assert calls[-1][3]["safe_retry"] is True
    assert calls[-1][3]["timeout"] >= 300
    remote_tools.call_agy_tool("agy_remote_cancel", {"job_id": "j"}, **common)
    assert calls[-1][3]["safe_retry"] is False

    local_common = dict(common)
    local_common["surface"] = "local"
    remote_tools.call_agy_tool("agy_remote_run", {"prompt": "x", "dirs": ["/tmp"]}, **local_common)
    assert calls[-1][2]["cwd"] == base


def test_load_api_key_file_only_uses_remote_env_file(monkeypatch, tmp_path):
    with pytest.raises(remote_tools.RemoteToolError) as excinfo:
        remote_tools.load_api_key_file()
    assert "K11S_API_KEY_FILE" in str(excinfo.value)
    monkeypatch.setenv("K11S_API_KEY", "admin-secret")
    agy_file = tmp_path / "agy-key"
    agy_file.write_text("agy-secret", encoding="utf-8")
    monkeypatch.setenv("K11S_AGY_KEY_FILE", str(agy_file))
    with pytest.raises(remote_tools.RemoteToolError) as excinfo:
        remote_tools.load_api_key_file()
    assert "admin-secret" not in str(excinfo.value)
    assert "agy-secret" not in str(excinfo.value)
    key_file = tmp_path / "api-key"
    key_file.write_text("api-secret\n", encoding="utf-8")
    monkeypatch.setenv("K11S_API_KEY_FILE", str(key_file))
    assert remote_tools.load_api_key_file() == "api-secret"
    monkeypatch.setenv("K11S_API_KEY_FILE", str(tmp_path / "missing"))
    with pytest.raises(remote_tools.RemoteToolError) as excinfo:
        remote_tools.load_api_key_file()
    assert "api-secret" not in str(excinfo.value)


def make_workspaces_stub(record):
    module = types.ModuleType("workspaces")

    def register(request_json, error_cls):
        record["request_json"] = request_json
        record["error_cls"] = error_cls

        def ws_ok(args):
            return request_json("POST", "/v1/workspaces/ping", {"x": 1})

        def ws_fail(args):
            return request_json("GET", "/v1/workspaces/fail")

        tools = [
            {"name": "ws_ok", "description": "ok", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "ws_fail", "description": "fail", "inputSchema": {"type": "object", "properties": {}}},
        ]
        return tools, {"ws_ok": ws_ok, "ws_fail": ws_fail}

    module.register = register
    return module


def load_server(name, surface, monkeypatch, workspaces_module):
    monkeypatch.setenv("K11S_SURFACE", surface)
    monkeypatch.setitem(sys.modules, "workspaces", workspaces_module)
    spec = importlib.util.spec_from_file_location(name, MCP_DIR / "server.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def tool_text(response):
    return response["result"]["content"][0]["text"]


def test_server_remote_and_dispatcher_surfaces(monkeypatch, tmp_path):
    key_file = tmp_path / "key"
    key_file.write_text("file-secret\n", encoding="utf-8")
    monkeypatch.setenv("K11S_API_KEY_FILE", str(key_file))
    monkeypatch.setenv("K11S_API_KEY", "admin-secret")
    remote_server = load_server("srv_remote_fix", "remote", monkeypatch, None)
    assert [tool["name"] for tool in remote_server._surface_tools()] == ["memory_search", "memory_list", "memory_profile"]
    for tool in remote_server._surface_tools():
        props = tool["inputSchema"]["properties"]
        assert "projectPath" not in props and "tag" not in props and "includePrompts" not in props
    init = remote_server._handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert "remote" in init["result"]["instructions"]
    assert "教育" not in init["result"]["instructions"]

    calls = []

    def fake_call(url, tool_name, arguments, **kwargs):
        calls.append({"url": url, "tool_name": tool_name, "arguments": arguments, **kwargs})
        return {"ok": True}

    monkeypatch.setattr(mcp_transport, "mcp_call_tool", fake_call)
    ok = remote_server._handle(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "memory_search", "arguments": {"query": "hi"}},
        }
    )
    assert not ok["result"]["isError"]
    assert calls[-1]["url"] == "http://127.0.0.1:1/v1/memory/mcp"
    assert calls[-1]["arguments"]["tag"] == "opencode_project_11eb7869349d9949"
    assert calls[-1]["token"] == "file-secret"
    assert calls[-1]["safe_retry"] is True

    rejected = remote_server._handle(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "memory_search", "arguments": {"query": "hi", "projectPath": "/x"}},
        }
    )
    assert rejected["result"]["isError"]
    assert len(calls) == 1
    rejected_store = remote_server._handle(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "memory_store", "arguments": {"content": "x"}},
        }
    )
    assert rejected_store["result"]["isError"]
    assert len(calls) == 1

    dispatcher_server = load_server("srv_dispatcher_fix", "dispatcher", monkeypatch, None)
    names = [tool["name"] for tool in dispatcher_server._surface_tools()]
    assert names == list(remote_tools.AGY_REMOTE_TOOL_NAMES)
    init2 = dispatcher_server._handle({"jsonrpc": "2.0", "id": 5, "method": "initialize", "params": {}})
    assert "dispatcher" in init2["result"]["instructions"]
    assert "教育" not in init2["result"]["instructions"]
    no_cwd = dispatcher_server._handle(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "agy_remote_run", "arguments": {"prompt": "x"}},
        }
    )
    assert no_cwd["result"]["isError"]
    assert len(calls) == 1
    valid_cwd = f"{dispatcher_server.AGY_REMOTE_CWD}/task-a/work"
    with_cwd = dispatcher_server._handle(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "agy_remote_run", "arguments": {"prompt": "x", "cwd": valid_cwd}},
        }
    )
    assert not with_cwd["result"]["isError"]
    assert calls[-1]["tool_name"] == "agy_run"
    assert calls[-1]["arguments"]["cwd"] == valid_cwd
    assert calls[-1]["token"] == "file-secret"
    assert calls[-1]["safe_retry"] is False
    rejected_memory = dispatcher_server._handle(
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {"name": "memory_search", "arguments": {"query": "x"}},
        }
    )
    assert rejected_memory["result"]["isError"]

    monkeypatch.delenv("K11S_API_KEY_FILE", raising=False)
    monkeypatch.delenv("K11S_AGY_KEY_FILE", raising=False)
    no_key = dispatcher_server._handle(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {"name": "agy_remote_models", "arguments": {}},
        }
    )
    assert no_key["result"]["isError"]
    assert "admin-secret" not in tool_text(no_key)
    no_key_remote = remote_server._handle(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "memory_list", "arguments": {}},
        }
    )
    assert no_key_remote["result"]["isError"]
    assert "admin-secret" not in tool_text(no_key_remote)


def test_server_invalid_surface_fails_closed(monkeypatch):
    server = load_server("srv_invalid_fix", "remtoe", monkeypatch, None)
    assert server._surface_tools() == []
    init = server._handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert "K11S_SURFACE" in init["result"]["instructions"]
    call = server._handle(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "overview", "arguments": {}},
        }
    )
    assert call["result"]["isError"]


def test_server_local_workspace_wiring_and_missing_module(monkeypatch):
    record = {}
    server = load_server("srv_local_fix", "local", monkeypatch, make_workspaces_stub(record))
    assert record["error_cls"] is server.ToolError
    names = [tool["name"] for tool in server._surface_tools()]
    assert "overview" in names and "api" in names and "acemusic_library" in names
    assert "ws_ok" in names and "ws_fail" in names
    for name in remote_tools.MEMORY_TOOL_NAMES:
        assert name in names
    for name in remote_tools.AGY_REMOTE_TOOL_NAMES:
        assert name in names

    api_calls = []

    def fake_api_json(method, path, query=None, body=None, headers=None, timeout=60):
        api_calls.append({"method": method, "path": path, "body": body})
        if path.endswith("/fail"):
            raise server.ToolError("boom")
        return {"status": "ok"}

    monkeypatch.setattr(server, "api_json", fake_api_json)
    ok = server._handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "ws_ok", "arguments": {}},
        }
    )
    assert not ok["result"]["isError"]
    assert json.loads(tool_text(ok))["status"] == "ok"
    assert api_calls[0] == {"method": "POST", "path": "/v1/workspaces/ping", "body": {"x": 1}}
    fail = server._handle(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "ws_fail", "arguments": {}},
        }
    )
    assert fail["result"]["isError"]
    assert "boom" in tool_text(fail)
    with pytest.raises(ImportError):
        load_server("srv_local_missing_ws_fix", "local", monkeypatch, None)


def test_surface_tool_counts_and_remote_profile_contract():
    gpu = [{"name": f"gpu_{i}"} for i in range(19)]
    workspace = [{"name": f"ws_{i}"} for i in range(5)]
    local = remote_tools.surface_tools("local", gpu, workspace)
    dispatcher = remote_tools.surface_tools("dispatcher", gpu, workspace)
    remote = remote_tools.surface_tools("remote", gpu, workspace)
    assert len(local) == 40
    assert len(dispatcher) == 9
    assert len(remote) == 3
    assert [tool["name"] for tool in remote] == ["memory_search", "memory_list", "memory_profile"]
    profile = remote[2]
    assert profile["inputSchema"]["properties"] == {
        "project": remote_tools._MEMORY_EXTRA_PROPS["project"]
    }
    assert profile["inputSchema"]["additionalProperties"] is False
    remote_text = remote_tools.instructions("remote")
    assert "memory_profile" in remote_text
    assert "preferences/patterns/workflows" in remote_text
    assert "本机用户全局精简画像" in remote_text
    assert "非项目专属" in remote_text
    assert "不可选择用户" in remote_text
    assert "自动捕获与画像更新由本机完成" in remote_text
    assert "远端无写权限" in remote_text
    dispatcher_text = remote_tools.instructions("dispatcher")
    assert "ocgo 不得外派" in dispatcher_text
    assert "远端无写权限" in dispatcher_text


def test_remote_profile_arguments_bound_to_single_project():
    aliases = remote_tools.memory_aliases()
    calls = []

    def fake_transport(url, tool_name, arguments, **kwargs):
        calls.append((url, tool_name, arguments, kwargs))
        return {"profileData": {}, "truncated": False}

    out = remote_tools.call_memory_tool(
        "memory_profile",
        {},
        surface="remote",
        memory_url="http://127.0.0.1:1/v1/memory/mcp",
        token="mem-token",
        aliases=aliases,
        error_cls=remote_tools.RemoteToolError,
        transport_call=fake_transport,
    )
    assert out == {"profileData": {}, "truncated": False}
    assert calls[-1][1] == "memory_profile"
    assert calls[-1][2] == {"tag": "opencode_project_11eb7869349d9949"}
    assert calls[-1][3]["safe_retry"] is True

    remote_tools.call_memory_tool(
        "memory_profile",
        {"project": "xiaobo2010"},
        surface="remote",
        memory_url="http://127.0.0.1:1/v1/memory/mcp",
        token="mem-token",
        aliases=aliases,
        error_cls=remote_tools.RemoteToolError,
        transport_call=fake_transport,
    )
    assert calls[-1][2] == {"tag": "opencode_project_11eb7869349d9949"}

    for bad_args in (
        {"user": "other"},
        {"userId": "user-1"},
        {"tag": "opencode_project_other"},
        {"projectPath": "/home/xiaobo2010"},
        {"containerTag": "opencode_project_other"},
        {"includePrompts": False},
    ):
        with pytest.raises(remote_tools.RemoteToolError):
            remote_tools.call_memory_tool(
                "memory_profile",
                bad_args,
                surface="remote",
                memory_url="http://127.0.0.1:1/v1/memory/mcp",
                token="mem-token",
                aliases=aliases,
                error_cls=remote_tools.RemoteToolError,
                transport_call=fake_transport,
            )
    with pytest.raises(remote_tools.RemoteToolError):
        remote_tools.call_memory_tool(
            "memory_profile",
            {"project": "unknown"},
            surface="remote",
            memory_url="http://127.0.0.1:1/v1/memory/mcp",
            token="mem-token",
            aliases=aliases,
            error_cls=remote_tools.RemoteToolError,
            transport_call=fake_transport,
        )
    assert len(calls) == 2
