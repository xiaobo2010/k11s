from __future__ import annotations

import ast
import importlib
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

import agy_capture
import mcp_transport
import remote_tools


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("K11S_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.delenv("K11S_AGY_CAPTURE", raising=False)
    monkeypatch.delenv("K11S_AGY_CAPTURE_LEDGER", raising=False)
    monkeypatch.delenv("K11S_MEMORY_TOKEN", raising=False)
    monkeypatch.delenv("K11S_API_KEY", raising=False)
    monkeypatch.delenv("K11S_API_KEY_FILE", raising=False)
    mcp_transport.SESSIONS.clear()
    yield
    mcp_transport.SESSIONS.clear()


def _ledger_file():
    return agy_capture.ledger_path()


def _ledger():
    return json.loads(_ledger_file().read_text(encoding="utf-8"))


class FakeResponse:
    def __init__(self, status=200, headers=None, body=b""):
        self.status = status
        self.headers = dict(headers or {})
        self._body = body
        self._pos = 0
        self.closed = False

    def getheaders(self):
        return list(self.headers.items())

    def readline(self, limit=-1):
        return b""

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
        pass


def _json_response(payload):
    return FakeResponse(200, {"content-type": "application/json"}, body=json.dumps(payload).encode("utf-8"))


def _empty_response():
    return FakeResponse(202, {}, body=b"")


def _install_connection(monkeypatch, responses):
    conn = FakeConnection(responses)
    monkeypatch.setattr(mcp_transport, "_open_connection", lambda url, timeout: conn)
    return conn


def _terminal_result(job_id="job-123", state="done", **extra):
    payload = {
        "job_id": job_id,
        "state": state,
        "result": "SECRET-OUTPUT-TEXT",
        "partial": True,
        "elapsed": "12.5s",
        "conversation_id": "conversation-secret-1",
        "cwd": "/ssd/7a40/opencode-workspace/task/work",
        "error": "SECRET-ERROR-DETAIL",
        "failure_reason": "quota_exhausted",
    }
    payload.update(extra)
    return payload


def test_capture_writes_structured_memory_store_message(monkeypatch):
    monkeypatch.setenv("K11S_AGY_CAPTURE", "1")
    responses = [
        _json_response({"jsonrpc": "2.0", "id": "__init__", "result": {}}),
        _empty_response(),
        _json_response(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "success": True,
                                    "id": "mem_abc123",
                                    "containerTag": "opencode_project_x",
                                    "projectPath": "/home/xiaobo2010",
                                }
                            ),
                        }
                    ]
                },
            }
        ),
    ]
    conn = _install_connection(monkeypatch, responses)
    result = _terminal_result(state="failed")
    captured = agy_capture.maybe_capture(
        "agy_remote_status",
        {"job_id": "job-123"},
        result,
        surface="local",
    )
    assert captured is True
    calls = [item for item in conn.requests if item["body"].get("method") == "tools/call"]
    assert len(calls) == 1
    call = calls[0]
    assert call["path"] == "/mcp"
    assert call["body"]["params"]["name"] == "memory_store"
    args = call["body"]["params"]["arguments"]
    assert set(args) == {"content", "projectPath", "tags"}
    assert args["projectPath"] == "/home/xiaobo2010"
    assert args["tags"] == ["k11s", "agy_remote", "task_summary"]
    content = args["content"]
    digest = agy_capture.job_digest("job-123")
    assert f"job_digest: {digest}" in content
    assert "job_id" not in content and "job-123" not in content
    assert "job_id" not in json.dumps(args, ensure_ascii=False)
    assert "job-123" not in _ledger_file().read_text(encoding="utf-8")
    assert "tool: agy_remote_status" in content
    assert "state: failed" in content
    assert "result_present: true" in content
    assert "partial: true" in content
    assert "elapsed: 12.5s" in content
    assert "failure_reason: quota_exhausted" in content
    for forbidden in (
        "SECRET-OUTPUT-TEXT",
        "SECRET-ERROR-DETAIL",
        "conversation-secret-1",
        "/ssd/7a40",
        "conversation_id",
    ):
        assert forbidden not in content
        assert forbidden not in json.dumps(args, ensure_ascii=False)
    entries = _ledger()["jobs"]
    assert list(entries) == [digest]
    entry = entries[digest]
    assert entry["status"] == "stored"
    assert entry["memory_id"] == "mem_abc123"
    assert entry["job_digest"] == digest
    assert "job_id" not in entry
    assert entry["attempts"] == 1


def test_capture_only_terminal_structured_results_for_all_tools(monkeypatch):
    calls = []

    def fake_transport(url, tool_name, arguments, **kwargs):
        calls.append((url, tool_name, arguments, kwargs))
        return {"success": True, "id": "mem_x"}

    monkeypatch.setenv("K11S_AGY_CAPTURE", "1")
    skipped = [
        ("agy_remote_status", {"job_id": "j1"}, {"job_id": "j1", "state": "running"}),
        ("agy_remote_wait", {"job_id": "j1"}, {"job_id": "j1", "state": "unknown"}),
        ("agy_remote_run", {"prompt": "secret"}, {"job_id": "j1", "state": "running", "note": "still running"}),
        ("agy_remote_status", {"job_id": "j1"}, "not-a-dict"),
        ("agy_remote_status", {"job_id": "j1"}, {"state": "done"}),
        ("agy_remote_status", {"job_id": "j1"}, {"job_id": "../secret", "state": "done"}),
        ("agy_remote_status", {"job_id": "j1"}, {"job_id": "j1\n", "state": "done"}),
        ("agy_remote_status", {"job_id": "j1"}, {"job_id": "j1", "state": "DONE"}),
        ("agy_remote_usage", {"job_id": "j1"}, {"job_id": "j1", "state": "done"}),
        ("agy_remote_cancel", {"job_id": "j1"}, {"state": "running"}),
        ("agy_remote_status", {"job_id": "other"}, {"job_id": "j1", "state": "done"}),
    ]
    for tool_name, arguments, result in skipped:
        assert agy_capture.maybe_capture(tool_name, arguments, result, surface="local", transport_call=fake_transport) is False
    assert calls == []
    assert not _ledger_file().exists()

    accepted = [
        ("agy_remote_run", {"prompt": "secret"}, {"job_id": "job-run", "state": "done"}),
        ("agy_remote_run_sync", {"prompt": "secret"}, {"job_id": "job-sync", "state": "done"}),
        ("agy_remote_status", {"job_id": "job-status"}, {"job_id": "job-status", "state": "done"}),
        ("agy_remote_wait", {"job_id": "job-wait"}, {"job_id": "job-wait", "state": "cancelled"}),
        ("agy_remote_cancel", {"job_id": "job-cancel"}, {"state": "cancelled"}),
    ]
    for tool_name, arguments, result in accepted:
        assert agy_capture.maybe_capture(tool_name, arguments, result, surface="local", transport_call=fake_transport) is True
    assert len(calls) == 5
    assert [call[2]["content"].splitlines()[1] for call in calls] == [
        f"job_digest: {agy_capture.job_digest('job-run')}",
        f"job_digest: {agy_capture.job_digest('job-sync')}",
        f"job_digest: {agy_capture.job_digest('job-status')}",
        f"job_digest: {agy_capture.job_digest('job-wait')}",
        f"job_digest: {agy_capture.job_digest('job-cancel')}",
    ]
    ledger_text = _ledger_file().read_text(encoding="utf-8")
    for raw_job_id in ("job-run", "job-sync", "job-status", "job-wait", "job-cancel"):
        assert raw_job_id not in ledger_text
        assert all(raw_job_id not in json.dumps(call[2], ensure_ascii=False) for call in calls)
    assert all(call[0] == "http://127.0.0.1:4748/mcp" for call in calls)
    assert all(call[1] == "memory_store" for call in calls)
    assert all(call[3] == {"timeout": 5, "safe_retry": False} for call in calls)


def test_duplicate_and_cross_reload_never_replays(monkeypatch):
    monkeypatch.setenv("K11S_AGY_CAPTURE", "1")
    calls = []

    def fake_transport(url, tool_name, arguments, **kwargs):
        calls.append(arguments)
        return {"success": True, "id": "mem_1"}

    result = _terminal_result(job_id="job-dup", state="done")
    assert agy_capture.maybe_capture("agy_remote_status", {"job_id": "job-dup"}, result, surface="local", transport_call=fake_transport) is True
    assert agy_capture.maybe_capture("agy_remote_wait", {"job_id": "job-dup"}, result, surface="local", transport_call=fake_transport) is False
    assert len(calls) == 1

    importlib.reload(agy_capture)
    assert agy_capture.maybe_capture("agy_remote_status", {"job_id": "job-dup"}, result, surface="dispatcher", transport_call=fake_transport) is False
    assert len(calls) == 1
    entries = list(_ledger()["jobs"].values())
    assert len(entries) == 1
    assert entries[0]["status"] == "stored"
    assert entries[0]["attempts"] == 1
    assert "job-dup" not in _ledger_file().read_text(encoding="utf-8")


def test_capture_failure_is_recorded_sanitized_and_not_replayed(monkeypatch):
    monkeypatch.setenv("K11S_AGY_CAPTURE", "1")
    attempts = []

    def broken_transport(url, tool_name, arguments, **kwargs):
        attempts.append(arguments)
        raise mcp_transport.McpError("MCP 请求失败: secret-token-value status=503 type=http", status=503)

    result = _terminal_result(job_id="job-offline", state="done")
    assert agy_capture.maybe_capture("agy_remote_status", {"job_id": "job-offline"}, result, surface="local", transport_call=broken_transport) is False
    assert len(attempts) == 1
    assert result["state"] == "done"
    entries = list(_ledger()["jobs"].values())
    assert len(entries) == 1
    entry = entries[0]
    assert entry["status"] == "failed"
    assert entry["error"] == "McpError:status=503"
    assert "secret-token-value" not in json.dumps(entry, ensure_ascii=False)
    assert "job-offline" not in _ledger_file().read_text(encoding="utf-8")
    assert agy_capture.maybe_capture("agy_remote_status", {"job_id": "job-offline"}, result, surface="local", transport_call=broken_transport) is False
    assert len(attempts) == 1


def test_invalid_receipt_marked_failed_and_not_replayed(monkeypatch):
    monkeypatch.setenv("K11S_AGY_CAPTURE", "1")
    receipts = [
        ("job-r1", "plain-string"),
        ("job-r2", None),
        ("job-r3", {"id": "mem_1"}),
        ("job-r4", {"success": True}),
        ("job-r5", {"success": True, "id": ""}),
        ("job-r6", {"success": True, "id": "   "}),
        ("job-r7", {"success": True, "id": 123}),
        ("job-r8", {"success": "true", "id": "mem_1"}),
        ("job-r9", {"success": False, "id": "mem_1"}),
        ("job-r10", {"success": True, "id": "mem 1"}),
    ]
    for job_id, receipt in receipts:
        attempts = []

        def fake_transport(url, tool_name, arguments, receipt=receipt, attempts=attempts, **kwargs):
            attempts.append(arguments)
            return receipt

        result = _terminal_result(job_id=job_id, state="done")
        assert agy_capture.maybe_capture("agy_remote_status", {"job_id": job_id}, result, surface="local", transport_call=fake_transport) is False
        assert len(attempts) == 1
        digest = agy_capture.job_digest(job_id)
        entry = _ledger()["jobs"][digest]
        assert entry["status"] == "failed"
        assert entry["error"] == "invalid_receipt"
        assert "memory_id" not in entry
        assert agy_capture.maybe_capture("agy_remote_status", {"job_id": job_id}, result, surface="local", transport_call=fake_transport) is False
        assert len(attempts) == 1
        assert job_id not in json.dumps(entry, ensure_ascii=False)


def test_unexpected_exception_never_escapes(monkeypatch):
    monkeypatch.setenv("K11S_AGY_CAPTURE", "1")

    def exploding_transport(url, tool_name, arguments, **kwargs):
        raise RuntimeError("boom secret")

    result = _terminal_result(job_id="job-boom", state="cancelled")
    assert agy_capture.maybe_capture("agy_remote_wait", {"job_id": "job-boom"}, result, surface="local", transport_call=exploding_transport) is False
    assert _ledger()["jobs"][agy_capture.job_digest("job-boom")]["status"] == "failed"


def test_corrupt_ledger_skips_without_sending_or_overwriting(monkeypatch):
    monkeypatch.setenv("K11S_AGY_CAPTURE", "1")
    path = _ledger_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{broken json", encoding="utf-8")
    calls = []

    def fake_transport(url, tool_name, arguments, **kwargs):
        calls.append(arguments)
        return {"success": True, "id": "mem_1"}

    result = _terminal_result(job_id="job-corrupt", state="done")
    assert agy_capture.maybe_capture("agy_remote_status", {"job_id": "job-corrupt"}, result, surface="local", transport_call=fake_transport) is False
    assert calls == []
    assert path.read_text(encoding="utf-8") == "{broken json"
    diag = path.parent / "agy_capture_errors.jsonl"
    records = [json.loads(line) for line in diag.read_text(encoding="utf-8").splitlines()]
    assert records[-1]["event"] == "ledger_corrupt"
    assert records[-1]["code"] == "JSONDecodeError"


def test_redaction_and_unknown_failure_reason(monkeypatch):
    monkeypatch.setenv("K11S_AGY_CAPTURE", "1")
    calls = []

    def fake_transport(url, tool_name, arguments, **kwargs):
        calls.append(arguments)
        return {"success": True, "id": "mem_1"}

    secret_prompt = "PROMPT-PRIVATE-CONTENT-42"
    result = {
        "job_id": "job-redact",
        "state": "failed",
        "result": "OUTPUT-PRIVATE-CONTENT-99",
        "error": "ERROR-PRIVATE-CONTENT /home/xiaobo2010/secret",
        "failure_reason": "PRIVATE-REASON-TOKEN",
        "conversation_id": "SESSION-PRIVATE-ID",
        "cwd": "/ssd/7a40/opencode-workspace/private-task/work",
        "model": "PRIVATE-MODEL",
        "partial": "yes",
        "elapsed": "SECRET-ELAPSED-PATH",
    }
    assert agy_capture.maybe_capture(
        "agy_remote_run",
        {"prompt": secret_prompt, "cwd": "/ssd/7a40/opencode-workspace/private-task/work"},
        result,
        surface="local",
        transport_call=fake_transport,
    ) is True
    content = calls[0]["content"]
    assert "failure_reason: other" in content
    assert "partial: false" in content
    assert "elapsed:" not in content
    blob = content + json.dumps(calls[0], ensure_ascii=False) + _ledger_file().read_text(encoding="utf-8")
    for secret in (
        "job-redact",
        secret_prompt,
        "OUTPUT-PRIVATE-CONTENT-99",
        "ERROR-PRIVATE-CONTENT",
        "PRIVATE-REASON-TOKEN",
        "SESSION-PRIVATE-ID",
        "PRIVATE-MODEL",
        "SECRET-ELAPSED-PATH",
        "/ssd/7a40",
        "/home/xiaobo2010/secret",
    ):
        assert secret not in blob


def test_default_off_and_surface_restriction(monkeypatch):
    calls = []

    def fake_transport(url, tool_name, arguments, **kwargs):
        calls.append(arguments)
        return {"success": True, "id": "mem_1"}

    result = _terminal_result(job_id="job-off", state="done")
    assert agy_capture.maybe_capture("agy_remote_status", {"job_id": "job-off"}, result, surface="local", transport_call=fake_transport) is False
    monkeypatch.setenv("K11S_AGY_CAPTURE", "0")
    assert agy_capture.maybe_capture("agy_remote_status", {"job_id": "job-off"}, result, surface="local", transport_call=fake_transport) is False
    monkeypatch.setenv("K11S_AGY_CAPTURE", "true")
    assert agy_capture.maybe_capture("agy_remote_status", {"job_id": "job-off"}, result, surface="local", transport_call=fake_transport) is False
    monkeypatch.setenv("K11S_AGY_CAPTURE", "1")
    assert agy_capture.maybe_capture("agy_remote_status", {"job_id": "job-off"}, result, surface="remote", transport_call=fake_transport) is False
    assert agy_capture.maybe_capture("agy_remote_status", {"job_id": "job-off"}, result, surface="other", transport_call=fake_transport) is False
    assert calls == []
    assert not _ledger_file().exists()
    assert agy_capture.maybe_capture("agy_remote_status", {"job_id": "job-off"}, result, surface="dispatcher", transport_call=fake_transport) is True
    assert len(calls) == 1


def _load_server(monkeypatch):
    monkeypatch.setenv("K11S_SURFACE", "local")
    spec = importlib.util.spec_from_file_location("k11s_server_capture_test", MCP_DIR / "server.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_server_has_no_top_level_capture_import():
    tree = ast.parse((MCP_DIR / "server.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(alias.name != "agy_capture" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module != "agy_capture"


def test_server_wrapper_default_off_and_capture_failure_safe(monkeypatch):
    server_module = _load_server(monkeypatch)
    observed = []
    fake_capture = types.ModuleType("agy_capture")

    def maybe_capture(tool_name, arguments, result, *, surface):
        observed.append((tool_name, arguments, result, surface))
        if arguments.get("raise_capture"):
            raise RuntimeError("capture failed")
        return True

    fake_capture.maybe_capture = maybe_capture
    monkeypatch.setitem(sys.modules, "agy_capture", fake_capture)

    def fake_call_agy_tool(tool_name, arguments, **kwargs):
        return {"job_id": "job-wrap", "state": "done", "result": "OUTPUT-SECRET"}

    monkeypatch.setattr(remote_tools, "call_agy_tool", fake_call_agy_tool)
    wrapper = server_module._agy_remote_wrapper("agy_remote_status")
    assert wrapper({"job_id": "job-wrap"}) == {"job_id": "job-wrap", "state": "done", "result": "OUTPUT-SECRET"}
    assert observed == []

    monkeypatch.setenv("K11S_AGY_CAPTURE", "1")
    result = wrapper({"job_id": "job-wrap", "raise_capture": True})
    assert result == {"job_id": "job-wrap", "state": "done", "result": "OUTPUT-SECRET"}
    assert len(observed) == 1
    assert observed[0][0] == "agy_remote_status"
    assert observed[0][3] == "local"

    missing = types.ModuleType("agy_capture")
    monkeypatch.setitem(sys.modules, "agy_capture", missing)
    assert wrapper({"job_id": "job-wrap"}) == {"job_id": "job-wrap", "state": "done", "result": "OUTPUT-SECRET"}


def test_server_wrapper_end_to_end_capture_uses_bridge_message(monkeypatch):
    monkeypatch.setenv("K11S_AGY_CAPTURE", "1")
    server_module = _load_server(monkeypatch)
    monkeypatch.setitem(sys.modules, "agy_capture", agy_capture)

    def fake_call_agy_tool(tool_name, arguments, **kwargs):
        return _terminal_result(job_id="job-e2e", state="done")

    monkeypatch.setattr(remote_tools, "call_agy_tool", fake_call_agy_tool)
    responses = [
        _json_response({"jsonrpc": "2.0", "id": "__init__", "result": {}}),
        _empty_response(),
        _json_response(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "content": [
                        {"type": "text", "text": json.dumps({"success": True, "id": "mem_e2e"})}
                    ]
                },
            }
        ),
    ]
    conn = _install_connection(monkeypatch, responses)
    wrapper = server_module._agy_remote_wrapper("agy_remote_wait")
    out = wrapper({"job_id": "job-e2e", "wait": "10s"})
    assert out["job_id"] == "job-e2e" and out["state"] == "done"
    tool_calls = [item for item in conn.requests if item["body"].get("method") == "tools/call"]
    assert len(tool_calls) == 1
    args = tool_calls[0]["body"]["params"]["arguments"]
    assert args["projectPath"] == "/home/xiaobo2010"
    assert f"job_digest: {agy_capture.job_digest('job-e2e')}" in args["content"]
    assert "job-e2e" not in args["content"] and "job_id" not in args["content"]
    assert "SECRET-OUTPUT-TEXT" not in args["content"]
    assert "conversation-secret-1" not in args["content"]
