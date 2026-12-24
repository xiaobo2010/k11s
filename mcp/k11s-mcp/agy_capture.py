from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

BRIDGE_URL = "http://127.0.0.1:4748/mcp"
LOCAL_PROJECT = "/home/xiaobo2010"
TERMINAL_STATES = frozenset({"done", "failed", "cancelled"})
CAPTURE_TOOLS = frozenset(
    {
        "agy_remote_run",
        "agy_remote_run_sync",
        "agy_remote_status",
        "agy_remote_wait",
        "agy_remote_cancel",
    }
)
FAILURE_REASONS = frozenset({"quota_exhausted", "timeout", "agy_error", "background_aborted"})
TAGS = ["k11s", "agy_remote", "task_summary"]
JOB_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
ELAPSED_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?(?:ms|s|m|h)(?:[0-9]+(?:\.[0-9]+)?(?:ms|s|m|h))*")
MEMORY_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")


def ledger_path():
    override = os.environ.get("K11S_AGY_CAPTURE_LEDGER", "").strip()
    if override:
        return Path(override).expanduser()
    home = os.environ.get("HOME", "").strip() or str(Path.home())
    return Path(home) / ".local" / "state" / "k11s-mcp" / "agy_capture_ledger.json"


def job_digest(job_id):
    return hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:32]


def extract_terminal(tool_name, arguments, result):
    if tool_name not in CAPTURE_TOOLS:
        return None
    if not isinstance(result, dict):
        return None
    state = result.get("state")
    if not isinstance(state, str) or state not in TERMINAL_STATES:
        return None
    result_job_id = result.get("job_id")
    arg_job_id = arguments.get("job_id") if isinstance(arguments, dict) else None
    if isinstance(result_job_id, str) and result_job_id:
        if isinstance(arg_job_id, str) and arg_job_id and result_job_id != arg_job_id:
            return None
        job_id = result_job_id
    elif tool_name == "agy_remote_cancel" and isinstance(arg_job_id, str) and arg_job_id:
        job_id = arg_job_id
    else:
        return None
    if not JOB_ID_RE.fullmatch(job_id):
        return None
    return job_id, state


def build_summary(job_digest_value, tool_name, state, result):
    text = result.get("result")
    result_present = isinstance(text, str) and bool(text.strip())
    lines = [
        "k11s agy_remote 任务摘要",
        f"job_digest: {job_digest_value}",
        f"tool: {tool_name}",
        f"state: {state}",
        f"result_present: {'true' if result_present else 'false'}",
        f"partial: {'true' if result.get('partial') is True else 'false'}",
    ]
    elapsed = result.get("elapsed")
    if isinstance(elapsed, str) and len(elapsed) <= 24 and ELAPSED_RE.fullmatch(elapsed):
        lines.append(f"elapsed: {elapsed}")
    if state == "failed":
        reason = result.get("failure_reason")
        if isinstance(reason, str) and reason:
            lines.append(f"failure_reason: {reason if reason in FAILURE_REASONS else 'other'}")
    return "\n".join(lines)


def _error_code(exc):
    status = getattr(exc, "status", None)
    name = type(exc).__name__
    if isinstance(status, int):
        return f"{name}:status={status}"
    return name


def _diagnose(directory, event, code):
    try:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        record = {"time": int(time.time()), "event": event, "code": str(code)[:120]}
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        fd = os.open(str(directory / "agy_capture_errors.jsonl"), os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except Exception:
        pass


@contextlib.contextmanager
def _lock(path):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _load_ledger(path):
    if not path.exists():
        return {"version": 1, "jobs": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), dict):
        raise ValueError("invalid ledger shape")
    return data


def _save_ledger(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=".agy_capture_ledger.",
            delete=False,
        ) as handle:
            tmp_name = handle.name
            os.chmod(tmp_name, 0o600)
            json.dump(data, handle, ensure_ascii=False, indent=1, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _claim(job_id, tool_name, now):
    path = ledger_path()
    key = job_digest(job_id)
    with _lock(path):
        try:
            ledger = _load_ledger(path)
        except Exception as exc:
            _diagnose(path.parent, "ledger_corrupt", type(exc).__name__)
            return None, key
        if key in ledger["jobs"]:
            return False, key
        ledger["jobs"][key] = {
            "job_digest": key,
            "tool": tool_name,
            "status": "pending",
            "attempts": 1,
            "updated_at": now,
        }
        try:
            _save_ledger(path, ledger)
        except Exception as exc:
            _diagnose(path.parent, "ledger_write_failed", type(exc).__name__)
            return None, key
        return True, key


def _finalize(key, updates):
    path = ledger_path()
    with _lock(path):
        try:
            ledger = _load_ledger(path)
        except Exception as exc:
            _diagnose(path.parent, "ledger_corrupt", type(exc).__name__)
            return
        entry = ledger["jobs"].get(key)
        if not isinstance(entry, dict):
            entry = {}
        entry.update(updates)
        ledger["jobs"][key] = entry
        try:
            _save_ledger(path, ledger)
        except Exception as exc:
            _diagnose(path.parent, "ledger_write_failed", type(exc).__name__)


def _default_transport():
    import mcp_transport

    return mcp_transport.mcp_call_tool


def maybe_capture(tool_name, arguments, result, *, surface, env=None, transport_call=None, clock=None):
    try:
        source = os.environ if env is None else env
        if surface not in ("local", "dispatcher"):
            return False
        if str(source.get("K11S_AGY_CAPTURE", "")).strip() != "1":
            return False
        target = extract_terminal(tool_name, arguments, result)
        if target is None:
            return False
        job_id, state = target
        now = time.time() if clock is None else clock()
        claimed, key = _claim(job_id, tool_name, now)
        if claimed is not True:
            return False
        content = build_summary(key, tool_name, state, result)
        payload = {
            "content": content,
            "projectPath": LOCAL_PROJECT,
            "tags": list(TAGS),
        }
        try:
            caller = transport_call if transport_call is not None else _default_transport()
            response = caller(BRIDGE_URL, "memory_store", payload, timeout=5, safe_retry=False)
        except Exception as exc:
            failed_at = time.time() if clock is None else clock()
            _finalize(key, {"status": "failed", "error": _error_code(exc), "updated_at": failed_at})
            return False
        stored_at = time.time() if clock is None else clock()
        memory_id = response.get("id") if isinstance(response, dict) else None
        if (
            not isinstance(response, dict)
            or response.get("success") is not True
            or not isinstance(memory_id, str)
            or not MEMORY_ID_RE.fullmatch(memory_id.strip())
        ):
            _finalize(key, {"status": "failed", "error": "invalid_receipt", "updated_at": stored_at})
            return False
        _finalize(key, {"status": "stored", "memory_id": memory_id.strip(), "updated_at": stored_at})
        return True
    except Exception:
        return False
