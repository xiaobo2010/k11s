#!/usr/bin/env python3
import base64
import http.client
import json
import os
import re
import shlex
import ssl
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path

_MCP_DIR = str(Path(__file__).resolve().parent)
if _MCP_DIR not in sys.path:
    sys.path.insert(0, _MCP_DIR)

import mcp_transport
import remote_tools

SERVER_NAME = "k11s"
SERVER_VERSION = "0.1.0"
BASE_URL = os.environ.get("K11S_BASE_URL", "https://gpuapi.xiaobocloud.fun").rstrip("/")
KEY_FILE = Path(os.environ.get("K11S_API_KEY_FILE", "~/.config/opencode/credentials/gpu-gateway-admin-key")).expanduser()
SSH_HOST = os.environ.get("K11S_SSH_HOST", "xiaoboserver")
ACEMUSIC_BIN = "/home/xiaobo2010/.local/bin/acemusic"
ACEMUSIC_MODELS = "/ssd/p5520/acemusic/models"
ACEMUSIC_OUT = "/ssd/p5520/acemusic/outputs"
CONTAINER_VOLUMES_ROOT = "/ssd/7a40/gpu-gateway/data/containers/volumes"
SSH_BASE = [
    "ssh",
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=3",
    SSH_HOST,
]
MAX_TEXT = 60000
SURFACE, SURFACE_ERROR = remote_tools.resolve_surface(os.environ.get("K11S_SURFACE", "local"))
CODEX_MANAGER = SURFACE == "dispatcher" and os.environ.get("K11S_DISPATCH_WORKSPACES") == "1"
SPLIT_DISPATCH = SURFACE == "local" and os.environ.get("K11S_SPLIT_DISPATCH") == "1"
MEMORY_MCP_URL = remote_tools.default_memory_url(BASE_URL, SURFACE)
AGY_REMOTE_MCP_URL = remote_tools.default_agy_url(BASE_URL)
AGY_REMOTE_CWD = os.environ.get("K11S_AGY_REMOTE_CWD", "/ssd/7a40/opencode-workspace")
DEFAULT_MEMORY_ALIASES = remote_tools.DEFAULT_MEMORY_ALIASES
_MCP_SESSIONS = mcp_transport.SESSIONS


class ToolError(Exception):
    pass


def log(message):
    print(f"[k11s-mcp] {message}", file=sys.stderr, flush=True)


def _api_key():
    env_key = os.environ.get("K11S_API_KEY")
    if env_key:
        return env_key.strip()
    try:
        return KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ToolError(f"无法读取 k11s API key 文件: {exc}") from exc


def _ssl_context():
    return ssl.create_default_context()


def _build_url(path, query=None):
    if not path.startswith("/"):
        path = "/" + path
    url = BASE_URL + path
    if query:
        items = {}
        for key, value in query.items():
            if value is None:
                continue
            if isinstance(value, bool):
                items[key] = "true" if value else "false"
            else:
                items[key] = value
        if items:
            url += "?" + urllib.parse.urlencode(items, doseq=True)
    return url


def _raw_request(method, path, query=None, body=None, headers=None, timeout=60, auth=True):
    url = _build_url(path, query)
    data = None
    hdrs = {"Accept": "application/json", "User-Agent": f"{SERVER_NAME}-mcp/{SERVER_VERSION}"}
    if auth and path.startswith("/v1/agy/workspaces") and (SPLIT_DISPATCH or CODEX_MANAGER):
        try:
            key = Path(os.environ["K11S_WORKSPACE_KEY_FILE"]).read_text(encoding="utf-8").strip()
        except (KeyError, OSError) as exc:
            raise ToolError("工作区专用凭据不可用") from exc
        if not key:
            raise ToolError("工作区专用凭据为空")
        hdrs["Authorization"] = "Bearer " + key
    elif auth:
        hdrs["Authorization"] = "Bearer " + _api_key()
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers or {})
    except Exception as exc:
        raise ToolError(f"请求 k11s 网关失败 ({method.upper()} {path}): {exc}") from exc


def _error_text(status, raw):
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    try:
        data = json.loads(text)
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict):
            return f"HTTP {status} {err.get('code')}: {err.get('message')}"
    except Exception:
        pass
    return f"HTTP {status}: {text[:1200]}"


def api_json(method, path, query=None, body=None, headers=None, timeout=60):
    status, raw, resp_headers = _raw_request(method, path, query=query, body=body, headers=headers, timeout=timeout)
    if status >= 400:
        raise ToolError(_error_text(status, raw))
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ToolError(f"k11s 返回非 JSON ({method.upper()} {path}): {raw[:300]!r}") from exc


def _multipart_request(path, fields, files, timeout=300):
    parsed = urllib.parse.urlsplit(BASE_URL)
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    full_path = (parsed.path.rstrip("/") if parsed.path else "") + path
    boundary = "----k11smcp" + uuid.uuid4().hex
    parts = []
    total = 0
    for name, value in fields.items():
        if value is None:
            continue
        head = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n"
        ).encode("utf-8")
        parts.append(("bytes", head))
        total += len(head)
    for field, file_path, filename, content_type in files:
        fp = Path(file_path).expanduser()
        if not fp.is_file():
            raise ToolError(f"上传文件不存在: {fp}")
        fname = filename or fp.name
        ct = content_type or "application/octet-stream"
        head = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field}"; filename="{fname}"\r\n'
            f"Content-Type: {ct}\r\n\r\n"
        ).encode("utf-8")
        size = fp.stat().st_size
        parts.append(("bytes", head))
        parts.append(("file", fp, size))
        parts.append(("bytes", b"\r\n"))
        total += len(head) + size + 2
    closing = f"--{boundary}--\r\n".encode("utf-8")
    total += len(closing)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout, context=_ssl_context() if parsed.scheme == "https" else None)
    try:
        conn.putrequest("POST", full_path)
        conn.putheader("Authorization", "Bearer " + _api_key())
        conn.putheader("Accept", "application/json")
        conn.putheader("User-Agent", f"{SERVER_NAME}-mcp/{SERVER_VERSION}")
        conn.putheader("Content-Type", f"multipart/form-data; boundary={boundary}")
        conn.putheader("Content-Length", str(total))
        conn.endheaders()
        for part in parts:
            if part[0] == "bytes":
                conn.send(part[1])
            else:
                fp = part[1]
                with open(fp, "rb") as fh:
                    while True:
                        chunk = fh.read(262144)
                        if not chunk:
                            break
                        conn.send(chunk)
        conn.send(closing)
        resp = conn.getresponse()
        raw = resp.read()
        status = resp.status
    except Exception as exc:
        raise ToolError(f"上传请求失败 ({path}): {exc}") from exc
    finally:
        conn.close()
    if status >= 400:
        raise ToolError(_error_text(status, raw))
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ToolError(f"上传返回非 JSON: {raw[:300]!r}") from exc


def _download_api(path, dest_path, query=None, timeout=600):
    url = _build_url(path, query)
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    req_path = parsed.path + ("?" + parsed.query if parsed.query else "")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout, context=_ssl_context() if parsed.scheme == "https" else None)
    dest = Path(dest_path).expanduser()
    try:
        conn.putrequest("GET", req_path)
        conn.putheader("Authorization", "Bearer " + _api_key())
        conn.putheader("Accept", "*/*")
        conn.putheader("User-Agent", f"{SERVER_NAME}-mcp/{SERVER_VERSION}")
        conn.endheaders()
        resp = conn.getresponse()
        if resp.status >= 400:
            raw = resp.read()
            raise ToolError(_error_text(resp.status, raw))
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + f".part-{uuid.uuid4().hex[:8]}")
        size = 0
        with open(tmp, "wb") as fh:
            while True:
                chunk = resp.read(262144)
                if not chunk:
                    break
                fh.write(chunk)
                size += len(chunk)
        os.replace(tmp, dest)
        return {"path": str(dest), "size": size, "content_type": resp.getheader("Content-Type")}
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"下载失败 ({path}): {exc}") from exc
    finally:
        conn.close()


def _ssh_run(remote_cmd, timeout=120, input_text=None):
    try:
        proc = subprocess.run(
            SSH_BASE + [remote_cmd],
            input=input_text.encode("utf-8") if isinstance(input_text, str) else input_text,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"SSH 命令超时 ({timeout}s): {remote_cmd[:120]}") from exc
    except OSError as exc:
        raise ToolError(f"无法执行 ssh: {exc}") from exc
    out = proc.stdout.decode("utf-8", "replace")
    err = proc.stderr.decode("utf-8", "replace")
    return proc.returncode, out, err


def _ssh_ok(remote_cmd, timeout=120, input_text=None):
    rc, out, err = _ssh_run(remote_cmd, timeout=timeout, input_text=input_text)
    if rc != 0:
        detail = (err or out).strip()
        raise ToolError(f"远端命令失败 (rc={rc}): {detail[-1500:]}")
    return out


def _tail(text, limit=1500):
    text = (text or "").strip()
    return text[-limit:]


def _parse_json_output(text):
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    dec = json.JSONDecoder()
    candidates = [i for i, ch in enumerate(text) if ch in "{["]
    for idx in candidates:
        try:
            obj, _ = dec.raw_decode(text[idx:])
            return obj
        except Exception:
            continue
    return None


def _ace_cmd(args, timeout=120, input_text=None):
    remote = 'export PATH="$HOME/.local/bin:$PATH"; ' + shlex.join([ACEMUSIC_BIN] + list(args))
    rc, out, err = _ssh_run(remote, timeout=timeout, input_text=input_text)
    return rc, out, err


def _ace_ps():
    try:
        rc, out, err = _ace_cmd(["ps", "--json"], timeout=30)
    except ToolError as exc:
        return {"running": None, "error": str(exc)}
    if rc != 0:
        return {"running": None, "error": _tail(err or out)}
    parsed = _parse_json_output(out)
    if not isinstance(parsed, dict):
        return {"running": None, "error": f"无法解析 acemusic ps 输出: {text_snippet(out)}"}
    return parsed


def text_snippet(value, limit=400):
    return (value or "")[:limit]


def _gw_admin_status():
    return api_json("GET", "/v1/admin/status", timeout=30)


def _gw_me():
    return api_json("GET", "/v1/me", timeout=20)


def _gw_jobs(status=None, limit=50, offset=0, key_id=None):
    query = {"limit": limit, "offset": offset}
    if status:
        query["status"] = status
    if key_id:
        query["key_id"] = key_id
    status_code, raw, _ = _raw_request("GET", "/v1/admin/jobs", query=query, timeout=30)
    if status_code == 403:
        return api_json("GET", "/v1/jobs", query={"status": status, "limit": limit, "offset": offset}, timeout=30)
    if status_code >= 400:
        raise ToolError(_error_text(status_code, raw))
    return json.loads(raw.decode("utf-8"))


def _gw_containers(all_=True, actual_state=None, include_destroyed=False, limit=100, offset=0):
    query = {
        "include_destroyed": include_destroyed,
        "limit": limit,
        "offset": offset,
    }
    if actual_state:
        query["actual_state"] = actual_state
    if all_:
        query["all"] = True
    status_code, raw, _ = _raw_request("GET", "/v1/containers", query=query, timeout=30)
    if status_code >= 400:
        raise ToolError(_error_text(status_code, raw))
    return json.loads(raw.decode("utf-8"))


def _gateway_conflicts():
    conflicts = []
    try:
        status = _gw_admin_status()
    except ToolError as exc:
        return [f"无法读取网关状态: {exc}"]
    arbiter = status.get("arbiter") or {}
    if arbiter.get("busy") or arbiter.get("current_lease") or arbiter.get("shared_leases"):
        conflicts.append(f"网关仲裁器占用中: current_lease={arbiter.get('current_lease')}, shared_leases={len(arbiter.get('shared_leases') or [])}")
    if status.get("job_queue_size"):
        conflicts.append(f"网关队列中有 {status.get('job_queue_size')} 个等待/运行任务")
    for gpu in status.get("gpus") or []:
        used = gpu.get("memory_used_mib")
        if isinstance(used, (int, float)) and used > 1024:
            conflicts.append(f"GPU 显存已占用 {used} MiB ({gpu.get('name')})")
    try:
        running = _gw_containers(all_=True, actual_state="running", limit=100)
        for item in running.get("items") or []:
            if item.get("gpu_mode") not in (None, "none"):
                conflicts.append(f"运行中 GPU 容器 {item.get('id')} ({item.get('name')}, gpu_mode={item.get('gpu_mode')})")
    except ToolError as exc:
        conflicts.append(f"无法读取容器状态: {exc}")
    for state in ("running", "queued"):
        try:
            data = _gw_jobs(status=state, limit=50)
            for item in data.get("items") or []:
                if item.get("status") == state:
                    conflicts.append(f"{state} 任务 {item.get('id')} ({item.get('kind')})")
        except ToolError as exc:
            conflicts.append(f"无法读取 {state} 任务: {exc}")
    return conflicts


def _ensure_ace_idle(force=False):
    ps = _ace_ps()
    running = ps.get("running")
    if running is None:
        if force:
            return ps
        raise ToolError(f"无法确认 acemusic 状态: {ps.get('error')}; 确认 GPU 空闲后可传 force=true")
    if running:
        if force:
            return ps
        raise ToolError(
            "acemusic 服务正在运行并占用 GPU（共享 4090 无仲裁），请先调用 acemusic_stop，或确认可共存后传 force=true。"
            f" 当前状态: running={ps.get('running')}, readiness={ps.get('readiness')}, busy={ps.get('busy')}"
        )
    return ps


def _wait_ace_ready(timeout=360):
    deadline = time.time() + timeout
    ps = _ace_ps()
    warming = {"warming", "starting", "loading", "initializing", "pending"}
    while time.time() < deadline:
        if not ps.get("running"):
            raise ToolError(f"acemusic 服务未运行: {ps.get('error', '')}")
        readiness = (ps.get("readiness") or "").lower()
        if readiness and readiness not in warming:
            return ps
        if not readiness and ps.get("language_model"):
            return ps
        time.sleep(5)
        ps = _ace_ps()
    raise ToolError(f"等待 acemusic 就绪超时 ({timeout}s)，最后状态: {json.dumps(ps, ensure_ascii=False)[:500]}")


def _ace_start(force=False):
    ps = _ace_ps()
    if ps.get("running"):
        return _wait_ace_ready()
    conflicts = _gateway_conflicts()
    if conflicts and not force:
        raise ToolError("GPU 当前不空闲，拒绝启动 acemusic: " + "; ".join(conflicts) + "。请先等待/停止这些任务，或传 force=true")
    rc, out, err = _ace_cmd(
        ["service", "start", "--models", ACEMUSIC_MODELS, "--out", ACEMUSIC_OUT, "--json"],
        timeout=420,
    )
    if rc != 0:
        raise ToolError(f"acemusic service start 失败 (rc={rc}): {_tail(err or out, 2000)}")
    parsed = _parse_json_output(out)
    status = _ace_ps()
    result = {"status": status, "start_output": parsed if parsed is not None else _tail(out, 1000)}
    if not status.get("running"):
        raise ToolError(f"acemusic 启动命令已返回但服务未运行: {json.dumps(result, ensure_ascii=False)[:1000]}")
    result["status"] = _wait_ace_ready()
    return result


def _ace_stop():
    rc, out, err = _ace_cmd(["service", "stop", "--json"], timeout=90)
    if rc != 0:
        raise ToolError(f"acemusic service stop 失败 (rc={rc}): {_tail(err or out, 1500)}")
    parsed = _parse_json_output(out)
    status = _ace_ps()
    return {"status": status, "stop_output": parsed if parsed is not None else _tail(out, 500)}


def _validate_rel_path(value, allow_empty=True):
    value = (value or "").strip()
    if value in ("", "/"):
        if allow_empty:
            return ""
        raise ToolError("路径不能为空")
    if value.startswith("/"):
        value = value.lstrip("/")
    parts = [p for p in value.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ToolError("路径不允许包含 ..")
    if any("\x00" in p for p in parts):
        raise ToolError("路径包含非法字符")
    if not parts:
        if allow_empty:
            return ""
        raise ToolError("路径不能为空")
    return "/".join(parts)


def _safe_extract_zip(zip_path, dest_dir):
    dest = Path(dest_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    extracted = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise ToolError(f"zip 包含非法路径: {name}")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ToolError(f"zip 包含符号链接: {name}")
            target = dest / name
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                while True:
                    chunk = src.read(262144)
                    if not chunk:
                        break
                    dst.write(chunk)
            extracted.append(name)
    return extracted


def _remote_download_file(remote_path, dest_path, timeout=600):
    dest = Path(dest_path).expanduser()
    if dest.exists() and dest.is_dir():
        dest = dest / Path(remote_path).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".part-{uuid.uuid4().hex[:8]}")
    remote_cmd = "cat -- " + shlex.quote(remote_path)
    try:
        with open(tmp, "wb") as fh:
            proc = subprocess.run(
                SSH_BASE + [remote_cmd],
                stdout=fh,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
    except subprocess.TimeoutExpired as exc:
        tmp.unlink(missing_ok=True)
        raise ToolError(f"下载远端文件超时 ({timeout}s): {remote_path}") from exc
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise ToolError(f"下载远端文件失败 (rc={proc.returncode}): {_tail(proc.stderr.decode('utf-8', 'replace'))}")
    size = tmp.stat().st_size
    os.replace(tmp, dest)
    return {"path": str(dest), "size": size}


def _download_remote_dir_tar(remote_dir, dest_path, timeout=900, max_bytes=0):
    dest = Path(dest_path).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    remote_cmd = "tar -C " + shlex.quote(remote_dir) + " -cf - ."
    proc = subprocess.Popen(
        SSH_BASE + [remote_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    count = 0
    total = 0
    try:
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
                for member in tf:
                    name = member.name
                    parts = [p for p in Path(name).parts if p not in ("", ".", "/")]
                    if not parts:
                        continue
                    if any(p == ".." for p in parts) or name.startswith("/"):
                        raise ToolError(f"tar 包含非法路径: {name}")
                    if member.issym() or member.islnk():
                        raise ToolError(f"tar 包含链接: {name}")
                    target = dest.joinpath(*parts)
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                        continue
                    if not member.isfile():
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    with src, open(target, "wb") as fh:
                        while True:
                            chunk = src.read(262144)
                            if not chunk:
                                break
                            fh.write(chunk)
                            total += len(chunk)
                            if max_bytes and total > max_bytes:
                                raise ToolError(f"远端目录超过 max_bytes={max_bytes}，已中止下载")
                    count += 1
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f"接收远端 tar 流失败: {exc}") from exc
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
    err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    if proc.stderr:
        proc.stderr.close()
    if proc.returncode != 0:
        raise ToolError(f"远端目录打包失败 (rc={proc.returncode}): {_tail(err)}")
    return {"path": str(dest), "files": count, "bytes": total}


def _remote_path_type(remote_path):
    cmd = f"if [ -d {shlex.quote(remote_path)} ]; then echo dir; elif [ -f {shlex.quote(remote_path)} ]; then echo file; else echo missing; fi"
    rc, out, err = _ssh_run(cmd, timeout=30)
    if rc != 0:
        raise ToolError(f"检查远端路径失败: {_tail(err or out)}")
    return out.strip()


def _container_volume_target(container_id, volume, rel):
    if not re.fullmatch(r"ct_[0-9a-fA-F]+", container_id):
        raise ToolError("container_id 格式应为 ct_<hex>")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", volume):
        raise ToolError("volume 名称非法")
    base = f"{CONTAINER_VOLUMES_ROOT}/{container_id}/{volume}"
    if rel:
        target = f"{base}/{rel}"
    else:
        target = base
    return base, target


def _summarize_job(item):
    keep = ("id", "key_id", "kind", "status", "created_at", "started_at", "finished_at", "gpu_seconds", "timeout_seconds", "error", "params_summary", "prompt_id", "artifacts")
    return {k: item.get(k) for k in keep if k in item}


def _summarize_container(item):
    keep = ("id", "name", "image", "command", "args", "working_dir", "cpu_cores", "memory_mib", "gpu_mode", "vram_budget_mib", "profile", "persistent", "desired_state", "actual_state", "assigned_ports", "max_runtime_seconds", "last_error_code", "last_error_message", "started_at", "stopped_at")
    return {k: item.get(k) for k in keep if k in item}


def tool_overview(args):
    status = _gw_admin_status()
    me = {}
    try:
        me = _gw_me()
    except ToolError as exc:
        me = {"error": str(exc)}
    quota = None
    try:
        quota = api_json("GET", "/v1/containers/quota", timeout=20)
    except ToolError as exc:
        quota = {"error": str(exc)}
    active_jobs = []
    for state in ("running", "queued"):
        try:
            data = _gw_jobs(status=state, limit=20)
            for item in data.get("items") or []:
                if item.get("status") == state:
                    active_jobs.append(_summarize_job(item))
        except ToolError as exc:
            active_jobs.append({"list_error": f"{state}: {exc}"})
    containers = {"running": [], "total": None}
    try:
        data = _gw_containers(all_=True, include_destroyed=False, limit=100)
        containers["total"] = data.get("total")
        for item in data.get("items") or []:
            if item.get("actual_state") not in ("stopped", "failed", "missing", "destroyed"):
                containers["running"].append(_summarize_container(item))
    except ToolError as exc:
        containers["error"] = str(exc)
    acemusic = _ace_ps()
    conflicts = []
    if isinstance(acemusic, dict) and acemusic.get("running"):
        conflicts.append("acemusic 服务占用 GPU；提交 k11s GPU 任务前先 acemusic_stop")
    gpus = []
    for gpu in status.get("gpus") or []:
        gpus.append({
            "name": gpu.get("name"),
            "memory_used_mib": gpu.get("memory_used_mib"),
            "memory_total_mib": gpu.get("memory_total_mib"),
            "utilization_percent": gpu.get("utilization_percent"),
            "temperature_c": gpu.get("temperature_c"),
        })
    return {
        "gateway": {
            "gpus": gpus,
            "arbiter": status.get("arbiter"),
            "job_queue_size": status.get("job_queue_size"),
            "backends": status.get("backends"),
            "quota_reset": status.get("quota_reset"),
        },
        "key": {k: me.get(k) for k in ("id", "name", "scopes", "gpu_seconds_limit", "gpu_seconds_used", "gpu_seconds_remaining", "max_call_seconds", "max_queue_wait_seconds", "max_upload_bytes", "enabled") if k in me},
        "container_quota": quota,
        "active_jobs": active_jobs,
        "containers": containers,
        "acemusic": acemusic,
        "conflicts": conflicts,
    }


def tool_api(args):
    method = str(args.get("method", "GET")).upper()
    if method not in ("GET", "POST", "PUT", "PATCH", "DELETE"):
        raise ToolError("method 必须是 GET/POST/PUT/PATCH/DELETE")
    path = args.get("path")
    if not path or not isinstance(path, str) or not path.startswith("/"):
        raise ToolError("path 必须以 / 开头")
    if urllib.parse.unquote(urllib.parse.urlsplit(path).path).startswith(("/v1/agy/", "/v1/memory/")):
        raise ToolError("请使用专用调度、工作区或记忆工具")
    query = args.get("query")
    if query is not None and not isinstance(query, dict):
        raise ToolError("query 必须是对象")
    body = args.get("body")
    timeout = int(args.get("timeout_seconds", 60))
    status_code, raw, headers = _raw_request(method, path, query=query, body=body, timeout=timeout)
    text = raw.decode("utf-8", "replace")
    parsed = None
    try:
        parsed = json.loads(text) if text else None
    except Exception:
        parsed = None
    result = {
        "status": status_code,
        "body": parsed if parsed is not None else text[:MAX_TEXT],
    }
    if status_code >= 400:
        result["error"] = _error_text(status_code, raw)
    return result


def tool_jobs(args):
    status = args.get("status")
    limit = max(1, min(int(args.get("limit", 20)), 200))
    offset = max(0, int(args.get("offset", 0)))
    key_id = args.get("key_id")
    data = _gw_jobs(status=status, limit=limit, offset=offset, key_id=key_id)
    items = data.get("items") or []
    brief_items = []
    for item in items:
        summary = _summarize_job(item)
        params = summary.get("params_summary")
        if isinstance(params, dict):
            compact = {k: v for k, v in params.items() if k not in ("recipe", "lineage")}
            if "recipe" in params:
                compact["has_recipe"] = bool(params.get("recipe"))
            if "lineage" in params and params.get("lineage"):
                compact["lineage"] = params.get("lineage")
            summary["params_summary"] = compact
        brief_items.append(summary)
    return {
        "total": data.get("total"),
        "limit": data.get("limit", limit),
        "offset": data.get("offset", offset),
        "items": brief_items,
    }


def tool_job_get(args):
    job_id = args.get("job_id")
    if not job_id:
        raise ToolError("job_id 必填")
    data = api_json("GET", f"/v1/jobs/{urllib.parse.quote(job_id, safe='')}", timeout=30)
    if args.get("include_result"):
        try:
            data = dict(data)
            data["training_result"] = api_json("GET", f"/v1/training/jobs/{urllib.parse.quote(job_id, safe='')}/result", timeout=30)
        except ToolError as exc:
            data = dict(data)
            data["result_error"] = str(exc)
    log_tail = int(args.get("log_tail", 0) or 0)
    if log_tail > 0:
        try:
            data = dict(data)
            data["training_logs"] = api_json(
                "GET",
                f"/v1/training/jobs/{urllib.parse.quote(job_id, safe='')}/logs",
                query={"tail": min(log_tail, 2000)},
                timeout=30,
            )
        except ToolError as exc:
            data = dict(data)
            data["logs_error"] = str(exc)
    return data


def tool_job_cancel(args):
    job_id = args.get("job_id")
    if not job_id:
        raise ToolError("job_id 必填")
    return api_json("POST", f"/v1/admin/jobs/{urllib.parse.quote(job_id, safe='')}/cancel", timeout=60)


def tool_job_download(args):
    job_id = args.get("job_id")
    if not job_id:
        raise ToolError("job_id 必填")
    name = args.get("name")
    extract = bool(args.get("extract", False))
    dest_path = args.get("dest_path")
    timeout = int(args.get("timeout_seconds", 600))
    jid = urllib.parse.quote(job_id, safe="")
    if name:
        quoted_name = urllib.parse.quote(name, safe="/")
        paths = [f"/v1/jobs/{jid}/artifacts/{quoted_name}", f"/v1/training/jobs/{jid}/artifacts/{quoted_name}"]
        if not dest_path:
            dest_path = f"/tmp/opencode/k11s/{job_id}/{Path(name).name}"
        last_err = None
        for path in paths:
            try:
                return _download_api(path, dest_path, timeout=timeout)
            except ToolError as exc:
                last_err = exc
        raise last_err or ToolError("下载产物失败")
    zip_paths = [f"/v1/jobs/{jid}/artifacts.zip", f"/v1/training/jobs/{jid}/artifacts.zip"]
    if extract:
        dest_dir = Path(dest_path or f"/tmp/opencode/k11s/{job_id}-artifacts").expanduser()
        tmp_zip = dest_dir.parent / f".{dest_dir.name}-{uuid.uuid4().hex[:8]}.zip"
        last_err = None
        for path in zip_paths:
            try:
                info = _download_api(path, tmp_zip, timeout=timeout)
                break
            except ToolError as exc:
                last_err = exc
        else:
            raise last_err or ToolError("下载产物压缩包失败")
        try:
            files = _safe_extract_zip(tmp_zip, dest_dir)
        finally:
            tmp_zip.unlink(missing_ok=True)
        return {"path": str(dest_dir), "zip_size": info.get("size"), "files": files, "file_count": len(files)}
    if not dest_path:
        dest_path = f"/tmp/opencode/k11s/{job_id}-artifacts.zip"
    last_err = None
    for path in zip_paths:
        try:
            return _download_api(path, dest_path, timeout=timeout)
        except ToolError as exc:
            last_err = exc
    raise last_err or ToolError("下载产物压缩包失败")


def tool_training_capabilities(args):
    return api_json("GET", "/v1/training/capabilities", timeout=30)


def tool_training_submit(args):
    payload = {}
    for key in ("kind", "base_model", "dataset", "probe_job_id", "script_id", "script_args", "recipe", "resume_checkpoint_id", "timeout_seconds", "runtime"):
        if key in args and args[key] is not None:
            payload[key] = args[key]
    if not payload.get("kind"):
        raise ToolError("kind 必填 (assoc_train/assoc_retriever/assoc_probe/custom)")
    if "script_args" not in payload:
        payload["script_args"] = []
    if "recipe" not in payload:
        payload["recipe"] = {}
    _ensure_ace_idle(force=bool(args.get("force", False)))
    return api_json("POST", "/v1/training/jobs", body=payload, timeout=60)


def tool_scripts(args):
    action = args.get("action", "list")
    if action == "list":
        return api_json("GET", "/v1/training/scripts", timeout=30)
    if action == "get":
        script_id = args.get("script_id")
        if not script_id:
            raise ToolError("script_id 必填")
        return api_json("GET", f"/v1/training/scripts/{urllib.parse.quote(script_id, safe='')}", timeout=30)
    if action == "delete":
        script_id = args.get("script_id")
        if not script_id:
            raise ToolError("script_id 必填")
        return api_json("DELETE", f"/v1/training/scripts/{urllib.parse.quote(script_id, safe='')}", timeout=30)
    if action == "upload":
        file_path = args.get("file_path")
        if not file_path:
            raise ToolError("file_path 必填")
        fp = Path(file_path).expanduser()
        if not fp.is_file():
            raise ToolError(f"文件不存在: {fp}")
        fields = {}
        if args.get("name"):
            fields["name"] = args["name"]
        if args.get("entrypoint"):
            fields["entrypoint"] = args["entrypoint"]
        if args.get("description"):
            fields["description"] = args["description"]
        return _multipart_request("/v1/training/scripts", fields, [("file", str(fp), fp.name, "application/octet-stream")], timeout=int(args.get("timeout_seconds", 300)))
    raise ToolError("action 必须是 list/get/delete/upload")


def tool_containers(args):
    action = args.get("action", "list")
    if action == "quota":
        return api_json("GET", "/v1/containers/quota", timeout=30)
    if action == "get":
        container_id = args.get("container_id")
        if not container_id:
            raise ToolError("container_id 必填")
        return api_json("GET", f"/v1/containers/{urllib.parse.quote(container_id, safe='')}", timeout=30)
    if action == "list":
        data = _gw_containers(
            all_=bool(args.get("all", True)),
            actual_state=args.get("actual_state"),
            include_destroyed=bool(args.get("include_destroyed", False)),
            limit=max(1, min(int(args.get("limit", 50)), 200)),
            offset=max(0, int(args.get("offset", 0))),
        )
        data["items"] = [_summarize_container(item) for item in data.get("items") or []]
        return data
    raise ToolError("action 必须是 list/get/quota")


def tool_container_create(args):
    if not args.get("name") or not args.get("image"):
        raise ToolError("name 和 image 必填")
    payload = {}
    for key in ("name", "image", "command", "args", "working_dir", "env", "volumes", "ports", "cpu_cores", "memory_mib", "gpu_mode", "vram_budget_mib", "pids_limit", "shm_size_mib", "max_runtime_seconds", "profile", "persistent", "auto_sleep_seconds", "destroy_after_seconds"):
        if key in args and args[key] is not None:
            payload[key] = args[key]
    if payload.get("gpu_mode", "none") != "none":
        _ensure_ace_idle(force=bool(args.get("force", False)))
    headers = {}
    if args.get("idempotency_key"):
        headers["Idempotency-Key"] = args["idempotency_key"]
    return api_json("POST", "/v1/containers", body=payload, headers=headers, timeout=60)


def tool_container_action(args):
    container_id = args.get("container_id")
    action = args.get("action")
    if not container_id or not action:
        raise ToolError("container_id 和 action 必填")
    cid = urllib.parse.quote(container_id, safe="")
    if action in ("start", "stop", "destroy", "heartbeat"):
        headers = {}
        if args.get("idempotency_key"):
            headers["Idempotency-Key"] = args["idempotency_key"]
        body = None
        if action == "start":
            rec = api_json("GET", f"/v1/containers/{cid}", timeout=30)
            if rec.get("gpu_mode", "none") != "none":
                _ensure_ace_idle(force=bool(args.get("force", False)))
        elif action == "destroy":
            body = {"remove_volumes": bool(args.get("remove_volumes", False))}
        return api_json("POST", f"/v1/containers/{cid}/{action}", body=body, headers=headers, timeout=120)
    if action == "logs":
        return api_json(
            "GET",
            f"/v1/containers/{cid}/logs",
            query={"tail": min(max(int(args.get("tail", 200)), 1), 2000), "timestamps": bool(args.get("timestamps", False))},
            timeout=30,
        )
    if action == "update":
        patch = args.get("patch")
        if not isinstance(patch, dict) or not patch:
            raise ToolError("action=update 需要提供 patch 对象")
        headers = {}
        if args.get("idempotency_key"):
            headers["Idempotency-Key"] = args["idempotency_key"]
        return api_json("PATCH", f"/v1/containers/{cid}", body=patch, headers=headers, timeout=60)
    raise ToolError("action 必须是 start/stop/destroy/heartbeat/logs/update")


def _quote_url_path(path):
    path = path or "/"
    if not path.startswith("/"):
        path = "/" + path
    parsed = urllib.parse.urlsplit(path)
    quoted = urllib.parse.quote(urllib.parse.unquote(parsed.path), safe="/:@!$&'()*+,;=-._~")
    if parsed.query:
        quoted += "?" + parsed.query
    return quoted


def tool_container_proxy(args):
    container_id = args.get("container_id")
    port = args.get("port")
    if not container_id or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ToolError("container_id 必填，port 必须是 1..65535 整数")
    method = str(args.get("method", "GET")).upper()
    if method not in ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"):
        raise ToolError("method 非法")
    path = _quote_url_path(args.get("path", "/"))
    api_path = f"/v1/containers/{urllib.parse.quote(container_id, safe='')}/proxy/{port}{path}"
    save_to = args.get("save_to")
    headers = args.get("headers") if isinstance(args.get("headers"), dict) else {}
    body = args.get("body")
    if save_to and method == "GET":
        info = _download_api(api_path, save_to, timeout=int(args.get("timeout_seconds", 120)))
        return {"status": 200, "saved": info}
    data = None
    hdrs = dict(headers)
    if body is not None:
        if isinstance(body, (dict, list)):
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        else:
            data = str(body).encode("utf-8")
    url = _build_url(api_path)
    parsed = urllib.parse.urlsplit(url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), timeout=int(args.get("timeout_seconds", 120)), context=_ssl_context() if parsed.scheme == "https" else None)
    try:
        req_path = parsed.path + ("?" + parsed.query if parsed.query else "")
        conn.putrequest(method, req_path)
        conn.putheader("Authorization", "Bearer " + _api_key())
        conn.putheader("User-Agent", f"{SERVER_NAME}-mcp/{SERVER_VERSION}")
        if data is not None:
            conn.putheader("Content-Length", str(len(data)))
        for key, value in hdrs.items():
            conn.putheader(str(key), str(value))
        conn.endheaders()
        if data is not None:
            conn.send(data)
        resp = conn.getresponse()
        raw = resp.read()
        status = resp.status
        content_type = resp.getheader("Content-Type") or ""
    except Exception as exc:
        raise ToolError(f"容器代理请求失败: {exc}") from exc
    finally:
        conn.close()
    if status >= 400:
        return {"status": status, "error": _error_text(status, raw)}
    if save_to:
        dest = Path(save_to).expanduser()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        return {"status": status, "content_type": content_type, "saved": {"path": str(dest), "size": len(raw)}}
    try:
        text = raw.decode("utf-8")
        try:
            parsed_body = json.loads(text)
        except Exception:
            parsed_body = text[:MAX_TEXT]
    except UnicodeDecodeError:
        parsed_body = {"base64": base64.b64encode(raw[:65536]).decode("ascii"), "truncated": len(raw) > 65536}
    return {"status": status, "content_type": content_type, "body": parsed_body}


def tool_container_files(args):
    container_id = args.get("container_id")
    volume = args.get("volume")
    if not container_id or not volume:
        raise ToolError("container_id 和 volume 必填")
    rel = _validate_rel_path(args.get("path", ""))
    base, target = _container_volume_target(container_id, volume, rel)
    dest_path = args.get("dest_path")
    if dest_path:
        kind = _remote_path_type(target)
        if kind == "missing":
            raise ToolError(f"远端路径不存在: {target}")
        if kind == "file":
            dest = Path(dest_path).expanduser()
            info = _remote_download_file(target, dest)
            info["remote_path"] = target
            return info
        max_bytes = int(args.get("max_bytes", 512 * 1024 * 1024))
        if max_bytes > 0:
            rc, out, err = _ssh_run("du -sb -- " + shlex.quote(target), timeout=120)
            if rc == 0 and out.split():
                size_field = out.split()[0]
                if size_field.isdigit():
                    size_value = int(size_field)
                    if size_value > max_bytes:
                        raise ToolError(
                            f"远端目录 {target} 大小 {size_value} bytes 超过 max_bytes={max_bytes}；"
                            "请指定更小的 path、单独下载文件，或显式提高 max_bytes"
                        )
        info = _download_remote_dir_tar(target, dest_path, timeout=int(args.get("timeout_seconds", 900)), max_bytes=max_bytes)
        info["remote_path"] = target
        return info
    kind = _remote_path_type(target)
    if kind == "missing":
        raise ToolError(f"远端路径不存在: {target}")
    if kind == "file":
        rc, out, err = _ssh_run(f"stat -c %s {shlex.quote(target)}", timeout=30)
        size = int(out.strip()) if rc == 0 and out.strip().isdigit() else None
        return {"type": "file", "volume_path": rel, "remote_path": target, "size": size}
    max_entries = max(1, min(int(args.get("max_entries", 200)), 1000))
    cmd = (
        "find " + shlex.quote(target) + " -maxdepth 1 -mindepth 1 -printf '%y\\t%s\\t%p\\n'"
        " | head -n " + str(max_entries)
    )
    rc, out, err = _ssh_run(cmd, timeout=60)
    if rc != 0:
        raise ToolError(f"列出目录失败: {_tail(err or out)}")
    entries = []
    prefix = base.rstrip("/") + "/"
    for line in out.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        typ, size, full = parts
        volume_path = full[len(prefix):] if full.startswith(prefix) else full
        entries.append({"type": {"d": "dir", "f": "file", "l": "symlink"}.get(typ, typ), "size": int(size) if size.isdigit() else None, "path": volume_path, "name": Path(full).name})
    return {"type": "dir", "volume_path": rel, "remote_path": target, "entries": entries, "truncated": len(entries) >= max_entries}


def tool_acemusic_status(args):
    return _ace_ps()


def tool_acemusic_start(args):
    return _ace_start(force=bool(args.get("force", False)))


def tool_acemusic_stop(args):
    return _ace_stop()


def tool_acemusic_generate(args):
    prompt = args.get("prompt")
    if not prompt or not isinstance(prompt, str):
        raise ToolError("prompt 必填")
    fmt = args.get("format", "flac")
    if fmt not in ("flac", "mp3", "wav"):
        raise ToolError("format 必须是 flac/mp3/wav")
    duration = args.get("duration")
    if duration is not None:
        duration = int(duration)
        if not (1 <= duration <= 600):
            raise ToolError("duration 必须在 1..600 秒之间")
    seed = args.get("seed")
    filename = _validate_rel_path(args.get("filename", ""), allow_empty=False) if args.get("filename") else None
    if filename is None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        filename = f"mcp-{stamp}-{uuid.uuid4().hex[:6]}.{fmt}"
    elif not filename.lower().endswith("." + fmt):
        filename = filename + "." + fmt
    remote_path = f"{ACEMUSIC_OUT}/{filename}"
    start_if_needed = bool(args.get("start_if_needed", True))
    stop_after = bool(args.get("stop_after", False))
    force_start = bool(args.get("force_start", False))
    ps = _ace_ps()
    started = False
    if not ps.get("running"):
        if not start_if_needed:
            raise ToolError("acemusic 服务未运行；先 acemusic_start 或设置 start_if_needed=true")
        _ace_start(force=force_start)
        started = True
        ps = _ace_ps()
    else:
        readiness = (ps.get("readiness") or "").lower()
        if readiness in ("warming", "starting", "loading", "initializing", "pending"):
            ps = _wait_ace_ready()
    cmd_args = ["run", "--json", "--format", fmt, "-o", remote_path]
    if duration is not None:
        cmd_args += ["--duration", str(duration)]
    if seed is not None:
        cmd_args += ["--seed", str(int(seed))]
    lyrics = args.get("lyrics")
    if lyrics is not None:
        cmd_args += ["--lyrics-file", "-"]
    if args.get("whole_song"):
        cmd_args.append("--whole-song")
    if args.get("concurrency") is not None:
        cmd_args += ["--concurrency", str(int(args["concurrency"]))]
    cmd_args += ["--", prompt]
    timeout = max(300, int(duration or 60) * 2 + 180)
    rc, out, err = _ace_cmd(cmd_args, timeout=timeout, input_text=lyrics if lyrics is not None else None)
    if rc != 0:
        raise ToolError(f"acemusic run 失败 (rc={rc}): {_tail(err or out, 2500)}")
    parsed = _parse_json_output(out)
    rc2, out2, err2 = _ssh_run("stat -c %s " + shlex.quote(remote_path), timeout=30)
    remote_size = int(out2.strip()) if rc2 == 0 and out2.strip().isdigit() else None
    result = {
        "remote_path": remote_path,
        "remote_size": remote_size,
        "result": parsed if parsed is not None else _tail(out, 2000),
        "started_service": started,
    }
    dest_path = args.get("dest_path")
    if dest_path:
        result["download"] = _remote_download_file(remote_path, dest_path, timeout=max(120, timeout))
    if stop_after:
        result["service"] = _ace_stop()
    else:
        result["service"] = _ace_ps()
    return result


def tool_acemusic_library(args):
    action = args.get("action", "list")
    ps = _ace_ps()
    if not ps.get("running"):
        raise ToolError("acemusic 服务未运行；库操作/导出需要先 acemusic_start（避免隐式启动模型占 GPU）")
    if action == "list":
        limit = max(1, min(int(args.get("limit", 20)), 200))
        rc, out, err = _ace_cmd(["list", "--json", "--limit", str(limit)], timeout=60)
        if rc != 0:
            raise ToolError(f"acemusic list 失败: {_tail(err or out)}")
        parsed = _parse_json_output(out)
        return parsed if parsed is not None else {"raw": _tail(out, 3000)}
    if action == "show":
        song = args.get("song")
        if not song:
            raise ToolError("song 必填")
        rc, out, err = _ace_cmd(["show", song, "--json"], timeout=60)
        if rc != 0:
            raise ToolError(f"acemusic show 失败: {_tail(err or out)}")
        parsed = _parse_json_output(out)
        return parsed if parsed is not None else {"raw": _tail(out, 3000)}
    if action == "export":
        song = args.get("song")
        dest_path = args.get("dest_path")
        if not song or not dest_path:
            raise ToolError("song 和 dest_path 必填")
        fmt = args.get("format", "flac")
        if fmt not in ("flac", "mp3", "wav"):
            raise ToolError("format 必须是 flac/mp3/wav")
        tmp_remote = f"{ACEMUSIC_OUT}/.mcp-export-{uuid.uuid4().hex[:8]}.{fmt}"
        rc, out, err = _ace_cmd(["export", song, "--quiet", "--format", fmt, "-o", tmp_remote], timeout=120)
        if rc != 0:
            raise ToolError(f"acemusic export 失败: {_tail(err or out)}")
        try:
            info = _remote_download_file(tmp_remote, dest_path, timeout=300)
        finally:
            _ssh_run("rm -f -- " + shlex.quote(tmp_remote), timeout=30)
        info["song"] = song
        return info
    raise ToolError("action 必须是 list/show/export")


MEMORY_TOOL_NAMES = remote_tools.MEMORY_TOOL_NAMES
AGY_REMOTE_TOOL_NAMES = remote_tools.AGY_REMOTE_TOOL_NAMES


def _memory_token():
    if SURFACE == "remote":
        return remote_tools.load_api_key_file(error_cls=ToolError)
    token = os.environ.get("K11S_MEMORY_TOKEN", "").strip()
    if token:
        return token
    if MEMORY_MCP_URL.startswith(BASE_URL + "/"):
        return _api_key()
    return None


def _agy_remote_token():
    if SURFACE == "dispatcher":
        return remote_tools.load_api_key_file(error_cls=ToolError)
    return _api_key()


def _memory_aliases():
    return remote_tools.memory_aliases(error_cls=ToolError)


def _memory_wrapper(tool_name):
    def _call(args):
        return remote_tools.call_memory_tool(
            tool_name,
            args,
            surface=SURFACE,
            memory_url=MEMORY_MCP_URL,
            token_provider=_memory_token,
            aliases_provider=_memory_aliases,
            error_cls=ToolError,
        )

    return _call


def _agy_remote_wrapper(tool_name):
    def _call(args):
        result = remote_tools.call_agy_tool(
            tool_name,
            args,
            surface=SURFACE,
            agy_url=AGY_REMOTE_MCP_URL,
            agy_cwd=AGY_REMOTE_CWD,
            token_provider=_agy_remote_token,
            error_cls=ToolError,
        )
        if SURFACE in ("local", "dispatcher") and os.environ.get("K11S_AGY_CAPTURE", "").strip() == "1":
            try:
                import agy_capture

                agy_capture.maybe_capture(tool_name, args, result, surface=SURFACE)
            except Exception:
                pass
        return result

    return _call


GPU_TOOLS = [
    {
        "name": "overview",
        "description": "查看 xiaoboserver 的统一 GPU 状态：k11s 网关 GPU/仲裁器/队列/后端健康、运行中任务与容器、配额、acemusic 服务状态和冲突提示。提交 GPU 任务或启动 acemusic 前先看这个。",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "api",
        "description": "直接调用 k11s 网关 Bearer API（自动带本地 admin key）。用于未封装接口：/v1/admin/*、/v1/training/*、/v1/containers/*、/v1/ollama/*、/v1/blender/jobs、/v1/comfyui/jobs 等；仅支持 JSON body，文件上传/下载用 scripts、job_download、container_proxy 等专用工具。提交 GPU 任务前先确保 acemusic 已停止。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"], "default": "GET"},
                "path": {"type": "string", "description": "以 / 开头的 API 路径，例如 /v1/training/capabilities"},
                "query": {"type": "object", "description": "查询参数对象"},
                "body": {"description": "JSON body（对象/数组/标量）"},
                "timeout_seconds": {"type": "integer", "default": 60},
            },
            "required": ["path"],
        },
    },
    {
        "name": "jobs",
        "description": "列出 k11s 任务（统一任务列表，含训练/自定义/Blender/ComfyUI）。可按状态筛选，返回摘要。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "description": "queued/running/succeeded/failed/canceled/timed_out"},
                "limit": {"type": "integer", "default": 20},
                "offset": {"type": "integer", "default": 0},
                "key_id": {"type": "string"},
            },
        },
    },
    {
        "name": "job_get",
        "description": "获取单个 k11s 任务详情；可选 include_result 获取训练结果聚合（exit_code/summary/metrics/artifacts/log tail），log_tail 获取训练日志末尾。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "include_result": {"type": "boolean", "default": False},
                "log_tail": {"type": "integer", "default": 0},
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "job_cancel",
        "description": "取消 k11s 任务（排队或运行中）。",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "job_download",
        "description": "把 k11s 任务产物取回到本地。不传 name 下载整个 artifacts.zip（extract=true 时解压到 dest_path 目录）；传 name 下载单个产物文件。dest_path 省略时落到 /tmp/opencode/k11s/。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "name": {"type": "string", "description": "单个产物相对路径；省略则下载 zip"},
                "dest_path": {"type": "string", "description": "本地目标文件或解压目录"},
                "extract": {"type": "boolean", "default": False},
                "timeout_seconds": {"type": "integer", "default": 600},
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "training_capabilities",
        "description": "获取 k11s 训练能力：runtime、限额、各 kind 的 recipe schema、已登记模型/数据集/脚本等。提交训练前用它确认参数。",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "training_submit",
        "description": "提交 k11s 训练作业（assoc_train/assoc_retriever/assoc_probe/custom）。自动检查并拒绝在 acemusic 占用 GPU 时提交（force=true 可覆盖）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["assoc_train", "assoc_retriever", "assoc_probe", "custom"]},
                "base_model": {"type": "string"},
                "dataset": {"type": "string"},
                "probe_job_id": {"type": "string"},
                "script_id": {"type": "string"},
                "script_args": {"type": "array", "items": {"type": "string"}},
                "recipe": {"type": "object"},
                "resume_checkpoint_id": {"type": "string"},
                "timeout_seconds": {"type": "integer"},
                "runtime": {"type": "string"},
                "force": {"type": "boolean", "default": False},
            },
            "required": ["kind"],
        },
    },
    {
        "name": "scripts",
        "description": "管理 k11s 自定义训练脚本：action=list 列表、get/delete 按 script_id、upload 上传本地 .py 或归档（file_path 必填，归档可指定 entrypoint）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "get", "delete", "upload"], "default": "list"},
                "script_id": {"type": "string"},
                "file_path": {"type": "string", "description": "本地上传文件路径"},
                "name": {"type": "string"},
                "entrypoint": {"type": "string"},
                "description": {"type": "string"},
                "timeout_seconds": {"type": "integer", "default": 300},
            },
        },
    },
    {
        "name": "containers",
        "description": "查询 k11s 受管容器：action=list（默认查看全部 Key，可按状态筛选）、get（详情）、quota（当前 Key 配额与用量）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "get", "quota"], "default": "list"},
                "container_id": {"type": "string"},
                "actual_state": {"type": "string"},
                "include_destroyed": {"type": "boolean", "default": False},
                "all": {"type": "boolean", "default": True},
                "limit": {"type": "integer", "default": 50},
                "offset": {"type": "integer", "default": 0},
            },
        },
    },
    {
        "name": "container_create",
        "description": "在 k11s 注册受管容器（仅入库不启动，随后用 container_action action=start）。字段按网关 ContainerCreateRequest；gpu_mode=exclusive/shared 时会检查 acemusic 冲突。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "image": {"type": "string"},
                "command": {"type": "array", "items": {"type": "string"}},
                "args": {"type": "array", "items": {"type": "string"}},
                "working_dir": {"type": "string"},
                "env": {"type": "object", "additionalProperties": {"type": "string"}},
                "volumes": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "mount_path": {"type": "string"}, "read_only": {"type": "boolean"}}, "required": ["name", "mount_path"]}},
                "ports": {"type": "array", "items": {"type": "object", "properties": {"container_port": {"type": "integer"}, "protocol": {"type": "string", "default": "tcp"}}, "required": ["container_port"]}},
                "cpu_cores": {"type": "number"},
                "memory_mib": {"type": "integer"},
                "gpu_mode": {"type": "string", "enum": ["none", "exclusive", "shared"]},
                "vram_budget_mib": {"type": "integer"},
                "pids_limit": {"type": "integer"},
                "shm_size_mib": {"type": "integer"},
                "max_runtime_seconds": {"type": "integer"},
                "profile": {"type": "string", "enum": ["test", "production"]},
                "persistent": {"type": "boolean"},
                "auto_sleep_seconds": {"type": "integer"},
                "destroy_after_seconds": {"type": "integer"},
                "idempotency_key": {"type": "string"},
                "force": {"type": "boolean", "default": False},
            },
            "required": ["name", "image"],
        },
    },
    {
        "name": "container_action",
        "description": "操作 k11s 容器：action=start/stop/destroy/heartbeat/update/logs。start GPU 容器前检查 acemusic；update 需提供 patch 对象（按 ContainerPatchRequest）；logs 可设 tail/timestamps；destroy 可设 remove_volumes。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "container_id": {"type": "string"},
                "action": {"type": "string", "enum": ["start", "stop", "destroy", "heartbeat", "logs", "update"]},
                "patch": {"type": "object"},
                "tail": {"type": "integer", "default": 200},
                "timestamps": {"type": "boolean", "default": False},
                "remove_volumes": {"type": "boolean", "default": False},
                "idempotency_key": {"type": "string"},
                "force": {"type": "boolean", "default": False},
            },
            "required": ["container_id", "action"],
        },
    },
    {
        "name": "container_proxy",
        "description": "通过 k11s 网关代理访问运行中容器的已发布端口，例如容器里起的 HTTP API。可传 JSON body/headers；save_to 可把响应保存到本地文件（GET 走流式下载）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "container_id": {"type": "string"},
                "port": {"type": "integer"},
                "method": {"type": "string", "default": "GET"},
                "path": {"type": "string", "default": "/"},
                "body": {},
                "headers": {"type": "object", "additionalProperties": {"type": "string"}},
                "save_to": {"type": "string"},
                "timeout_seconds": {"type": "integer", "default": 120},
            },
            "required": ["container_id", "port"],
        },
    },
    {
        "name": "container_files",
        "description": "查看/取回 k11s 受管容器的卷文件（xiaoboserver /ssd/7a40/gpu-gateway/data/containers/volumes/<id>/<volume> 下）。不传 dest_path 列出目录/文件信息；传 dest_path 下载文件，或将目录打包解到本地目录。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "container_id": {"type": "string"},
                "volume": {"type": "string", "description": "卷名，例如 workspace"},
                "path": {"type": "string", "description": "卷内相对路径，默认根目录"},
                "dest_path": {"type": "string", "description": "本地目标文件或目录"},
                "max_entries": {"type": "integer", "default": 200},
                "max_bytes": {"type": "integer", "default": 536870912, "description": "目录下载大小上限（默认 512MiB）；0 不限制"},
                "timeout_seconds": {"type": "integer", "default": 900},
            },
            "required": ["container_id", "volume"],
        },
    },
    {
        "name": "acemusic_status",
        "description": "查看 xiaoboserver 上 acemusic 服务状态（acemusic ps --json，不会启动服务）：running/readiness/busy/generating 等。",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "acemusic_start",
        "description": "启动 acemusic 常驻服务并等待模型就绪（约 150s，占用约 14GB 显存）。启动前检查 k11s 网关是否空闲，忙则拒绝（force=true 可跳过检查）。",
        "inputSchema": {
            "type": "object",
            "properties": {"force": {"type": "boolean", "default": False}},
        },
    },
    {
        "name": "acemusic_stop",
        "description": "停止 acemusic 服务并释放模型显存。提交任何 k11s GPU 任务前调用它。",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "acemusic_generate",
        "description": "用 acemusic 生成歌曲并可选取回本地。按需自动启动服务（检查网关空闲）、等待就绪、运行 acemusic run --json、可选下载到 dest_path。默认生成后保留服务（stop_after=true 可自动停止释放 GPU）；提交网关 GPU 任务前先 acemusic_stop。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "风格/乐器/情绪/人声/速度描述"},
                "duration": {"type": "integer", "description": "秒，1..600"},
                "lyrics": {"type": "string", "description": "歌词文本，可含换行"},
                "seed": {"type": "integer"},
                "format": {"type": "string", "enum": ["flac", "mp3", "wav"], "default": "flac"},
                "filename": {"type": "string", "description": "输出相对路径（位于 /ssd/p5520/acemusic/outputs 下），默认自动命名"},
                "dest_path": {"type": "string", "description": "本地保存路径（可选）"},
                "start_if_needed": {"type": "boolean", "default": True},
                "stop_after": {"type": "boolean", "default": False},
                "force_start": {"type": "boolean", "default": False},
                "whole_song": {"type": "boolean", "default": False},
                "concurrency": {"type": "integer"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "acemusic_library",
        "description": "访问 acemusic 曲库（需服务已运行，不会隐式启动）：action=list 列出歌曲、show 查看歌曲、export 把歌曲导出并取回本地（需 song 和 dest_path，可指定 format）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "show", "export"], "default": "list"},
                "limit": {"type": "integer", "default": 20},
                "song": {"type": "string", "description": "歌曲 ID、唯一前缀或精确标题"},
                "dest_path": {"type": "string"},
                "format": {"type": "string", "enum": ["flac", "mp3", "wav"], "default": "flac"},
            },
        },
    },
]

def _workspace_request_json(method, path, body=None):
    if not isinstance(method, str) or method.upper() not in ("GET", "POST", "PUT", "PATCH", "DELETE"):
        raise ToolError("method 必须是 GET/POST/PUT/PATCH/DELETE")
    if not isinstance(path, str) or not path.startswith("/"):
        raise ToolError("path 必须以 / 开头")
    return api_json(method.upper(), path, body=body, timeout=300)


WORKSPACE_TOOLS = []
WORKSPACE_FUNCS = {}
if SURFACE == "local" or CODEX_MANAGER:
    import workspaces

    _workspace_tools, _workspace_funcs = workspaces.register(_workspace_request_json, ToolError)
    WORKSPACE_TOOLS = list(_workspace_tools or [])
    WORKSPACE_FUNCS = dict(_workspace_funcs or {})

def _surface_tools():
    tools = remote_tools.surface_tools(SURFACE, GPU_TOOLS, WORKSPACE_TOOLS)
    if CODEX_MANAGER:
        return tools + WORKSPACE_TOOLS
    if SPLIT_DISPATCH:
        return [t for t in tools if t['name'] not in AGY_REMOTE_TOOL_NAMES]
    return tools


TOOLS = _surface_tools()


def _instructions():
    if CODEX_MANAGER:
        return '仅 Codex 主代理管理远端 AGY 和工作区，禁止通过 ocgo 或其他代理转派。未放行不登录、不调用。确认授权后先查远端额度，使用同步返回的 cwd 异步派发，中断先查原任务。终态由本机捕获摘要，复核后下载验收。'
    if SPLIT_DISPATCH:
        return 'OpenCode 主控管理工作区，只有 antigravity 调度员可以在用户放行后管理远端 AGY。禁用通用 API 代派。记忆直连本机。共享 RTX 4090 没有仲裁，提交 GPU 作业前先查 overview 并停止 acemusic。'
    return remote_tools.instructions(SURFACE, SURFACE_ERROR)


TOOL_FUNCS = {
    "overview": tool_overview,
    "api": tool_api,
    "jobs": tool_jobs,
    "job_get": tool_job_get,
    "job_cancel": tool_job_cancel,
    "job_download": tool_job_download,
    "training_capabilities": tool_training_capabilities,
    "training_submit": tool_training_submit,
    "scripts": tool_scripts,
    "containers": tool_containers,
    "container_create": tool_container_create,
    "container_action": tool_container_action,
    "container_proxy": tool_container_proxy,
    "container_files": tool_container_files,
    "acemusic_status": tool_acemusic_status,
    "acemusic_start": tool_acemusic_start,
    "acemusic_stop": tool_acemusic_stop,
    "acemusic_generate": tool_acemusic_generate,
    "acemusic_library": tool_acemusic_library,
}
for _name in MEMORY_TOOL_NAMES:
    TOOL_FUNCS[_name] = _memory_wrapper(_name)
for _name in AGY_REMOTE_TOOL_NAMES:
    TOOL_FUNCS[_name] = _agy_remote_wrapper(_name)
for _wname, _wfunc in WORKSPACE_FUNCS.items():
    if _wname in TOOL_FUNCS:
        raise RuntimeError(f"workspace 工具与内置工具重名: {_wname}")
    TOOL_FUNCS[_wname] = _wfunc


def _render_result(data, is_error=False):
    if isinstance(data, str):
        text = data
    else:
        text = json.dumps(data, ensure_ascii=False, indent=1, default=str)
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT] + f"\n... [truncated {len(text) - MAX_TEXT} chars]"
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _handle_call(params):
    name = params.get("name")
    arguments = params.get("arguments") or {}
    if not isinstance(arguments, dict):
        return _render_result("arguments 必须是对象", True)
    if SURFACE == "invalid":
        detail = remote_tools.rejection_message(SURFACE, name)
        if SURFACE_ERROR:
            detail = detail + ": " + SURFACE_ERROR
        return _render_result(detail, True)
    if not isinstance(name, str) or not any(t['name'] == name for t in _surface_tools()):
        return _render_result(remote_tools.rejection_message(SURFACE, name), True)
    func = TOOL_FUNCS.get(name)
    if not func:
        return _render_result(f"未知工具: {name}", True)
    try:
        return _render_result(func(arguments), False)
    except (ToolError, remote_tools.RemoteToolError) as exc:
        return _render_result(str(exc), True)
    except Exception as exc:
        log("tool error " + name + ": " + traceback.format_exc())
        return _render_result(f"内部错误: {type(exc).__name__}: {exc}", True)


def _send(message):
    sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _handle(message):
    if not isinstance(message, dict):
        return None
    msg_id = message.get("id")
    method = message.get("method")
    params = message.get("params") or {}
    if method == "initialize":
        protocol = params.get("protocolVersion") or "2025-06-18"
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": protocol,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": _instructions(),
            },
        }
    if method == "notifications/initialized" or (msg_id is None and method and method.startswith("notifications/")):
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": _surface_tools()}}
    if method == "tools/call":
        if msg_id is None:
            return None
        return {"jsonrpc": "2.0", "id": msg_id, "result": _handle_call(params)}
    if msg_id is None:
        return None
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except Exception as exc:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            continue
        try:
            response = _handle(message)
        except Exception as exc:
            log("handler error: " + traceback.format_exc())
            if isinstance(message, dict) and message.get("id") is not None:
                response = {"jsonrpc": "2.0", "id": message.get("id"), "error": {"code": -32603, "message": str(exc)}}
            else:
                response = None
        if response is not None:
            _send(response)


if __name__ == "__main__":
    main()
