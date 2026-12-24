from __future__ import annotations

import http.client
import json
import re
import ssl
import urllib.parse

SERVER_NAME = "k11s"
SERVER_VERSION = "0.1.0"
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
DEFAULT_WAIT_GRACE = 30.0
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_SSE_BYTES = 8 * 1024 * 1024
MAX_SSE_LINE = 65536
SESSIONS = {}


class McpError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def parse_wait_seconds(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    text = str(value).strip().lower()
    if not text:
        return None
    units = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "": 1.0}
    total = 0.0
    idx = 0
    matched = False
    while idx < len(text):
        while idx < len(text) and text[idx].isspace():
            idx += 1
        if idx >= len(text):
            break
        match = re.match(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)?", text[idx:])
        if not match or match.end() == 0:
            return None
        number = float(match.group(1))
        unit = match.group(2) or ""
        total += number * units[unit]
        idx += match.end()
        matched = True
    return total if matched else None


def coordinate_timeout(base_timeout, arguments, grace=DEFAULT_WAIT_GRACE):
    base = float(base_timeout)
    wait = parse_wait_seconds(arguments.get("wait")) if isinstance(arguments, dict) else None
    if wait is None:
        return base
    return max(base, wait + float(grace))


def _parse_json_output(text):
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    decoder = json.JSONDecoder()
    candidates = [i for i, ch in enumerate(text) if ch in "{["]
    for idx in candidates:
        try:
            obj, _ = decoder.raw_decode(text[idx:])
            return obj
        except Exception:
            continue
    return None


def mcp_result_value(result, error_cls=McpError):
    if not isinstance(result, dict):
        return result
    content = result.get("content")
    texts = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                texts.append(str(item.get("text", "")))
    text = "\n".join(texts).strip()
    if result.get("isError"):
        raise error_cls(text or "上游工具返回错误")
    if not text:
        return result
    parsed = _parse_json_output(text)
    return parsed if parsed is not None else text


def _http_error(status):
    kind = "redirect" if 300 <= status < 400 else "http"
    return McpError(f"MCP 请求失败: status={status} type={kind}", status=status)


def _open_connection(url, timeout):
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise McpError("MCP 请求失败: type=url_scheme")
    if not parsed.hostname:
        raise McpError("MCP 请求失败: type=url_host")
    port = parsed.port or (443 if scheme == "https" else 80)
    if scheme == "https":
        return http.client.HTTPSConnection(
            parsed.hostname,
            port,
            timeout=timeout,
            context=ssl.create_default_context(),
        )
    return http.client.HTTPConnection(parsed.hostname, port, timeout=timeout)


def _iter_sse_events(response):
    total = 0
    data_lines = []

    def dispatch():
        if not data_lines:
            return None
        data = "\n".join(data_lines)
        data_lines.clear()
        chunk = data.strip()
        if not chunk or chunk == "[DONE]":
            return None
        try:
            return json.loads(chunk)
        except Exception:
            return None

    while True:
        raw = response.readline(MAX_SSE_LINE)
        if not raw:
            break
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        total += len(raw)
        if total > MAX_SSE_BYTES:
            raise McpError("MCP SSE 响应超限: type=sse_too_large")
        if len(raw) >= MAX_SSE_LINE and not raw.endswith(b"\n"):
            raise McpError("MCP SSE 行超限: type=sse_line_too_large")
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if line == "":
            obj = dispatch()
            if obj is not None:
                yield obj
            continue
        if line.startswith(":"):
            continue
        field, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if field == "data":
            data_lines.append(value)
    obj = dispatch()
    if obj is not None:
        yield obj


def _find_response(payload, request_id):
    items = payload if isinstance(payload, list) else [payload]
    for item in items:
        if not isinstance(item, dict):
            continue
        if "method" in item and item.get("id") is None:
            continue
        if item.get("id") is None:
            continue
        if item.get("id") == request_id or str(item.get("id")) == str(request_id):
            return item
    return None


def _extract_result(message):
    error = message.get("error")
    if error:
        if isinstance(error, dict):
            raise McpError(f"MCP 调用失败: code={error.get('code')} type=rpc_error")
        raise McpError("MCP 调用失败: type=rpc_error")
    return message.get("result")


class McpHttpClient:
    def __init__(
        self,
        url,
        *,
        token=None,
        error_cls=McpError,
        session_store=None,
        protocol_version=DEFAULT_PROTOCOL_VERSION,
    ):
        self.url = url
        self.token = token
        self.error_cls = error_cls
        self.sessions = SESSIONS if session_store is None else session_store
        self.protocol_version = protocol_version
        self._next_id = 0

    def _raise(self, exc):
        if self.error_cls is McpError or isinstance(exc, self.error_cls):
            raise exc
        raise self.error_cls(str(exc)) from exc

    def _new_id(self):
        self._next_id += 1
        return self._next_id

    def _headers(self, session_id):
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": f"{SERVER_NAME}-mcp/{SERVER_VERSION}",
            "MCP-Protocol-Version": self.protocol_version,
        }
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        return headers

    def _send_once(self, payload, timeout, *, session_id=None, request_id=None, expect_response=True):
        parsed = urllib.parse.urlsplit(self.url)
        target = parsed.path or "/"
        if parsed.query:
            target += "?" + parsed.query
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = self._headers(session_id)
        conn = None
        response = None
        try:
            try:
                conn = _open_connection(self.url, timeout)
            except McpError:
                raise
            except Exception as exc:
                raise McpError(f"MCP 请求失败: type={type(exc).__name__}") from exc
            try:
                conn.request("POST", target, body=body, headers=headers)
                response = conn.getresponse()
            except TimeoutError as exc:
                raise McpError("MCP 请求超时: type=timeout") from exc
            except Exception as exc:
                raise McpError(f"MCP 请求失败: type={type(exc).__name__}") from exc
            status = int(response.status)
            response_headers = {}
            for key, value in response.getheaders():
                response_headers[str(key).lower()] = str(value)
            if status >= 300:
                raise _http_error(status)
            if not expect_response:
                return None, response_headers
            content_type = response_headers.get("content-type", "").lower()
            if "text/event-stream" in content_type:
                matched = None
                try:
                    for obj in _iter_sse_events(response):
                        matched = _find_response(obj, request_id)
                        if matched is not None:
                            break
                except McpError:
                    raise
                except TimeoutError as exc:
                    raise McpError("MCP 读取超时: type=timeout") from exc
                except Exception as exc:
                    raise McpError(f"MCP 响应失败: type={type(exc).__name__}") from exc
                if matched is None:
                    raise McpError("MCP SSE 未匹配响应: type=sse_no_match")
                return _extract_result(matched), response_headers
            try:
                raw = response.read(MAX_JSON_BYTES + 1)
            except TimeoutError as exc:
                raise McpError("MCP 读取超时: type=timeout") from exc
            except Exception as exc:
                raise McpError(f"MCP 响应失败: type={type(exc).__name__}") from exc
            if isinstance(raw, str):
                raw = raw.encode("utf-8")
            if len(raw) > MAX_JSON_BYTES:
                raise McpError("MCP 响应过大: type=response_too_large")
            if not raw.strip():
                raise McpError("MCP 返回空响应: type=empty_response")
            try:
                payload_obj = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise McpError("MCP 返回非 JSON: type=json_error") from exc
            matched = _find_response(payload_obj, request_id)
            if matched is None:
                raise McpError("MCP 响应未匹配 rpc id: type=rpc_no_match")
            return _extract_result(matched), response_headers
        finally:
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _initialize(self, timeout):
        request_id = "__init__"
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "initialize",
            "params": {
                "protocolVersion": self.protocol_version,
                "capabilities": {},
                "clientInfo": {"name": f"{SERVER_NAME}-mcp", "version": SERVER_VERSION},
            },
        }
        _result, headers = self._send_once(
            payload,
            timeout,
            session_id=None,
            request_id=request_id,
            expect_response=True,
        )
        session_id = headers.get("mcp-session-id")
        self.sessions[self.url] = session_id or ""
        self._send_once(
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            min(float(timeout), 30.0),
            session_id=session_id or None,
            request_id=None,
            expect_response=False,
        )

    def _ensure_session(self, timeout):
        if self.url in self.sessions:
            return self.sessions.get(self.url) or None
        self._initialize(timeout)
        return self.sessions.get(self.url) or None

    def _rpc_impl(self, method, params, timeout, safe_retry):
        session_id = self._ensure_session(timeout)
        request_id = self._new_id()
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}
        try:
            result, _headers = self._send_once(
                payload,
                timeout,
                session_id=session_id,
                request_id=request_id,
                expect_response=True,
            )
            return result
        except McpError as exc:
            if exc.status != 404:
                raise
            self.sessions.pop(self.url, None)
            if not safe_retry or not session_id:
                raise
            retry_session = self._ensure_session(min(float(timeout), 30.0))
            retry_id = self._new_id()
            retry_payload = {"jsonrpc": "2.0", "id": retry_id, "method": method, "params": params or {}}
            result, _headers = self._send_once(
                retry_payload,
                timeout,
                session_id=retry_session,
                request_id=retry_id,
                expect_response=True,
            )
            return result

    def call_tool(self, tool_name, arguments, timeout=60, *, safe_retry=False):
        try:
            effective_timeout = coordinate_timeout(timeout, arguments)
            result = self._rpc_impl(
                "tools/call",
                {"name": tool_name, "arguments": dict(arguments or {})},
                effective_timeout,
                safe_retry,
            )
            return mcp_result_value(result, error_cls=McpError)
        except McpError as exc:
            self._raise(exc)


def mcp_call_tool(
    url,
    tool_name,
    arguments,
    *,
    token=None,
    timeout=60,
    safe_retry=False,
    error_cls=McpError,
    session_store=None,
):
    client = McpHttpClient(
        url,
        token=token,
        error_cls=error_cls,
        session_store=session_store,
    )
    return client.call_tool(tool_name, arguments, timeout=timeout, safe_retry=safe_retry)
