#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import re
import ssl
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

BRIDGE_URL = "http://127.0.0.1:4748/mcp"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
RELAY_TOOLS = ("memory_search", "memory_list", "memory_profile")
ITEM_FIELDS = (
    "id",
    "type",
    "content",
    "memoryType",
    "similarity",
    "createdAt",
    "updatedAt",
)
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_PAGE_SIZE = 50
MAX_QUERY_LENGTH = 8000
MAX_ITEMS = 50
JOB_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
PROFILE_SECTIONS = ("preferences", "patterns", "workflows")
REDACTED = "[redacted]"
MAX_CONTENT_BYTES = 4096
MAX_RESULT_BYTES = 64 * 1024
MAX_PROFILE_ITEMS_PER_SECTION = 20
MAX_PROFILE_RAW_ITEMS = 100
MAX_PROFILE_CATEGORY_BYTES = 128
MAX_PROFILE_DESCRIPTION_BYTES = 800
MAX_PROFILE_BYTES = 16 * 1024
_SENSITIVE_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL),
    re.compile(r"(?i)\b(?:https?|ftp|ssh|ws|wss)://[^\s\"'<>]+"),
    re.compile(r"(?i)(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"(?<!\d)(?:\+?86[-\s]?)?1[3-9]\d(?:[-\s]?\d{4}){2}(?!\d)"),
    re.compile(r"(?i)\b(?:[0-9a-f]{1,4}:){2,}[0-9a-f]{1,4}\b"),
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b"),
    re.compile(r"(?i)\b(?:localhost|[\w-]+\.(?:local|internal|lan|intranet|corp|localdomain)|[\w-]+\.home\.arpa)(?::\d{1,5})?\b"),
    re.compile(r"(?<![\w])(?:/(?:home|Users|ssd|root|etc|var|opt|srv|mnt|tmp|workspace|data|run|proc|sys)/[^\s,;)\]}'\"]*)"),
    re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*\b"),
    re.compile(r"(?i)\b(?:sk-[A-Za-z0-9_-]{8,}|pk-[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9]{8,}|github_pat_[A-Za-z0-9_]{8,}|glpat-[A-Za-z0-9_-]{8,}|xox[abprs]-[A-Za-z0-9-]{8,}|AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,})\b"),
    re.compile(r'''(?i)(["\']?)(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|private[_-]?key|client[_-]?secret|authorization|密码|口令)\1\s*[:=：]\s*(?:"[^"]*"|'[^']*'|[^\s,;}"\']+)'''),
    re.compile(r"(?:密码|口令)\s*[:=：]?\s*[^\s,;}\"']+"),
    re.compile(r'''(?i)\bbearer\s+(?:"[^"]*"|'[^']*'|[A-Za-z0-9._~+/=-]+)'''),
    re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
    re.compile(r"(?i)\b(?:mem|memory|prompt|profile|user|session|sess|key|job|ws|workspace|container|ct|node|task|trace|req|gpuk)_[A-Za-z0-9_-]{1,}\b"),
    re.compile(r"(?i)\b(?:user|account|org|project)-[A-Za-z0-9_-]{1,}\b"),
    re.compile(r'''(?i)(["\']?)\b(?:id|userid|user_id)\1\s*[:=：]\s*(?:"[^"]*"|'[^']*'|[^\s,;}"\']+)'''),
    re.compile(r"\b[A-Fa-f0-9]{16,}\b"),
    re.compile(r"\b(?=[A-Za-z0-9_-]{24,}\b)(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{24,}\b"),
)
ITEM_FIELDS = (
    "id",
    "type",
    "content",
    "memoryType",
    "similarity",
    "createdAt",
    "updatedAt",
)
MAX_QUERY_LENGTH = 8000
MAX_PAGE_SIZE = 50
MAX_ITEMS = 50
_TIMEOUT_RESULT = object()


class RelayClientError(Exception):
    pass


class ConfigError(RelayClientError):
    pass


class RelayJobError(RelayClientError):
    pass


class RelayBridgeError(RelayClientError):
    pass


class RelayDataError(RelayClientError):
    pass


@dataclass(frozen=True)
class RelayConfig:
    base_url: str
    key: str = field(repr=False)
    tag: str
    project_path: str
    poll_wait: int = 25
    bridge_timeout: float = 20.0
    reply_timeout: float = 15.0


def normalize_project_path(path: str) -> str:
    raw = (path or "").strip()
    if not raw:
        raise ConfigError("K11S_RELAY_PROJECT_PATH 不能为空")
    normalized = os.path.normpath(os.path.expanduser(raw))
    if not os.path.isabs(normalized):
        raise ConfigError("K11S_RELAY_PROJECT_PATH 必须是绝对路径")
    return normalized


def derive_project_tag(path: str) -> str:
    normalized = normalize_project_path(path)
    digest = hashlib.sha256(("path:" + normalized).encode("utf-8")).hexdigest()[:16]
    return "opencode_project_" + digest


def validate_base_url(raw: str) -> str:
    value = (raw or "").strip().rstrip("/")
    if not value:
        raise ConfigError("K11S_BASE_URL 不能为空")
    parts = urlsplit(value)
    if parts.username or parts.password:
        raise ConfigError("K11S_BASE_URL 不允许包含凭据")
    if parts.query or parts.fragment:
        raise ConfigError("K11S_BASE_URL 不允许包含查询串或片段")
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    if not host:
        raise ConfigError("K11S_BASE_URL 缺少主机名")
    try:
        _ = parts.port
    except ValueError as exc:
        raise ConfigError("K11S_BASE_URL 端口无效") from exc
    if scheme == "https":
        pass
    elif scheme == "http":
        if host not in LOOPBACK_HOSTS:
            raise ConfigError("K11S_BASE_URL 必须使用 HTTPS（仅回环地址允许 HTTP）")
    else:
        raise ConfigError("K11S_BASE_URL 仅支持 HTTPS")
    path = parts.path.rstrip("/")
    return f"{scheme}://{parts.netloc}{path}"


def _parse_poll_wait(raw: str) -> int:
    if not raw:
        return 25
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ConfigError("K11S_RELAY_POLL_WAIT 必须为整数") from exc
    if value < 0 or value > 60:
        raise ConfigError("K11S_RELAY_POLL_WAIT 超出范围")
    return value


def load_config(env: Mapping[str, str] | None = None) -> RelayConfig:
    source = os.environ if env is None else env
    base_url = validate_base_url(source.get("K11S_BASE_URL", ""))
    key_file_raw = (source.get("K11S_RELAY_KEY_FILE", "") or "").strip()
    if not key_file_raw:
        raise ConfigError("缺少 K11S_RELAY_KEY_FILE")
    try:
        key = Path(key_file_raw).expanduser().read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ConfigError("无法读取 K11S_RELAY_KEY_FILE") from exc
    if not key:
        raise ConfigError("K11S_RELAY_KEY_FILE 为空")
    tag = (source.get("K11S_RELAY_TAG", "") or "").strip()
    if not tag:
        raise ConfigError("缺少 K11S_RELAY_TAG")
    project_path = normalize_project_path(source.get("K11S_RELAY_PROJECT_PATH", "") or "")
    expected = derive_project_tag(project_path)
    if tag != expected:
        raise ConfigError("K11S_RELAY_TAG 与 K11S_RELAY_PROJECT_PATH 不匹配")
    poll_wait = _parse_poll_wait(source.get("K11S_RELAY_POLL_WAIT", "") or "")
    return RelayConfig(
        base_url=base_url,
        key=key,
        tag=tag,
        project_path=project_path,
        poll_wait=poll_wait,
    )


def http_request(
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], bytes]:
    parts = urlsplit(url)
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    if not host:
        raise RelayClientError("无效请求地址")
    if scheme == "https":
        connection: http.client.HTTPConnection = http.client.HTTPSConnection(
            host,
            parts.port or 443,
            timeout=timeout,
            context=ssl.create_default_context(),
        )
    elif scheme == "http":
        if host not in LOOPBACK_HOSTS:
            raise RelayClientError("仅允许回环 HTTP")
        connection = http.client.HTTPConnection(host, parts.port or 80, timeout=timeout)
    else:
        raise RelayClientError("不支持的请求协议")
    path = parts.path or "/"
    if parts.query:
        path = path + "?" + parts.query
    try:
        connection.request(method.upper(), path, body=body, headers=headers or {})
        response = connection.getresponse()
        status = response.status
        if status in (301, 302, 303, 307, 308):
            raise RelayClientError("拒绝跟随重定向")
        raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise RelayClientError("响应过大")
        response_headers = {key.lower(): value for key, value in response.getheaders()}
        return status, response_headers, raw
    except RelayClientError:
        raise
    except (OSError, http.client.HTTPException) as exc:
        raise RelayClientError(f"HTTP 请求失败: {type(exc).__name__}") from None
    finally:
        connection.close()


def gateway_request(
    config: RelayConfig,
    method: str,
    path: str,
    body_obj: Any | None = None,
    timeout: float = 10.0,
) -> tuple[int, bytes]:
    if not path.startswith("/"):
        path = "/" + path
    url = config.base_url + path
    headers = {
        "Authorization": "Bearer " + config.key,
        "Accept": "application/json",
        "User-Agent": "k11s-memory-relay/1.0",
    }
    data: bytes | None = None
    if body_obj is not None:
        data = json.dumps(body_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
    status, _response_headers, raw = http_request(method, url, headers=headers, body=data, timeout=timeout)
    if status in (301, 302, 303, 307, 308):
        raise RelayClientError("拒绝跟随重定向")
    return status, raw


def sanitize_sensitive(text: str) -> str:
    if not isinstance(text, str) or not text:
        return ""
    value = text
    for pattern in _SENSITIVE_PATTERNS:
        value = pattern.sub(REDACTED, value)
    return re.sub(r"(?:\[redacted\]\s*){2,}", REDACTED + " ", value)


def _truncate_utf8(text: str, max_bytes: int) -> tuple[str, bool]:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text, False
    return raw[:max_bytes].decode("utf-8", errors="ignore"), True


def _has_meaningful_text(text: str) -> bool:
    return any(ch.isalnum() for ch in text.replace(REDACTED, ""))


def _encoded_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _valid_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _compact_profile_item(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    raw_category = item.get("category")
    description = item.get("description")
    if not isinstance(description, str):
        return None
    category: str | None = None
    if raw_category is not None:
        if not isinstance(raw_category, str):
            return None
        category = " ".join(sanitize_sensitive(raw_category).split())
        category, _ = _truncate_utf8(category, MAX_PROFILE_CATEGORY_BYTES)
        category = category.strip()
        if not category or not _has_meaningful_text(category):
            return None
    description = " ".join(sanitize_sensitive(description).split())
    description, _ = _truncate_utf8(description, MAX_PROFILE_DESCRIPTION_BYTES)
    description = description.strip()
    if not description:
        return None
    if not _has_meaningful_text(description):
        return None
    out: dict[str, Any] = {}
    if category is not None:
        out["category"] = category
    out["description"] = description
    if item.get("frequency") is not None:
        frequency = item["frequency"]
        if not _valid_int(frequency) or frequency < 0:
            return None
        out["frequency"] = frequency
    if item.get("confidence") is not None:
        confidence = item["confidence"]
        if not _valid_number(confidence) or confidence < 0 or confidence > 1:
            return None
        out["confidence"] = confidence
    return out


def _fit_profile_budget(out: dict[str, Any], max_bytes: int = MAX_PROFILE_BYTES) -> dict[str, Any]:
    while _encoded_size(out) > max_bytes:
        sections = out["profileData"]
        multi = [
            name
            for name in PROFILE_SECTIONS
            if isinstance(sections.get(name), dict)
            and len(sections[name].get("items", [])) > 1
        ]
        candidates = multi or [
            name
            for name in PROFILE_SECTIONS
            if isinstance(sections.get(name), dict) and sections[name].get("items")
        ]
        if not candidates:
            out["profileData"] = {}
            out["truncated"] = True
            break
        target = max(candidates, key=lambda name: _encoded_size({name: sections[name]}))
        section = sections[target]
        section["items"].pop()
        section["returned"] = len(section["items"])
        out["truncated"] = True
    return out


def sanitize_profile_data(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise RelayDataError("画像数据必须是 JSON 对象")
    profile_data = data.get("profileData")
    if profile_data is not None and not isinstance(profile_data, dict):
        raise RelayDataError("画像数据 profileData 格式错误")
    truncated = data.get("truncated") is True
    sections: dict[str, Any] = {}
    if isinstance(profile_data, dict):
        for name in PROFILE_SECTIONS:
            if name not in profile_data:
                continue
            raw_section = profile_data[name]
            if not isinstance(raw_section, dict):
                raise RelayDataError("画像分区格式错误")
            raw_items = raw_section.get("items")
            if not isinstance(raw_items, list):
                raise RelayDataError("画像分区缺少 items")
            raw_total = raw_section.get("total")
            if raw_total is None:
                total = len(raw_items)
            elif not _valid_int(raw_total) or raw_total < 0:
                raise RelayDataError("画像分区 total 格式错误")
            else:
                total = raw_total
            if len(raw_items) > MAX_PROFILE_RAW_ITEMS:
                truncated = True
                raw_items = raw_items[:MAX_PROFILE_RAW_ITEMS]
            if len(raw_items) > MAX_PROFILE_ITEMS_PER_SECTION:
                truncated = True
            items: list[dict[str, Any]] = []
            for raw_item in raw_items[:MAX_PROFILE_ITEMS_PER_SECTION]:
                compact = _compact_profile_item(raw_item)
                if compact is not None:
                    items.append(compact)
            if len(items) < len(raw_items[:MAX_PROFILE_ITEMS_PER_SECTION]):
                truncated = True
            if total < len(items):
                total = len(items)
            if total > len(items):
                truncated = True
            sections[name] = {"total": total, "returned": len(items), "items": items}
    out: dict[str, Any] = {"profileData": sections, "truncated": truncated}
    return _fit_profile_budget(out)


def _parse_int(args: dict[str, Any], key: str, default: int, minimum: int, maximum: int | None) -> int:
    value = args.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        raise RelayJobError(f"参数 {key} 必须是整数")
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        number = int(value.strip())
    else:
        raise RelayJobError(f"参数 {key} 必须是整数")
    if number < minimum:
        raise RelayJobError(f"参数 {key} 小于下限")
    if maximum is not None and number > maximum:
        number = maximum
    return number


def validate_job(config: RelayConfig, job: Any) -> tuple[str, str, dict[str, Any]]:
    if not isinstance(job, dict):
        raise RelayJobError("任务格式错误")
    if set(job) - {"id", "tool", "arguments", "tag"}:
        raise RelayJobError("任务包含未知字段")
    job_id = job.get("id")
    if not isinstance(job_id, str) or not JOB_ID_RE.fullmatch(job_id):
        raise RelayJobError("任务 id 无效")
    raw_tag = job.get("tag")
    if not isinstance(raw_tag, str) or raw_tag.strip() != config.tag:
        raise RelayJobError("任务 tag 不匹配")
    tool = job.get("tool")
    if tool not in RELAY_TOOLS:
        raise RelayJobError("不允许的工具")
    arguments = job.get("arguments")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise RelayJobError("工具参数格式错误")
    if tool == "memory_search":
        allowed = {"query", "page", "pageSize", "tag"}
    elif tool == "memory_list":
        allowed = {"page", "pageSize", "tag"}
    else:
        allowed = {"tag"}
    for key in arguments:
        if not isinstance(key, str):
            raise RelayJobError("参数名必须是字符串")
        if key == "projectPath":
            raise RelayJobError("禁止参数 projectPath")
        if key == "includePrompts":
            raise RelayJobError("禁止参数 includePrompts")
        if key not in allowed:
            raise RelayJobError("不支持的工具参数")
    if "tag" in arguments:
        raw_arg_tag = arguments["tag"]
        if isinstance(raw_arg_tag, str):
            values = [raw_arg_tag.strip()]
        elif isinstance(raw_arg_tag, list) and all(isinstance(item, str) for item in raw_arg_tag):
            values = [item.strip() for item in raw_arg_tag]
        else:
            raise RelayJobError("参数 tag 格式错误")
        if not values or any(value != config.tag for value in values):
            raise RelayJobError("参数 tag 与配置不匹配")
    rebuilt: dict[str, Any] = {"tag": config.tag}
    if tool == "memory_search":
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise RelayJobError("参数 query 不能为空")
        if len(query) > MAX_QUERY_LENGTH:
            raise RelayJobError("参数 query 过长")
        rebuilt["query"] = query.strip()
        rebuilt["page"] = _parse_int(arguments, "page", 1, 1, None)
        rebuilt["pageSize"] = _parse_int(arguments, "pageSize", 10, 1, MAX_PAGE_SIZE)
    elif tool == "memory_list":
        rebuilt["page"] = _parse_int(arguments, "page", 1, 1, None)
        rebuilt["pageSize"] = _parse_int(arguments, "pageSize", 20, 1, MAX_PAGE_SIZE)
        rebuilt["includePrompts"] = False
    return job_id, tool, rebuilt


def build_bridge_payload(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if tool not in RELAY_TOOLS:
        raise RelayJobError("不允许的工具")
    clean: dict[str, Any] = {}
    if tool == "memory_search":
        clean["query"] = str(arguments["query"])
        clean["page"] = int(arguments["page"])
        clean["pageSize"] = int(arguments["pageSize"])
    elif tool == "memory_list":
        clean["page"] = int(arguments["page"])
        clean["pageSize"] = int(arguments["pageSize"])
        clean["includePrompts"] = False
    clean["tag"] = str(arguments["tag"])
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": clean},
    }


def _parse_mcp_payload(headers: dict[str, str], raw: bytes) -> dict[str, Any]:
    if not raw:
        raise RelayBridgeError("本机记忆服务返回空响应")
    content_type = headers.get("content-type", "")
    if "text/event-stream" in content_type.lower():
        parsed: Any = None
        for line in raw.decode("utf-8", errors="replace").splitlines():
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if not chunk or chunk == "[DONE]":
                continue
            try:
                parsed = json.loads(chunk)
            except json.JSONDecodeError:
                continue
        if not isinstance(parsed, dict):
            raise RelayBridgeError("本机记忆服务返回无法解析")
        return parsed
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RelayBridgeError("本机记忆服务返回非 JSON") from exc
    if not isinstance(parsed, dict):
        raise RelayBridgeError("本机记忆服务返回格式错误")
    return parsed


def call_bridge(config: RelayConfig, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    payload = build_bridge_payload(tool, arguments)
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    status, headers, raw = http_request(
        "POST",
        BRIDGE_URL,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        body=body,
        timeout=config.bridge_timeout,
    )
    if status != 200:
        raise RelayBridgeError(f"本机记忆服务返回 HTTP {status}")
    message = _parse_mcp_payload(headers, raw)
    if "error" in message:
        raise RelayBridgeError("本机记忆服务返回错误")
    result = message.get("result")
    if not isinstance(result, dict):
        raise RelayBridgeError("本机记忆服务返回格式错误")
    if result.get("isError"):
        raise RelayBridgeError("本机记忆服务返回工具错误")
    texts: list[str] = []
    content = result.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
    text = "\n".join(texts).strip()
    if not text:
        raise RelayBridgeError("本机记忆服务返回空结果")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RelayBridgeError("本机记忆服务返回无法解析") from exc
    if not isinstance(parsed, dict):
        raise RelayBridgeError("本机记忆服务返回格式错误")
    return parsed


def _filter_item(item: Any, config: RelayConfig) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    if item.get("type") != "memory":
        return None
    content = item.get("content")
    if not isinstance(content, str) or not content.strip():
        return None
    content = sanitize_sensitive(content)
    content, _ = _truncate_utf8(content, MAX_CONTENT_BYTES)
    if not content.strip():
        return None
    container_tag = item.get("containerTag")
    project_path = item.get("projectPath")
    has_container_tag = container_tag is not None and container_tag != ""
    has_project_path = project_path is not None and project_path != ""
    if not has_container_tag and not has_project_path:
        return None
    if has_container_tag:
        if not isinstance(container_tag, str) or container_tag != config.tag:
            return None
    if has_project_path:
        if (
            not isinstance(project_path, str)
            or not os.path.isabs(project_path)
            or project_path != config.project_path
        ):
            return None
    filtered: dict[str, Any] = {}
    for field_name in ITEM_FIELDS:
        if field_name in item and item[field_name] is not None:
            filtered[field_name] = item[field_name]
    filtered["content"] = content
    filtered["containerTag"] = config.tag
    return filtered


def filter_payload(payload: Any, config: RelayConfig, tool: str | None = None) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise RelayDataError("上游结果格式错误")
    if tool == "memory_profile" or (tool is None and "profileData" in payload):
        return sanitize_profile_data(payload)
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raise RelayDataError("上游结果缺少 items")
    if len(raw_items) > MAX_ITEMS:
        raise RelayDataError("上游结果条目过多")
    out: dict[str, Any] = {"items": []}
    for item in raw_items:
        filtered = _filter_item(item, config)
        if filtered is not None:
            out["items"].append(filtered)
    for key in ("total", "page", "pageSize", "totalPages"):
        if key not in payload:
            continue
        value = payload[key]
        if value is None:
            out[key] = None
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RelayDataError(f"上游结果字段 {key} 格式错误")
        out[key] = value
    while out["items"] and _encoded_size(out) > MAX_RESULT_BYTES:
        out["items"].pop()
    return out


def process_job(config: RelayConfig, job: Any) -> dict[str, Any]:
    raw_id = job.get("id") if isinstance(job, dict) else None
    safe_id = raw_id if isinstance(raw_id, str) and JOB_ID_RE.fullmatch(raw_id) else None
    if safe_id is None:
        raise RelayJobError("任务缺少有效 id")
    try:
        job_id, tool, arguments = validate_job(config, job)
    except RelayJobError:
        return {"id": safe_id, "ok": False, "error": "中继任务校验失败"}
    try:
        payload = call_bridge(config, tool, arguments)
        data = filter_payload(payload, config, tool)
    except (RelayBridgeError, RelayDataError, RelayClientError):
        return {"id": safe_id, "ok": False, "error": "本机记忆服务调用失败"}
    return {"id": job_id, "ok": True, "data": data}


def run_once(config: RelayConfig) -> bool:
    wait = int(config.poll_wait)
    status, raw = gateway_request(
        config,
        "GET",
        f"/v1/memory/relay/next?wait={wait}",
        timeout=float(wait) + 15.0,
    )
    if status == 204:
        return False
    if status != 200:
        raise RelayClientError(f"网关 long-poll 返回 HTTP {status}")
    try:
        job = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RelayClientError("网关返回非 JSON") from exc
    if not isinstance(job, dict):
        raise RelayClientError("网关任务格式错误")
    reply = process_job(config, job)
    status, _raw = gateway_request(
        config,
        "POST",
        "/v1/memory/relay/reply",
        body_obj=reply,
        timeout=config.reply_timeout,
    )
    if status != 200:
        raise RelayClientError(f"网关 reply 返回 HTTP {status}")
    return True


def main() -> int:
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"[memory-relay] 配置错误: {exc}", file=sys.stderr)
        return 2
    delay = 0.5
    try:
        while True:
            try:
                run_once(config)
                delay = 0.5
            except RelayClientError as exc:
                print(f"[memory-relay] {exc}", file=sys.stderr)
                time.sleep(delay)
                delay = min(delay * 2, 10.0)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
