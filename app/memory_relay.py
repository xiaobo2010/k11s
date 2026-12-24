from __future__ import annotations

import asyncio
import json
import math
import re
import secrets
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
RELAY_TOOLS = ("memory_search", "memory_list", "memory_profile")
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


class RelayError(Exception):
    pass


class RelayOffline(RelayError):
    pass


class RelayBusy(RelayError):
    pass


class RelayTimeout(RelayError):
    pass


class RelayReplyRejected(RelayError):
    pass


class ToolArgumentError(RelayError):
    pass


class RelayDataError(RelayError):
    pass


def _parse_int(args: dict[str, Any], key: str, default: int, minimum: int, maximum: int | None) -> int:
    value = args.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        raise ToolArgumentError(f"参数 {key} 必须是整数")
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        number = int(value.strip())
    else:
        raise ToolArgumentError(f"参数 {key} 必须是整数")
    if number < minimum:
        raise ToolArgumentError(f"参数 {key} 必须 >= {minimum}")
    if maximum is not None and number > maximum:
        number = maximum
    return number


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


def validate_tool_arguments(tool: str, arguments: Any, tag: str) -> dict[str, Any]:
    if not tag:
        raise ToolArgumentError("记忆中继 tag 未配置")
    if tool not in RELAY_TOOLS:
        raise ToolArgumentError("只允许 memory_search / memory_list / memory_profile")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise ToolArgumentError("工具参数必须是 JSON 对象")
    if tool == "memory_search":
        allowed = {"query", "page", "pageSize", "tag"}
    elif tool == "memory_list":
        allowed = {"page", "pageSize", "tag"}
    else:
        allowed = {"tag"}
    for key in arguments:
        if not isinstance(key, str):
            raise ToolArgumentError("参数名必须是字符串")
        if key == "projectPath":
            raise ToolArgumentError("禁止参数 projectPath")
        if key == "includePrompts":
            raise ToolArgumentError("禁止参数 includePrompts")
        if key not in allowed:
            raise ToolArgumentError(f"不支持参数 {key[:64]}")
    if "tag" in arguments:
        raw_tag = arguments["tag"]
        if isinstance(raw_tag, str):
            values = [raw_tag.strip()]
        elif isinstance(raw_tag, list) and all(isinstance(item, str) for item in raw_tag):
            values = [item.strip() for item in raw_tag]
        else:
            raise ToolArgumentError("参数 tag 必须是字符串或字符串数组")
        if not values or any(value != tag for value in values):
            raise ToolArgumentError("参数 tag 与当前项目不匹配")
    out: dict[str, Any] = {}
    if tool == "memory_search":
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ToolArgumentError("参数 query 不能为空")
        if len(query) > MAX_QUERY_LENGTH:
            raise ToolArgumentError("参数 query 过长")
        out["query"] = query.strip()
        out["page"] = _parse_int(arguments, "page", 1, 1, None)
        out["pageSize"] = _parse_int(arguments, "pageSize", 10, 1, MAX_PAGE_SIZE)
    elif tool == "memory_list":
        out["page"] = _parse_int(arguments, "page", 1, 1, None)
        out["pageSize"] = _parse_int(arguments, "pageSize", 20, 1, MAX_PAGE_SIZE)
    return out


def sanitize_relay_data(data: Any, tag: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise RelayDataError("中继数据必须是 JSON 对象")
    if "profileData" in data:
        for key in data:
            if key not in {"profileData", "truncated"}:
                raise RelayDataError("中继数据包含未知字段")
        return sanitize_profile_data(data)
    allowed_top = {"items", "total", "page", "pageSize", "totalPages"}
    for key in data:
        if key not in allowed_top:
            raise RelayDataError("中继数据包含未知字段")
    raw_items = data.get("items")
    if not isinstance(raw_items, list):
        raise RelayDataError("中继数据缺少 items")
    if len(raw_items) > MAX_ITEMS:
        raise RelayDataError("中继数据条目过多")
    items: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        container_tag = item.get("containerTag")
        if not isinstance(container_tag, str) or container_tag != tag:
            continue
        if item.get("type") != "memory":
            continue
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        content = sanitize_sensitive(content)
        content, _ = _truncate_utf8(content, MAX_CONTENT_BYTES)
        if not content.strip():
            continue
        filtered: dict[str, Any] = {}
        for field in ITEM_FIELDS:
            if field in item and item[field] is not None:
                filtered[field] = item[field]
        filtered["content"] = content
        items.append(filtered)
    out: dict[str, Any] = {"items": items}
    for key in ("total", "page", "pageSize", "totalPages"):
        if key not in data:
            continue
        value = data[key]
        if value is None:
            out[key] = None
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RelayDataError(f"中继数据字段 {key} 格式错误")
        out[key] = value
    while out["items"] and _encoded_size(out) > MAX_RESULT_BYTES:
        out["items"].pop()
    return out


@dataclass
class _Job:
    id: str
    tool: str
    arguments: dict[str, Any]
    tag: str
    created: float
    future: asyncio.Future[dict[str, Any]]
    claimed_at: float | None = None


class MemoryRelay:
    def __init__(
        self,
        tag: str,
        *,
        max_pending: int = 32,
        max_inflight: int = 16,
        max_waiters: int = 64,
        request_timeout: float = 30.0,
        long_poll_wait: float = 25.0,
        online_grace: float = 10.0,
    ) -> None:
        self.tag = (tag or "").strip()
        self.max_pending = max(1, int(max_pending))
        self.max_inflight = max(1, int(max_inflight))
        self.max_waiters = max(1, int(max_waiters))
        self.request_timeout = max(0.05, float(request_timeout))
        self.long_poll_wait = max(0.0, float(long_poll_wait))
        self.online_grace = max(0.0, float(online_grace))
        self._lock = asyncio.Lock()
        self._pending: deque[_Job] = deque()
        self._inflight: dict[str, _Job] = {}
        self._waiters: deque[asyncio.Future[_Job]] = deque()
        self._last_poll: float | None = None
        self._counts = {
            "enqueued": 0,
            "claimed": 0,
            "completed": 0,
            "failed": 0,
            "timed_out": 0,
            "rejected": 0,
        }

    @property
    def enabled(self) -> bool:
        return bool(self.tag)

    def _online_locked(self) -> bool:
        for waiter in self._waiters:
            if not waiter.done():
                return True
        if self._last_poll is None:
            return False
        return (time.monotonic() - self._last_poll) <= self.online_grace

    def _remove_job_locked(self, job_id: str) -> _Job | None:
        for index, job in enumerate(self._pending):
            if job.id == job_id:
                del self._pending[index]
                return job
        return self._inflight.pop(job_id, None)

    def _cleanup_locked(self) -> None:
        now = time.monotonic()
        self._waiters = deque(waiter for waiter in self._waiters if not waiter.done())
        expired_pending = [job for job in self._pending if now - job.created > self.request_timeout]
        for job in expired_pending:
            removed = self._remove_job_locked(job.id)
            if removed is None:
                continue
            self._counts["timed_out"] += 1
            if not removed.future.done():
                removed.future.set_result(_TIMEOUT_RESULT)
        expired_inflight = [
            job_id
            for job_id, job in self._inflight.items()
            if now - (job.claimed_at if job.claimed_at is not None else job.created) > self.request_timeout
        ]
        for job_id in expired_inflight:
            job = self._inflight.pop(job_id, None)
            if job is None:
                continue
            self._counts["timed_out"] += 1
            if not job.future.done():
                job.future.set_result(_TIMEOUT_RESULT)
        self._dispatch_locked()

    def _dispatch_locked(self) -> None:
        while self._pending and self._waiters and len(self._inflight) < self.max_inflight:
            waiter = self._waiters.popleft()
            if waiter.done():
                continue
            job = self._pending.popleft()
            job.claimed_at = time.monotonic()
            self._inflight[job.id] = job
            self._counts["claimed"] += 1
            waiter.set_result(job)

    @staticmethod
    def _job_payload(job: _Job) -> dict[str, Any]:
        return {
            "id": job.id,
            "tool": job.tool,
            "arguments": dict(job.arguments),
            "tag": job.tag,
        }

    async def enqueue(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.tag:
            raise RelayOffline()
        async with self._lock:
            self._cleanup_locked()
            if not self._online_locked():
                self._counts["rejected"] += 1
                raise RelayOffline()
            if len(self._pending) >= self.max_pending:
                self._counts["rejected"] += 1
                raise RelayBusy()
            loop = asyncio.get_running_loop()
            job = _Job(
                id=secrets.token_hex(16),
                tool=tool,
                arguments=dict(arguments),
                tag=self.tag,
                created=time.monotonic(),
                future=loop.create_future(),
            )
            self._pending.append(job)
            self._counts["enqueued"] += 1
            self._dispatch_locked()
            job_id = job.id
            future = job.future
        try:
            result = await asyncio.wait_for(asyncio.shield(future), timeout=self.request_timeout)
            if result is _TIMEOUT_RESULT:
                raise RelayTimeout()
            return result
        except asyncio.TimeoutError:
            await self._abort(job_id)
            raise RelayTimeout() from None
        except asyncio.CancelledError:
            await self._abort(job_id)
            raise

    async def _abort(self, job_id: str) -> bool:
        async with self._lock:
            job = self._remove_job_locked(job_id)
            if job is None:
                return False
            self._counts["timed_out"] += 1
            if not job.future.done():
                job.future.set_result(_TIMEOUT_RESULT)
            return True

    async def next(self, wait: float | None = None) -> dict[str, Any] | None:
        if not self.tag:
            return None
        wait_value = self.long_poll_wait if wait is None else float(wait)
        if wait_value < 0:
            wait_value = 0
        if wait_value > self.long_poll_wait:
            wait_value = self.long_poll_wait
        waiter: asyncio.Future[_Job] | None = None
        async with self._lock:
            self._cleanup_locked()
            self._last_poll = time.monotonic()
            if self._pending and len(self._inflight) < self.max_inflight:
                job = self._pending.popleft()
                job.claimed_at = time.monotonic()
                self._inflight[job.id] = job
                self._counts["claimed"] += 1
                return self._job_payload(job)
            if wait_value <= 0:
                return None
            if sum(1 for item in self._waiters if not item.done()) >= self.max_waiters:
                self._counts["rejected"] += 1
                raise RelayBusy()
            waiter = asyncio.get_running_loop().create_future()
            self._waiters.append(waiter)
        job: _Job | None = None
        try:
            job = await asyncio.wait_for(waiter, timeout=wait_value)
        except asyncio.TimeoutError:
            return None
        except asyncio.CancelledError:
            if waiter.done() and not waiter.cancelled() and waiter.exception() is None:
                await self._abort(waiter.result().id)
            raise
        finally:
            async with self._lock:
                try:
                    self._waiters.remove(waiter)
                except ValueError:
                    pass
        if job is None:
            return None
        return self._job_payload(job)

    async def reply(self, job_id: str, payload: dict[str, Any]) -> None:
        async with self._lock:
            self._cleanup_locked()
            job = self._inflight.pop(job_id, None)
            if job is None or job.future.done():
                self._counts["rejected"] += 1
                raise RelayReplyRejected()
            if payload.get("ok") is True:
                self._counts["completed"] += 1
            else:
                self._counts["failed"] += 1
            job.future.set_result(payload)
            self._dispatch_locked()

    async def status(self) -> dict[str, Any]:
        async with self._lock:
            self._cleanup_locked()
            return {
                "online": self._online_locked(),
                "pending": len(self._pending),
                "inflight": len(self._inflight),
                "waiters": sum(1 for waiter in self._waiters if not waiter.done()),
                "limits": {
                    "pending": self.max_pending,
                    "inflight": self.max_inflight,
                },
                "counts": dict(self._counts),
            }
