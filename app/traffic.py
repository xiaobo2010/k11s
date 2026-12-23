from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from app.auth import resolve_api_key
from app.db import Database, parse_iso

logger = logging.getLogger("gpu_gateway")

_EXEMPT_PATHS = {"/v1/me"}


class TrafficQuotaMiddleware:
    def __init__(
        self,
        app: Any,
        *,
        db: Database,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.app = app
        self.db = db
        self.now_fn = now_fn or (lambda: datetime.now(timezone.utc))

    async def _send_quota_error(
        self,
        send: Callable[[dict[str, Any]], Awaitable[None]],
        *,
        now: datetime,
        message: str = "流量配额已耗尽",
    ) -> None:
        next_reset = parse_iso(self.db.get_next_traffic_reset_at(now))
        retry_after = 1
        if next_reset is not None:
            retry_after = max(1, int((next_reset - now).total_seconds()))
        payload = json.dumps(
            {"error": {"code": "traffic_quota_exceeded", "message": message}},
            ensure_ascii=False,
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 429,
                "headers": [
                    (b"content-type", b"application/json; charset=utf-8"),
                    (b"content-length", str(len(payload)).encode("ascii")),
                    (b"retry-after", str(retry_after).encode("ascii")),
                    (b"x-content-type-options", b"nosniff"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        now = self.now_fn()
        try:
            self.db.ensure_traffic_period(now)
        except Exception:
            logger.exception("检查流量配额月度重置失败")

        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", [])
        }
        key = None
        try:
            key = resolve_api_key(self.db, headers.get("authorization"))
        except Exception:
            logger.exception("流量配额解析 API Key 失败")
        if key is not None:
            scope.setdefault("state", {})["api_key_record"] = key

        if key is None or key.is_revoked or not key.enabled:
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        remaining = key.remaining_traffic_bytes()
        if remaining is not None and path not in _EXEMPT_PATHS:
            if remaining <= 0:
                await self._send_quota_error(send, now=now)
                return
            content_length = headers.get("content-length")
            if content_length:
                try:
                    if int(content_length) > remaining:
                        await self._send_quota_error(
                            send,
                            now=now,
                            message="剩余流量配额不足",
                        )
                        return
                except ValueError:
                    pass

        ingress_bytes = 0
        egress_bytes = 0

        async def wrapped_receive() -> dict[str, Any]:
            nonlocal ingress_bytes
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body") or b""
                ingress_bytes += len(body)
            return message

        async def wrapped_send(message: dict[str, Any]) -> None:
            nonlocal egress_bytes
            if message.get("type") == "http.response.body":
                body = message.get("body") or b""
                egress_bytes += len(body)
            await send(message)

        try:
            await self.app(scope, wrapped_receive, wrapped_send)
        finally:
            try:
                self.db.add_key_traffic_usage(
                    key.id,
                    ingress_bytes,
                    egress_bytes,
                    now=self.now_fn(),
                )
            except Exception:
                logger.exception("记录流量配额用量失败")
