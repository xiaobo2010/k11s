from __future__ import annotations

from typing import Callable

from fastapi import Depends, Header, Request

from app.db import ApiKeyRecord, Database
from app.errors import GatewayError
from app.security import parse_api_key_token, verify_api_key_hash


def get_db(request: Request) -> Database:
    return request.app.state.db


def resolve_api_key(db: Database, authorization: str | None) -> ApiKeyRecord | None:
    if not authorization:
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    parsed = parse_api_key_token(parts[1])
    if parsed is None:
        return None
    prefix, candidate_token = parsed
    for row in db.get_keys_by_prefix(prefix):
        if verify_api_key_hash(candidate_token, row.key_hash):
            return row
    return None


async def get_current_key(
    request: Request,
    authorization: str | None = Header(default=None),
    db: Database = Depends(get_db),
) -> ApiKeyRecord:
    if not authorization:
        raise GatewayError(401, "unauthorized", "缺少 Authorization 请求头")

    parts = authorization.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise GatewayError(401, "unauthorized", "Authorization 格式必须为 Bearer <token>")

    parsed = parse_api_key_token(parts[1])
    if parsed is None:
        raise GatewayError(401, "unauthorized", "无效的 API Key 格式")

    prefix, candidate_token = parsed
    matched: ApiKeyRecord | None = None
    cached = request.scope.get("state", {}).get("api_key_record")
    if isinstance(cached, ApiKeyRecord) and cached.key_prefix == prefix:
        matched = cached
    else:
        candidates = db.get_keys_by_prefix(prefix)
        for row in candidates:
            if verify_api_key_hash(candidate_token, row.key_hash):
                matched = row
                break

    if matched is None:
        raise GatewayError(401, "unauthorized", "无效的 API Key")
    if matched.is_revoked:
        raise GatewayError(401, "key_revoked", "API Key 已被吊销")
    if not matched.enabled:
        raise GatewayError(403, "key_disabled", "API Key 已被禁用")

    db.touch_key_last_used(matched.id)
    request.state.key_id = matched.id
    return matched


def require_scope(scope: str) -> Callable[..., ApiKeyRecord]:
    async def _dependency(key: ApiKeyRecord = Depends(get_current_key)) -> ApiKeyRecord:
        if not key.has_scope(scope):
            raise GatewayError(403, "insufficient_scope", f"当前 Key 缺少所需权限: {scope}")
        return key

    return _dependency


require_admin = require_scope("admin")
