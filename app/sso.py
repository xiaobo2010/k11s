from __future__ import annotations

import hmac
import re
from datetime import datetime, timezone

from fastapi import Depends, Request

from app.auth import get_db
from app.config import Settings
from app.db import Database, SsoUserRecord
from app.errors import GatewayError

_GROUP_SPLIT_RE = re.compile(r"[|,]")


def parse_sso_groups(raw: str | None) -> list[str]:
    if not raw:
        return []
    groups: list[str] = []
    for part in _GROUP_SPLIT_RE.split(raw):
        cleaned = part.strip()
        if cleaned and cleaned not in groups:
            groups.append(cleaned)
    return groups


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


async def get_current_sso_user(
    request: Request,
    db: Database = Depends(get_db),
) -> SsoUserRecord:
    settings = _get_settings(request)
    if not settings.sso_enabled:
        raise GatewayError(403, "sso_disabled", "SSO 功能未启用")

    if settings.sso_proxy_secret:
        header_name = settings.sso_proxy_secret_header or "X-Gateway-SSO-Secret"
        provided = request.headers.get(header_name)
        if not provided or not hmac.compare_digest(
            provided.encode("utf-8"),
            settings.sso_proxy_secret.encode("utf-8"),
        ):
            raise GatewayError(403, "sso_secret_invalid", "SSO 代理密钥无效或缺失")
    elif not settings.sso_allow_unverified_headers:
        raise GatewayError(
            503,
            "sso_misconfigured",
            "SSO_PROXY_SECRET 未配置，拒绝信任未校验的身份请求头",
        )

    uid = (request.headers.get("X-Authentik-Uid") or "").strip()
    if not uid:
        raise GatewayError(401, "unauthorized", "缺少 SSO 身份请求头")

    username = (request.headers.get("X-Authentik-Username") or "").strip()
    email = (request.headers.get("X-Authentik-Email") or "").strip()
    name = (request.headers.get("X-Authentik-Name") or "").strip()
    groups = parse_sso_groups(request.headers.get("X-Authentik-Groups"))

    admin_groups = set(settings.sso_admin_groups)
    is_admin = any(g in admin_groups for g in groups)

    now_fn = getattr(request.app.state, "now_fn", None)
    now = now_fn() if callable(now_fn) else datetime.now(timezone.utc)

    user = db.upsert_sso_user(
        user_id=uid,
        username=username,
        email=email,
        name=name,
        groups=groups,
        is_admin=is_admin,
        now=now,
    )
    request.state.sso_user_id = user.id
    return user


async def require_sso_admin(
    user: SsoUserRecord = Depends(get_current_sso_user),
) -> SsoUserRecord:
    if not user.is_admin:
        raise GatewayError(403, "forbidden", "需要管理员权限")
    return user
