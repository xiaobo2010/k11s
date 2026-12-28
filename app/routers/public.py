from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from app import __version__
from app.auth import get_current_key, get_db
from app.backends.ollama import INFERENCE_POST_PATHS, READONLY_GET_PATHS
from app.config import Settings
from app.db import ApiKeyRecord

router = APIRouter()

_SPA_HTML_PATH = Path(__file__).resolve().parent.parent / "static" / "index.html"


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


def _render_spa_html() -> HTMLResponse:
    content = _SPA_HTML_PATH.read_text(encoding="utf-8")
    return HTMLResponse(content=content, headers={"Vary": "Accept"})


@router.get("/")
async def service_info(request: Request) -> Response:
    accept = request.headers.get("accept", "").lower()
    if "text/html" in accept:
        return _render_spa_html()

    settings = _get_settings(request)
    return JSONResponse(
        content={
            "name": "gpu-gateway",
            "version": __version__,
            "public_base_url": settings.public_base_url,
            "docs_url": "/docs",
            "openapi_url": "/openapi.json",
            "admin_url": "/admin",
            "health_url": "/healthz",
            "endpoints": {
                "me": "/v1/me",
                "capabilities": "/v1/capabilities",
                "blender_jobs": "/v1/blender/jobs",
                "comfyui_jobs": "/v1/comfyui/jobs",
                "video_jobs": "/v1/video/jobs",
                "video_capabilities": "/v1/video/capabilities",
                "jobs": "/v1/jobs",
                "containers": "/v1/containers",
                "training_jobs": "/v1/training/jobs",
                "ollama_prefix": "/v1/ollama",
                "admin_prefix": "/v1/admin",
                "sso_prefix": "/v1/sso",
            },
        },
        headers={"Vary": "Accept"},
    )


@router.get("/admin", response_class=HTMLResponse, include_in_schema=False)
async def admin_panel() -> HTMLResponse:
    return _render_spa_html()


@router.get("/v1/me")
async def get_me(
    request: Request,
    key: ApiKeyRecord = Depends(get_current_key),
    db=Depends(get_db),
) -> dict[str, Any]:
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return key.to_me_response(
        next_quota_reset_at=next_reset,
        next_traffic_reset_at=next_traffic_reset,
    ).model_dump()


@router.get("/v1/capabilities")
async def get_capabilities(
    request: Request,
    _key: ApiKeyRecord = Depends(get_current_key),
) -> dict[str, Any]:
    ollama_backend = request.app.state.ollama_backend
    models = await ollama_backend.list_models_best_effort()
    return {
        "backends": {
            "blender": {
                "submit": "POST /v1/blender/jobs",
                "formats": ["PNG", "JPEG", "OPEN_EXR"],
                "encode_codecs": ["h264", "hevc", "av1"],
                "color_management": "AgX",
            },
            "comfyui": {
                "submit": "POST /v1/comfyui/jobs",
            },
            "video": {
                "submit": "POST /v1/video/jobs",
                "capabilities": "GET /v1/video/capabilities",
                "ops": ["transcode", "cut", "concat", "overlay"],
            },
            "ollama": {
                "readonly_get": sorted(f"/v1/ollama{p}" for p in READONLY_GET_PATHS),
                "inference_post": sorted(f"/v1/ollama{p}" for p in INFERENCE_POST_PATHS),
                "models": models,
            },
            "training": {
                "enabled": request.app.state.settings.training_enabled,
                "capabilities": "GET /v1/training/capabilities",
                "submit": "POST /v1/training/jobs",
            },
        }
    }
