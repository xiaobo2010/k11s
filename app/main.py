from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Awaitable

import httpx
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.backends.blender import BlenderBackend
from app.backends.comfyui import ComfyUIBackend
from app.backends.llama_assoc import LlamaAssocBackend
from app.backends.ollama import OllamaBackend
from app.backends.systemd import SystemdController
from app.backends.training import TrainingBackend
from app.backends.video import VideoBackend
from app.config import Settings, get_settings
from app.containers import ContainerManager, ContainerRuntime
from app.db import Database
from app.errors import register_exception_handlers
from app.gpu import GpuArbiter
from app.jobs import JobManager
from app.memory_relay import MemoryRelay
from app.routers import (
    admin, agy_workspaces, blender, comfyui, containers, external_mcp, jobs,
    llama_assoc, ollama, public, sso, training, video,
)
from app.traffic import TrafficQuotaMiddleware
from app.transfer import TransferService


class BodySizeLimitMiddleware:
    """Limit JSON/proxy request bodies while leaving multipart uploads and Ollama to their own handlers."""

    _SKIP_EXACT = {"/v1/blender/jobs", "/v1/comfyui/jobs", "/v1/video/jobs", "/v1/training/scripts"}
    _SKIP_PREFIXES = ("/v1/ollama", "/v1/llama-assoc")

    def __init__(
        self,
        app: Any,
        *,
        default_limit_bytes: int = 4 * 1024 * 1024,
        proxy_limit_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self.app = app
        self.default_limit_bytes = default_limit_bytes
        self.proxy_limit_bytes = proxy_limit_bytes

    async def _send_413(self, send: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        payload = json.dumps(
            {"error": {"code": "payload_too_large", "message": "请求体超出大小限制"}},
            ensure_ascii=False,
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json; charset=utf-8"),
                    (b"content-length", str(len(payload)).encode("ascii")),
                    (b"x-content-type-options", b"nosniff"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", ""))
        if (
            method not in ("POST", "PUT", "PATCH")
            or path in self._SKIP_EXACT
            or any(path.startswith(prefix) for prefix in self._SKIP_PREFIXES)
        ):
            await self.app(scope, receive, send)
            return

        limit = self.proxy_limit_bytes if "/proxy/" in path else self.default_limit_bytes
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        content_length = headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > limit:
                    await self._send_413(send)
                    return
            except ValueError:
                pass

        chunks: list[bytes] = []
        total = 0
        more_body = True
        while more_body:
            message = await receive()
            if message.get("type") == "http.disconnect":
                return
            if message.get("type") != "http.request":
                continue
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > limit:
                await self._send_413(send)
                return
            if chunk:
                chunks.append(chunk)
            more_body = bool(message.get("more_body", False))

        body = b"".join(chunks)
        body_sent = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


def create_app(
    settings: Settings | None = None,
    *,
    comfyui_transport: httpx.AsyncBaseTransport | None = None,
    ollama_transport: httpx.AsyncBaseTransport | None = None,
    container_runtime: ContainerRuntime | None = None,
    container_proxy_transport: httpx.AsyncBaseTransport | None = None,
    host_capacity_provider: Callable[[], dict[str, Any] | None] | None = None,
    now_fn: Callable[[], datetime] | None = None,
    training_runner: Any | None = None,
    mcp_proxy_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    resolved_now_fn = now_fn or (lambda: datetime.now(timezone.utc))
    db = Database(cfg.db_path)
    arbiter = GpuArbiter(db)
    systemd = SystemdController(cfg)
    blender_backend = BlenderBackend(cfg)
    comfyui_backend = ComfyUIBackend(cfg, systemd, transport=comfyui_transport)
    video_backend = VideoBackend(cfg)
    ollama_backend = OllamaBackend(cfg, db, arbiter, systemd, transport=ollama_transport)
    llama_assoc_backend = LlamaAssocBackend(cfg, db, arbiter)
    training_backend = TrainingBackend(cfg, db, runner=training_runner)
    job_manager = JobManager(
        settings=cfg,
        db=db,
        arbiter=arbiter,
        blender_backend=blender_backend,
        comfyui_backend=comfyui_backend,
        video_backend=video_backend,
        training_backend=training_backend,
        now_fn=resolved_now_fn,
    )
    container_manager = (
        ContainerManager(
            settings=cfg,
            db=db,
            arbiter=arbiter,
            runtime=container_runtime,
            host_capacity_provider=host_capacity_provider,
            now_fn=resolved_now_fn,
        )
        if cfg.container_enabled
        else None
    )
    transfer_service = TransferService(cfg)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        app_instance.state.transfer_service.cleanup_stale_temp()
        if app_instance.state.settings.training_enabled:
            await app_instance.state.training_backend.cleanup_orphans()
        app_instance.state.job_manager.start()
        if app_instance.state.container_manager is not None:
            await app_instance.state.container_manager.start()
        try:
            yield
        finally:
            if app_instance.state.container_manager is not None:
                await app_instance.state.container_manager.stop()
            await app_instance.state.llama_assoc_backend.close()
            await app_instance.state.job_manager.stop()
            app_instance.state.db.close()

    application = FastAPI(
        title="GPU Gateway",
        version=__version__,
        lifespan=lifespan,
    )

    application.state.settings = cfg
    application.state.db = db
    application.state.arbiter = arbiter
    application.state.systemd = systemd
    application.state.blender_backend = blender_backend
    application.state.comfyui_backend = comfyui_backend
    application.state.video_backend = video_backend
    application.state.ollama_backend = ollama_backend
    application.state.llama_assoc_backend = llama_assoc_backend
    application.state.training_backend = training_backend
    application.state.job_manager = job_manager
    application.state.container_manager = container_manager
    application.state.transfer_service = transfer_service
    application.state.container_proxy_transport = container_proxy_transport
    application.state.mcp_proxy_transport = mcp_proxy_transport
    application.state.memory_relay = MemoryRelay(cfg.memory_relay_tag)
    application.state.now_fn = resolved_now_fn

    @application.middleware("http")
    async def security_headers_middleware(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if cfg.public_base_url.startswith("https://"):
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
        path = request.url.path
        if path not in ("/docs", "/redoc"):
            response.headers.setdefault(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
                "base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
            )
        return response

    register_exception_handlers(application)
    application.add_middleware(BodySizeLimitMiddleware)
    application.add_middleware(
        TrafficQuotaMiddleware,
        db=db,
        now_fn=resolved_now_fn,
    )

    application.mount(
        "/static",
        StaticFiles(directory=str(Path(__file__).resolve().parent / "static")),
        name="static",
    )

    application.include_router(public.router)
    application.include_router(sso.router)
    application.include_router(admin.router)
    application.include_router(jobs.router)
    application.include_router(containers.router)
    application.include_router(blender.router)
    application.include_router(comfyui.router)
    application.include_router(video.router)
    application.include_router(ollama.router)
    application.include_router(llama_assoc.router)
    application.include_router(training.router)
    application.include_router(training.admin_router)
    application.include_router(external_mcp.router)
    application.include_router(agy_workspaces.router)

    return application


app = create_app()
