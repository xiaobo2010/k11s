from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response

from app.auth import require_scope
from app.backends.ollama import INFERENCE_POST_PATHS, OllamaBackend
from app.db import ApiKeyRecord
from app.errors import GatewayError

router = APIRouter(tags=["ollama"])

_PROXY_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD")


async def ollama_proxy(
    subpath: str,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("ollama")),
) -> Response:
    upstream_path = f"/{subpath.lstrip('/')}"
    ollama_backend: OllamaBackend = request.app.state.ollama_backend
    method = request.method.upper()

    if method == "GET" and ollama_backend.is_readonly_path(upstream_path):
        return await ollama_backend.proxy_readonly(upstream_path, request.url.query.encode("latin-1"))

    if method == "POST" and upstream_path in INFERENCE_POST_PATHS:
        return await ollama_backend.proxy_inference(request, key, upstream_path)

    raise GatewayError(403, "forbidden", f"Ollama 接口不在白名单内: {method} {upstream_path}")


def _register_proxy_routes() -> None:
    for method in _PROXY_METHODS:
        router.add_api_route("/v1/ollama/{subpath:path}", ollama_proxy, methods=[method])


_register_proxy_routes()
