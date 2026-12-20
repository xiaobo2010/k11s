from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response

from app.auth import require_scope
from app.backends.llama_assoc import LlamaAssocBackend
from app.db import ApiKeyRecord

router = APIRouter(tags=["llama-assoc"])


@router.post("/v1/llama-assoc/infer")
async def llama_assoc_infer(
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("ollama")),
) -> Response:
    backend: LlamaAssocBackend = request.app.state.llama_assoc_backend
    return await backend.infer(request, key)


@router.get("/v1/llama-assoc/models")
async def llama_assoc_models(
    request: Request,
    _key: ApiKeyRecord = Depends(require_scope("ollama")),
):
    backend: LlamaAssocBackend = request.app.state.llama_assoc_backend
    return {"models": backend.list_models()}


@router.post("/v1/llama-assoc/chat")
async def llama_assoc_chat(
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("ollama")),
) -> Response:
    backend: LlamaAssocBackend = request.app.state.llama_assoc_backend
    return await backend.chat(request, key)
