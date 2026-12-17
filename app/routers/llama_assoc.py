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
