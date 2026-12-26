"""Runtime-editable settings. Secret values are accepted but never returned."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response, status

from ...application.dto import HFTokenStatus
from ..deps import container_of
from ..schemas import HfTokenIn

router = APIRouter(prefix="/api/settings", tags=["settings"])


@router.put("/hf-token", response_model=HFTokenStatus)
async def set_hf_token(payload: HfTokenIn, request: Request) -> HFTokenStatus:
    return container_of(request).hf_token.set_token(payload.token)


@router.delete("/hf-token", status_code=status.HTTP_204_NO_CONTENT)
async def clear_hf_token(request: Request) -> Response:
    container_of(request).hf_token.clear()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
