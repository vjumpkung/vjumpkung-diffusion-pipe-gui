"""Model preset catalogue endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from ...domain.presets import list_presets
from ..schemas import PresetListOut

router = APIRouter(prefix="/api", tags=["presets"])


@router.get("/presets", response_model=PresetListOut)
async def presets() -> PresetListOut:
    return PresetListOut(presets=[preset.to_public() for preset in list_presets()])
