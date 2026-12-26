"""Model preset catalogue endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from ...domain.presets import list_presets
from ..deps import container_of
from ..schemas import PresetListOut

router = APIRouter(prefix="/api", tags=["presets"])


@router.get("/presets", response_model=PresetListOut)
async def presets(request: Request) -> PresetListOut:
    container = container_of(request)
    return PresetListOut(
        presets=[
            preset.to_public().model_copy(
                update={"download_paths": container.downloads.preset_paths(preset)}
            )
            for preset in list_presets()
        ]
    )
