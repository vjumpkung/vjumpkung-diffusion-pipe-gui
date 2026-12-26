"""Model asset download status and background start endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request, status

from ...application.dto import DownloadsOverview
from ..deps import container_of
from ..schemas import DownloadStartIn, DownloadStartOut

router = APIRouter(prefix="/api/downloads", tags=["downloads"])


@router.get("", response_model=DownloadsOverview)
async def downloads_overview(request: Request) -> DownloadsOverview:
    return container_of(request).downloads.overview()


@router.post("", response_model=DownloadStartOut, status_code=status.HTTP_202_ACCEPTED)
async def start_download(payload: DownloadStartIn, request: Request) -> DownloadStartOut:
    task = await container_of(request).downloads.start_preset_download(payload.preset_id)
    return DownloadStartOut(task=task)
