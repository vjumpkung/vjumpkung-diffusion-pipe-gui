"""Training preview and queue submission endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request, status

from ...application.dto import TrainingPreview, TrainingRequest
from ..deps import container_of
from ..schemas import JobOut

router = APIRouter(prefix="/api/training", tags=["training"])


@router.post("/preview", response_model=TrainingPreview)
async def preview_training(payload: TrainingRequest, request: Request) -> TrainingPreview:
    return await container_of(request).training.preview(payload)


@router.post(
    "/jobs",
    response_model=JobOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def queue_training(payload: TrainingRequest, request: Request) -> JobOut:
    job = await container_of(request).training.enqueue(payload)
    return JobOut.from_job(job)
