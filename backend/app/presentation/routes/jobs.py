"""Queue, job lifecycle, logs, output listing and artifact download endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request, Response, status
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from ...application.dto import LogChunk, OutputListing
from ..deps import container_of
from ..schemas import JobListOut, JobOut, QueueStartOut, RetryOut

router = APIRouter(prefix="/api", tags=["jobs"])


@router.get("/jobs", response_model=JobListOut)
async def list_jobs(request: Request) -> JobListOut:
    jobs = await container_of(request).queue.list_jobs()
    return JobListOut.from_jobs(jobs)


@router.post(
    "/queue/start",
    response_model=QueueStartOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_next_job(request: Request) -> QueueStartOut:
    job = await container_of(request).queue.start_next()
    return QueueStartOut(job=JobOut.from_job(job))


@router.get("/jobs/{job_id}", response_model=JobOut)
async def get_job(job_id: str, request: Request) -> JobOut:
    return JobOut.from_job(await container_of(request).queue.get_job(job_id))


@router.post("/jobs/{job_id}/cancel", response_model=JobOut)
async def cancel_job(job_id: str, request: Request) -> JobOut:
    return JobOut.from_job(await container_of(request).queue.cancel_job(job_id))


@router.post(
    "/jobs/{job_id}/retry",
    response_model=RetryOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def retry_job(job_id: str, request: Request) -> RetryOut:
    job = await container_of(request).training.retry_job(job_id)
    return RetryOut(job=JobOut.from_job(job))


@router.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_job(job_id: str, request: Request) -> Response:
    await container_of(request).queue.delete_job(job_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/jobs/{job_id}/logs", response_model=LogChunk)
async def read_job_logs(
    job_id: str,
    request: Request,
    offset: int = Query(default=0),
    limit: int = Query(default=262_144, ge=1, le=262_144),
) -> LogChunk:
    return await container_of(request).queue.read_log(job_id, offset, limit)


@router.get("/jobs/{job_id}/outputs", response_model=OutputListing)
async def list_job_outputs(job_id: str, request: Request) -> OutputListing:
    return await container_of(request).queue.list_outputs(job_id)


@router.get("/jobs/{job_id}/files")
async def download_job_file(
    job_id: str,
    request: Request,
    path: str = Query(min_length=1),
) -> FileResponse:
    file_path = await container_of(request).queue.resolve_output_file(job_id, path)
    return FileResponse(path=file_path, filename=file_path.name)


@router.get("/jobs/{job_id}/download")
async def download_job_archive(
    job_id: str,
    request: Request,
) -> FileResponse:
    container = container_of(request)
    archive = await container.queue.create_archive(job_id)
    job = await container.queue.get_job(job_id)
    safe_name = (
        "".join(
            character if character.isalnum() or character in "._- " else "-"
            for character in job.name
        ).strip()
        or "training-run"
    )
    return FileResponse(
        path=archive,
        filename=f"{safe_name[:80]}-outputs.zip",
        media_type="application/zip",
        background=BackgroundTask(archive.unlink, missing_ok=True),
    )
