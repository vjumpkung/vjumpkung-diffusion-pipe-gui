"""Health, runtime status and resource endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..deps import container_of
from ..schemas import (
    HealthOut,
    ResourcesOut,
    RuntimeOut,
    SystemStatus,
)
from ..security import request_is_authenticated

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health", response_model=HealthOut)
async def health() -> HealthOut:
    return HealthOut()


@router.get("/system/status", response_model=SystemStatus)
async def system_status(request: Request) -> SystemStatus:
    container = container_of(request)
    return container.system.status(authenticated=request_is_authenticated(request, container.auth))


@router.get("/system/runtime", response_model=RuntimeOut)
async def system_runtime(request: Request) -> RuntimeOut:
    container = container_of(request)
    return RuntimeOut(runtime=container.system.runtime_info())


@router.get("/system/resources", response_model=ResourcesOut)
async def system_resources(request: Request) -> ResourcesOut:
    container = container_of(request)
    view = await container.system.resources()
    return ResourcesOut(resources=view.resources)
