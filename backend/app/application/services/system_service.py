"""System status and resource monitoring use cases."""

from __future__ import annotations

import asyncio

from ...config import UPSTREAM_URL, Settings
from ...domain.base import FrozenStrictModel
from ...domain.entities import RuntimeInfo, SystemSnapshot
from ...domain.ports import RuntimeInspector, SystemMonitor
from ..dto import (
    SystemLimits,
    SystemPaths,
    SystemStatus,
    UpstreamInfo,
)
from .hf_token_service import HFTokenService


class RuntimeView(FrozenStrictModel):
    runtime: RuntimeInfo


class ResourceView(FrozenStrictModel):
    resources: SystemSnapshot


class SystemService:
    def __init__(
        self,
        settings: Settings,
        runtime_inspector: RuntimeInspector,
        monitor: SystemMonitor,
        token_service: HFTokenService,
    ) -> None:
        self._settings: Settings = settings
        self._runtime_inspector: RuntimeInspector = runtime_inspector
        self._monitor: SystemMonitor = monitor
        self._tokens: HFTokenService = token_service
        self._desktop: bool = False

    @property
    def auth_required(self) -> bool:
        return bool(self._settings.password)

    def runtime_info(self) -> RuntimeInfo:
        return self._runtime_inspector.inspect()

    def status(self, *, authenticated: bool) -> SystemStatus:
        runtime = self._runtime_inspector.inspect()
        paths = SystemPaths(
            workspace=str(self._settings.workspace_root),
            data=str(self._settings.data_root),
            jobs=str(self._settings.data_root / "jobs"),
            datasets=str(self._settings.workspace_root / "datasets"),
            training_runs=str(self._settings.workspace_root / "training_runs"),
        )
        token = self._tokens.status()
        return SystemStatus(
            version=self._settings.version,
            runtime=runtime,
            paths=paths,
            limits=SystemLimits(max_upload_bytes=self._settings.max_upload_bytes),
            upstream=UpstreamInfo(
                repo_url=UPSTREAM_URL,
                reference_commit=self._settings.upstream_reference,
                installed_commit=runtime.upstream_commit,
            ),
            auth_required=self.auth_required,
            authenticated=authenticated,
            hf_token_configured=token.configured,
            hf_token_source=token.source,
        )

    async def resources(self) -> ResourceView:
        snapshot = await asyncio.to_thread(self._monitor.snapshot)
        return ResourceView(resources=snapshot)
