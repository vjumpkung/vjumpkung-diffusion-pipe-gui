"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.routing import Route

from .application.services.auth_service import AuthService
from .config import MCP_PATH, Settings
from .container import AppContainer
from .domain.errors import (
    AuthThrottledError,
    ConflictError,
    DomainError,
    InvalidCredentialsError,
    InvalidStateError,
    NotFoundError,
    RuntimeUnavailableError,
    TrainingValidationError,
    UploadTooLargeError,
    ValidationError,
)
from .presentation.routes import auth, datasets, downloads, jobs, presets, system, training
from .presentation.routes import settings as settings_routes
from .presentation.security import AuthMiddleware, FetchMetadataMiddleware
from .presentation.static import SpaStaticFiles


def _container_of(app: FastAPI) -> AppContainer:
    return cast(AppContainer, app.state.container)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    container = _container_of(app)
    await container.queue.recover_running_jobs()
    mcp_http: Any = getattr(app.state, "mcp_http", None)
    try:
        if mcp_http is None:
            yield
            return
        async with mcp_http.lifespan(mcp_http):
            yield
    finally:
        await container.queue.shutdown()
        await container.downloads.shutdown()


async def _domain_error_handler(request: Request, exc: Exception) -> Response:
    _ = request
    error = cast(DomainError, exc)
    if isinstance(error, TrainingValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "detail": str(error),
                "errors": jsonable_encoder(error.issues),
            },
        )
    if isinstance(error, AuthThrottledError):
        return JSONResponse(
            status_code=429,
            content={"detail": str(error)},
            headers={"Retry-After": str(error.retry_after)},
        )
    if isinstance(error, InvalidCredentialsError):
        return JSONResponse(status_code=401, content={"detail": str(error)})
    if isinstance(error, UploadTooLargeError):
        return JSONResponse(status_code=413, content={"detail": str(error)})
    if isinstance(error, (RuntimeUnavailableError, InvalidStateError, ConflictError)):
        return JSONResponse(status_code=409, content={"detail": str(error)})
    if isinstance(error, NotFoundError):
        return JSONResponse(status_code=404, content={"detail": str(error)})
    if isinstance(error, ValidationError):
        content: dict[str, object] = {"detail": error.message}
        if error.field:
            content["field"] = error.field
        return JSONResponse(status_code=422, content=content)
    return JSONResponse(status_code=400, content={"detail": str(error)})


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or Settings.from_env()
    container = AppContainer.build(resolved)
    app = FastAPI(
        title="Diffusion Pipe GUI API",
        version=resolved.version,
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
        swagger_ui_oauth2_redirect_url=None,
    )
    app.state.container = container
    app.add_exception_handler(DomainError, _domain_error_handler)
    app.add_middleware(AuthMiddleware, auth=container.auth)
    app.add_middleware(FetchMetadataMiddleware)
    app.include_router(system.router)
    app.include_router(auth.router)
    app.include_router(presets.router)
    app.include_router(settings_routes.router)
    app.include_router(downloads.router)
    app.include_router(datasets.router)
    app.include_router(training.router)
    app.include_router(jobs.router)

    if resolved.mcp_enabled:
        # Imported lazily: FastMCP is not needed when the MCP endpoint is disabled.
        from .mcp_server import build_mcp_http_app

        mcp_http = build_mcp_http_app(app, resolved)
        app.state.mcp_http = mcp_http
        app.router.routes.append(Route(MCP_PATH, endpoint=mcp_http, include_in_schema=False))

    if (resolved.web_dir / "index.html").is_file():
        app.mount(
            "/",
            SpaStaticFiles(directory=str(resolved.web_dir), html=True),
            name="web",
        )
    else:

        @app.get("/", include_in_schema=False)
        async def frontend_not_built() -> JSONResponse:
            return JSONResponse(
                status_code=503,
                content={
                    "detail": (
                        "The frontend build was not found. Run 'pnpm build' in frontend/, "
                        "or use the Vite dev server at http://localhost:5173."
                    )
                },
            )

    return app


__all__ = ["AuthService", "StarletteHTTPException", "StaticFiles", "create_app"]
