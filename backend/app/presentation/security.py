"""HTTP session-cookie and fetch-metadata helpers."""

from __future__ import annotations

from typing import cast

from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from ..application.services.auth_service import AuthService
from ..config import Settings

COOKIE_NAME = "dpg_session"
PUBLIC_API_PATHS: frozenset[str] = frozenset(
    {"/api/health", "/api/auth/status", "/api/auth/login", "/api/auth/logout"}
)


def extract_token(request: Request) -> str | None:
    cookie = request.cookies.get(COOKIE_NAME)
    if cookie:
        return cookie
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip() or None
    return None


def request_is_authenticated(request: Request, auth: AuthService) -> bool:
    if not auth.required:
        return True
    cookie = request.cookies.get(COOKIE_NAME)
    if cookie and auth.authenticate(cookie):
        return True
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        return auth.matches_password(authorization[7:].strip())
    return False


def set_session_cookie(response: Response, settings: Settings, token: str, max_age: int) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=max_age,
        path="/",
        httponly=True,
        samesite="strict",
        secure=settings.cookie_secure,
    )


def clear_session_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        key=COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="strict",
        secure=settings.cookie_secure,
    )


class AuthMiddleware:
    """Protects every ``/api`` path except health and the three auth endpoints."""

    def __init__(self, app: ASGIApp, auth: AuthService) -> None:
        self._app: ASGIApp = app
        self._auth: AuthService = auth

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        path = cast(str, scope.get("path", ""))
        if not self._auth.required or not path.startswith("/api") or path in PUBLIC_API_PATHS:
            await self._app(scope, receive, send)
            return
        request = Request(scope)
        if request_is_authenticated(request, self._auth):
            await self._app(scope, receive, send)
            return
        response = JSONResponse(status_code=401, content={"detail": "Authentication required."})
        await response(scope, receive, send)


class FetchMetadataMiddleware:
    """Blocks cross-site browser requests to the API. CORS is intentionally off."""

    def __init__(self, app: ASGIApp) -> None:
        self._app: ASGIApp = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        path = cast(str, scope.get("path", ""))
        if not path.startswith("/api"):
            await self._app(scope, receive, send)
            return
        headers_raw = cast(list[tuple[bytes, bytes]], scope.get("headers", []))
        headers: dict[str, str] = {
            key.decode("latin-1").lower(): value.decode("latin-1") for key, value in headers_raw
        }
        if headers.get("sec-fetch-site", "").lower() == "cross-site":
            response = JSONResponse(
                status_code=403, content={"detail": "Cross-site API requests are not allowed."}
            )
            await response(scope, receive, send)
            return
        await self._app(scope, receive, send)
