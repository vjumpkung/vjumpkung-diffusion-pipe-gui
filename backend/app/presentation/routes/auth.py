"""Login, logout and auth status endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request, status
from starlette.responses import Response

from ..deps import container_of
from ..schemas import AuthStatusOut, LoginIn
from ..security import (
    COOKIE_NAME,
    clear_session_cookie,
    request_is_authenticated,
    set_session_cookie,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.get("/status", response_model=AuthStatusOut)
async def auth_status(request: Request) -> AuthStatusOut:
    container = container_of(request)
    return AuthStatusOut(
        required=container.auth.required,
        authenticated=request_is_authenticated(request, container.auth),
    )


@router.post("/login", status_code=status.HTTP_204_NO_CONTENT)
async def login(payload: LoginIn, request: Request) -> Response:
    container = container_of(request)
    grant = container.auth.login(payload.password)
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    set_session_cookie(response, container.settings, grant.token, container.auth.cookie_max_age)
    return response


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(request: Request) -> Response:
    container = container_of(request)
    container.auth.logout(request.cookies.get(COOKIE_NAME))
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    clear_session_cookie(response, container.settings)
    return response
