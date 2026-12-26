"""Static SPA serving with immutable hashed assets and API-safe 404 behaviour."""

from __future__ import annotations

from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope


def _is_under(path: str, top: str) -> bool:
    return path == top or path.startswith(top + "/")


class SpaStaticFiles(StaticFiles):
    HASHED_CACHE_CONTROL: str = "public, max-age=31536000, immutable"
    REVALIDATE_CACHE_CONTROL: str = "no-cache"

    async def get_response(self, path: str, scope: Scope) -> Response:
        normalised = path.replace("\\", "/")
        if _is_under(normalised, "api") or _is_under(normalised, ".well-known"):
            raise StarletteHTTPException(status_code=404)
        hashed = _is_under(normalised, "assets")
        try:
            response = await super().get_response(path, scope)
        except StarletteHTTPException as error:
            if error.status_code != 404 or hashed:
                raise
            response = await super().get_response("index.html", scope)
        if hashed and response.status_code in {200, 304}:
            response.headers["Cache-Control"] = self.HASHED_CACHE_CONTROL
        else:
            response.headers["Cache-Control"] = self.REVALIDATE_CACHE_CONTROL
        return response
