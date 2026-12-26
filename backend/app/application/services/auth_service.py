"""Password sessions and global login backoff, independent of the HTTP layer."""

from __future__ import annotations

import hmac
import math
import secrets
import time

from ...domain.base import StrictModel
from ...domain.errors import AuthThrottledError, InvalidCredentialsError


class SessionGrant(StrictModel):
    token: str
    expires_at: float


class AuthService:
    """Optional password protection. Sessions live in memory only."""

    SESSION_TTL_SECONDS: int = 12 * 60 * 60
    FAILURE_LIMIT: int = 5
    BACKOFF_SECONDS: float = 30.0

    def __init__(self, password: str | None) -> None:
        self._password: str | None = password or None
        self._sessions: dict[str, SessionGrant] = {}
        self._failed_attempts: int = 0
        self._blocked_until: float = 0.0

    @property
    def required(self) -> bool:
        return self._password is not None

    @property
    def cookie_max_age(self) -> int:
        return self.SESSION_TTL_SECONDS

    def login(self, password: str) -> SessionGrant:
        if self._password is None:
            return self._issue_session()
        now = time.monotonic()
        if now < self._blocked_until:
            retry_after = max(1, math.ceil(self._blocked_until - now))
            raise AuthThrottledError(retry_after)
        if not hmac.compare_digest(password, self._password):
            self._failed_attempts += 1
            if self._failed_attempts >= self.FAILURE_LIMIT:
                self._failed_attempts = 0
                self._blocked_until = now + self.BACKOFF_SECONDS
            raise InvalidCredentialsError()
        self._failed_attempts = 0
        self._blocked_until = 0.0
        return self._issue_session()

    def authenticate(self, token: str | None) -> bool:
        if not self.required:
            return True
        if not token:
            return False
        grant = self._sessions.get(token)
        if grant is None:
            return False
        if grant.expires_at <= time.time():
            self._sessions.pop(token, None)
            return False
        return True

    def matches_password(self, credential: str | None) -> bool:
        if self._password is None:
            return True
        if not credential:
            return False
        return hmac.compare_digest(credential, self._password)

    def logout(self, token: str | None) -> None:
        if token:
            self._sessions.pop(token, None)

    def _issue_session(self) -> SessionGrant:
        now = time.time()
        self._sessions = {
            key: value for key, value in self._sessions.items() if value.expires_at > now
        }
        grant = SessionGrant(
            token=secrets.token_urlsafe(32), expires_at=now + self.SESSION_TTL_SECONDS
        )
        self._sessions[grant.token] = grant
        return grant
