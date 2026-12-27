"""Domain-level errors. The presentation layer translates them into HTTP responses."""

from __future__ import annotations


class DomainError(Exception):
    """Base class for expected, user-facing failures."""


class NotFoundError(DomainError):
    pass


class ConflictError(DomainError):
    pass


class InvalidStateError(ConflictError):
    pass


class ValidationError(DomainError):
    def __init__(self, message: str, field: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.field = field


class PathEscapeError(ValidationError):
    pass


class UploadTooLargeError(DomainError):
    def __init__(self, filename: str, limit: int) -> None:
        super().__init__(
            f"{filename} exceeds the {_format_byte_limit(limit)} upload limit per file"
        )
        self.filename = filename
        self.limit = limit


def _format_byte_limit(limit: int) -> str:
    if limit >= 1024 * 1024:
        return f"{limit / (1024 * 1024):g} MB"
    if limit >= 1024:
        return f"{limit / 1024:g} KB"
    return f"{limit} bytes"


class UnsupportedUploadError(ValidationError):
    pass


class RuntimeUnavailableError(ConflictError):
    pass


class TrainingValidationError(ValidationError):
    """A training request failed validation; ``issues`` carries field-level detail."""

    def __init__(self, issues: list[object]) -> None:
        super().__init__("The training configuration is not valid")
        self.issues = issues


class AuthThrottledError(DomainError):
    def __init__(self, retry_after: int) -> None:
        super().__init__("Too many failed login attempts")
        self.retry_after = retry_after


class InvalidCredentialsError(DomainError):
    def __init__(self) -> None:
        super().__init__("Incorrect password")
