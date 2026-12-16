import logging
from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.core.schemas import ErrorDetail, ErrorResponse

logger = logging.getLogger(__name__)


class AppError(Exception):
    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    code: str = "INTERNAL_SERVER_ERROR"

    def __init__(self, message: str = ""):
        super().__init__(message)


class ConflictError(AppError):
    status_code = status.HTTP_409_CONFLICT
    code = "CONFLICT"


class NotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    code = "NOT_FOUND"


class InvalidSortingExpressionError(AppError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "INVALID_SORTING_EXPRESSION"

    def __init__(self, expression: str = ""):
        super().__init__(f"Invalid sorting expression: {expression}")


class InvalidSortingColumnError(AppError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "INVALID_SORTING_COLUMN"

    def __init__(self, column: str = ""):
        super().__init__(f"Invalid sorting column: {column}")


def _error_response(
    status_code: int,
    code: str,
    message: str,
    fields: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(error=ErrorDetail(code=code, message=message, fields=fields))
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(exclude_none=True),
    )


class UnhandledExceptionMiddleware:
    """Catch unhandled exceptions inside CORSMiddleware so 500 responses include CORS headers."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        response_started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            if response_started:
                raise
            logger.exception(
                "Unhandled exception on %s %s",
                scope["method"],
                scope["path"],
            )
            response = _error_response(
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                "INTERNAL_SERVER_ERROR",
                "Internal server error",
            )
            await response(scope, receive, send)


_VALIDATION_MESSAGES: dict[str, str] = {
    "missing": "This field is required",
    "string_too_long": "Value is too long",
    "enum": "Invalid option selected",
    "uuid_parsing": "Invalid ID format",
    "uuid_version": "Invalid ID format",
    "int_parsing": "Must be a valid number",
    "greater_than_equal": "Value is too small",
    "less_than_equal": "Value is too large",
    "json_invalid": "Invalid request payload",
}


def _format_field_path(loc: tuple[str | int, ...]) -> str:
    parts = loc[1:] if loc[:1] == ("body",) else loc
    return ".".join(str(part) for part in parts)


def _format_validation_message(err: Mapping[str, Any]) -> str:
    err_type = err["type"]
    ctx = err.get("ctx") or {}

    if err_type == "string_too_short":
        min_length = ctx.get("min_length")
        if min_length is None or min_length == 1:
            return "This field is required"
        return f"Must be at least {min_length} characters"

    if err_type == "value_error":
        raw_error = ctx.get("error")
        if raw_error is not None and str(raw_error):
            return str(raw_error)
        msg = err.get("msg")
        if isinstance(msg, str) and msg:
            return msg.removeprefix("Value error, ")
        return "Invalid value"

    return _VALIDATION_MESSAGES.get(err_type, "Invalid value")


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError):
        return _error_response(exc.status_code, exc.code, str(exc))

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        fields: dict[str, str] = {}
        for err in exc.errors():
            field = _format_field_path(err["loc"])
            if field and field not in fields:
                fields[field] = _format_validation_message(err)
        return _error_response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "VALIDATION_ERROR",
            "Invalid request",
            fields=fields or None,
        )

    @app.exception_handler(Exception)
    async def exception_handler(request: Request, exc: Exception):
        logger.exception(
            "Unhandled exception on %s %s", request.method, request.url.path
        )
        return _error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "INTERNAL_SERVER_ERROR",
            "Internal server error",
        )
