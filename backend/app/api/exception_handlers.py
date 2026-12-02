import logging
from http import HTTPStatus

from fastapi.exceptions import RequestValidationError

from starlette.exceptions import HTTPException as StarletteHTTPException

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.exceptions import (
    AppError,
    BadRequestError,
    UnauthorizedError,
    ForbiddenError,
    NotFoundError,
    ConflictError,
    RateLimitError,
    ServiceUnavailableError,
)

from app.schemas.error import ErrorDetail, ErrorResponse, ValidationErrorDetail


logger = logging.getLogger(__name__)


ERROR_STATUS_MAP = {
    BadRequestError: 400,
    UnauthorizedError: 401,
    ForbiddenError: 403,
    NotFoundError: 404,
    ConflictError: 409,
    RateLimitError: 429,
    ServiceUnavailableError: 503,
}


def get_error_status(error: AppError) -> int:

    for error_class in type(error).__mro__:
        if error_class in ERROR_STATUS_MAP:
            return ERROR_STATUS_MAP[error_class]

    return 500


def build_error_response(
    status_code: int,
    code: str,
    message: str,
    headers: dict[str, str] | None = None,
    details: list[ValidationErrorDetail] | None = None,
) -> JSONResponse:

    response = ErrorResponse(
        error=ErrorDetail(code=code, message=message, details=details)
    )

    return JSONResponse(
        status_code=status_code,
        content=response.model_dump(mode="json", exclude_none=True),
        headers=headers,
    )


async def application_exception_handler(
    request: Request, error: AppError
) -> JSONResponse:

    status_code = get_error_status(error)

    if status_code == 500:
        logger.error(
            "Unmapped application exception | method=%s | path=%s | exception=%s",
            request.method,
            request.url.path,
            type(error).__name__,
            exc_info=error,
        )

        return build_error_response(
            status_code=500,
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected error occurred",
        )

    headers = None

    if status_code == 401:
        headers = {"WWW-Authenticate": "Bearer"}

    return build_error_response(
        status_code=status_code, code=error.code, message=error.message, headers=headers
    )


async def unexpected_exception_handler(
    request: Request, error: Exception
) -> JSONResponse:

    logger.error(
        "Unexpected application exception | method=%s | path=%s | exception=%s",
        request.method,
        request.url.path,
        type(error).__name__,
        exc_info=error,
    )

    return build_error_response(
        status_code=500,
        code="INTERNAL_SERVER_ERROR",
        message="An unexpected error occurred",
    )


HTTP_ERROR_CODE_MAP = {
    400: "BAD_REQUEST",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    409: "CONFLICT",
    413: "PAYLOAD_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
    422: "VALIDATION_ERROR",
    429: "RATE_LIMIT_EXCEEDED",
    500: "INTERNAL_SERVER_ERROR",
    503: "SERVICE_UNAVAILABLE",
}


async def http_exception_handler(
    request: Request, error: StarletteHTTPException
) -> JSONResponse:

    status_code = error.status_code

    code = HTTP_ERROR_CODE_MAP.get(status_code, f"HTTP_{status_code}")

    if status_code >= 500:
        message = "An unexpected error occurred"

        logger.error(
            "HTTP server error | method=%s | path=%s | status=%s",
            request.method,
            request.url.path,
            status_code,
            exc_info=error,
        )

    else:
        try:
            message = HTTPStatus(status_code).phrase

        except ValueError:
            message = "Request failed"

    return build_error_response(
        status_code=status_code, code=code, message=message, headers=error.headers
    )


VALIDATION_MESSAGES = {
    "missing": "Field required",
    "string_type": "Expected a string",
    "int_type": "Expected an integer",
    "int_parsing": "Expected a valid integer",
    "bool_parsing": "Expected a valid boolean",
    "string_too_short": ("Value does not meet validation requirements"),
    "string_too_long": ("Value exceeds the allowed length"),
    "json_invalid": "Invalid JSON",
    "extra_forbidden": "Unexpected field",
    "value_error": "Invalid value",
    "greater_than": "Value must exceed the minimum allowed",
    "literal_error": "Value is not an allowed option",
    "enum": "Value is not an allowed option",
    "uuid_parsing": "Invalid UUID",
    "uuid_type": "Expected a UUID",
}


def get_validation_message(item: dict) -> str:

    error_type = item["type"]

    context = item.get("ctx") or {}

    if error_type in ("too_short", "string_too_short"):
        min_length = context.get("min_length")

        if type(min_length) is int:
            return f"Value must contain at least {min_length} characters"

    if error_type in ("too_long", "string_too_long"):
        max_length = context.get("max_length")

        if type(max_length) is int:
            return f"Value must not exceed {max_length} characters"

    return VALIDATION_MESSAGES.get(error_type, "Invalid value")


async def validation_exception_handler(
    request: Request, error: RequestValidationError
) -> JSONResponse:

    details = []

    for item in error.errors():
        error_type = item["type"]

        details.append(
            ValidationErrorDetail(
                location=list(item["loc"]),
                message=get_validation_message(item),
                type=error_type,
            )
        )

    return build_error_response(
        status_code=422,
        code="VALIDATION_ERROR",
        message="Request validation failed",
        details=details,
    )


def register_exception_handlers(application: FastAPI) -> None:

    application.add_exception_handler(AppError, application_exception_handler)

    application.add_exception_handler(StarletteHTTPException, http_exception_handler)

    application.add_exception_handler(
        RequestValidationError, validation_exception_handler
    )

    application.add_exception_handler(Exception, unexpected_exception_handler)
