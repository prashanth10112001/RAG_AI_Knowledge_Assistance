import pytest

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


@pytest.mark.parametrize(
    "error_class, expected_code, expected_message",
    [
        (BadRequestError, "BAD_REQUEST", "Invalid request"),
        (UnauthorizedError, "UNAUTHORIZED", "Authentication required"),
        (ForbiddenError, "FORBIDDEN", "Access denied"),
        (NotFoundError, "NOT_FOUND", "Resource not found"),
        (ConflictError, "CONFLICT", "Resource conflict"),
        (RateLimitError, "RATE_LIMIT_EXCEEDED", "Too many requests"),
        (
            ServiceUnavailableError,
            "SERVICE_UNAVAILABLE",
            "Service temporarily unavailable",
        ),
    ],
)
def test_application_exception(error_class, expected_code, expected_message):

    error = error_class()

    assert isinstance(error, AppError)

    assert isinstance(error, Exception)

    assert error.code == expected_code

    assert error.message == expected_message

    assert str(error) == expected_message


def test_custom_exception_message():

    error = NotFoundError("Document not found")

    assert error.message == "Document not found"

    assert error.code == "NOT_FOUND"

    assert str(error) == "Document not found"


def test_base_exception_handling():

    with pytest.raises(AppError) as captured:
        raise ConflictError("Document already exists")

    assert captured.value.code == "CONFLICT"

    assert captured.value.message == ("Document already exists")
