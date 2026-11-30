import pytest

from fastapi.testclient import TestClient

from app.main import create_app
from app.core.config import settings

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
    "error_class, expected_status, expected_code",
    [
        (BadRequestError, 400, "BAD_REQUEST"),
        (UnauthorizedError, 401, "UNAUTHORIZED"),
        (ForbiddenError, 403, "FORBIDDEN"),
        (NotFoundError, 404, "NOT_FOUND"),
        (ConflictError, 409, "CONFLICT"),
        (RateLimitError, 429, "RATE_LIMIT_EXCEEDED"),
        (ServiceUnavailableError, 503, "SERVICE_UNAVAILABLE"),
    ],
)
def test_application_exception_response(error_class, expected_status, expected_code):

    application = create_app()

    @application.get("/test-error")
    def trigger_error():

        raise error_class("Test error message")

    with TestClient(application) as client:
        response = client.get("/test-error")

    assert response.status_code == expected_status

    assert response.json() == {
        "error": {"code": expected_code, "message": "Test error message"}
    }

    if expected_status == 401:
        assert response.headers["WWW-Authenticate"] == "Bearer"


def test_inherited_exception_mapping():

    class DocumentNotFoundError(NotFoundError):
        pass

    application = create_app()

    @application.get("/test-error")
    def trigger_error():

        raise DocumentNotFoundError("Document not found")

    with TestClient(application) as client:
        response = client.get("/test-error")

    assert response.status_code == 404

    assert response.json() == {
        "error": {"code": "NOT_FOUND", "message": "Document not found"}
    }


def test_unmapped_application_exception():

    application = create_app()

    @application.get("/test-error")
    def trigger_error():

        raise AppError("Sensitive internal information")

    with TestClient(application) as client:
        response = client.get("/test-error")

    assert response.status_code == 500

    assert response.json() == {
        "error": {
            "code": "INTERNAL_SERVER_ERROR",
            "message": "An unexpected error occurred",
        }
    }


def test_unexpected_exception_response():

    config = settings.model_copy(update={"debug": False})

    application = create_app(config)

    @application.get("/test-error")
    def trigger_error():

        raise RuntimeError("Sensitive internal information")

    with TestClient(application, raise_server_exceptions=False) as client:
        response = client.get("/test-error")

    assert response.status_code == 500

    assert response.json() == {
        "error": {
            "code": "INTERNAL_SERVER_ERROR",
            "message": "An unexpected error occurred",
        }
    }

    assert "Sensitive internal information" not in response.text


def test_unexpected_exception_logging(caplog):

    config = settings.model_copy(update={"debug": False})

    application = create_app(config)

    @application.get("/test-logging")
    def trigger_error():

        raise RuntimeError("Simulated internal failure")

    with caplog.at_level("ERROR", logger="app.api.exception_handlers"):
        with TestClient(application, raise_server_exceptions=False) as client:
            response = client.get("/test-logging")

    assert response.status_code == 500

    assert "Simulated internal failure" not in response.text

    records = [
        record
        for record in caplog.records
        if record.name == "app.api.exception_handlers"
    ]

    assert any(record.exc_info is not None for record in records)

    assert "RuntimeError" in caplog.text

    assert "Simulated internal failure" in caplog.text

    assert "/test-logging" in caplog.text
