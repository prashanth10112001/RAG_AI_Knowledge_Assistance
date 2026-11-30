from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import create_app


def test_root(client):

    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "message": f"{settings.app_name} API",
        "status": "running",
    }


def test_api_info(client):

    response = client.get("/api/v1/info")

    assert response.status_code == 200

    assert response.json() == {"api_version": "v1", "status": "available"}


def test_unknown_route(client):

    response = client.get("/unknown")

    assert response.status_code == 404

    assert response.json() == {"error": {"code": "NOT_FOUND", "message": "Not Found"}}


def test_unsupported_method(client):

    response = client.post("/")

    assert response.status_code == 405

    assert response.json() == {
        "error": {"code": "METHOD_NOT_ALLOWED", "message": "Method Not Allowed"}
    }

    assert "GET" in response.headers["Allow"]


def test_unversioned_api_route(client):

    response = client.get("/api/info")

    assert response.status_code == 404


def test_openapi_schema(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert schema["info"]["title"] == settings.app_name

    assert schema["info"]["version"] == settings.app_version

    expected_paths = {"/", "/health/live", "/health/ready", "/api/v1/info"}

    assert expected_paths.issubset(schema["paths"])


def test_documentation_endpoints(client):

    assert client.get("/docs").status_code == 200

    assert client.get("/redoc").status_code == 200


def test_documentation_disabled():

    config = settings.model_copy(update={"api_docs_enabled": False})

    application = create_app(config)

    with TestClient(application) as client:
        assert client.get("/").status_code == 200

        assert client.get("/docs").status_code == 404

        assert client.get("/redoc").status_code == 404

        assert client.get("/openapi.json").status_code == 404


def test_application_lifecycle(application):

    assert not hasattr(application.state, "started")

    with TestClient(application) as client:
        assert application.state.started is True

        assert application.state.started_at is not None

        assert application.state.shutdown_at is None

        assert client.get("/").status_code == 200

    assert application.state.started is False

    assert application.state.shutdown_at is not None


def test_openapi_response_schemas(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    models = schema["components"]["schemas"]

    expected_models = {
        "RootResponse",
        "APIInfoResponse",
        "LivenessResponse",
        "LivenessFailureResponse",
        "ReadinessChecks",
        "ReadinessResponse",
    }

    assert expected_models.issubset(models)

    for path in ("/health/live", "/health/ready"):
        responses = schema["paths"][path]["get"]["responses"]

        assert "200" in responses

        assert "503" in responses

    root_schema = schema["paths"]["/"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]

    assert root_schema["$ref"].endswith("/RootResponse")


def test_standard_error_response_schemas(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    models = schema["components"]["schemas"]

    assert "ErrorResponse" in models

    assert "ErrorDetail" in models

    assert "ValidationErrorDetail" in models

    responses = schema["paths"]["/api/v1/info"]["get"]["responses"]

    for status_code in ("422", "500"):
        response_schema = responses[status_code]["content"]["application/json"][
            "schema"
        ]

        assert response_schema["$ref"] == ("#/components/schemas/ErrorResponse")
