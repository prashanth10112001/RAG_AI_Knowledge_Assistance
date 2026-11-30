import pytest

from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from app.main import create_app


class ExampleRequest(BaseModel):
    name: str = Field(min_length=3)

    quantity: int = Field(gt=0)


@pytest.fixture
def validation_client():

    application = create_app()

    @application.post("/test-validation")
    def validate_request(data: ExampleRequest):

        return data

    @application.get("/test-http-error")
    def trigger_http_error():

        raise HTTPException(
            status_code=401,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    with TestClient(application) as client:
        yield client


def test_valid_request(validation_client):

    response = validation_client.post(
        "/test-validation", json={"name": "Document", "quantity": 2}
    )

    assert response.status_code == 200

    assert response.json() == {"name": "Document", "quantity": 2}


def test_missing_field(validation_client):

    response = validation_client.post("/test-validation", json={"quantity": 2})

    assert response.status_code == 422

    error = response.json()["error"]

    assert error["code"] == "VALIDATION_ERROR"

    assert error["details"][0] == {
        "location": ["body", "name"],
        "message": "Field required",
        "type": "missing",
    }


def test_invalid_field_types(validation_client):

    response = validation_client.post(
        "/test-validation", json={"name": 123, "quantity": "invalid"}
    )

    assert response.status_code == 422

    details = response.json()["error"]["details"]

    assert len(details) == 2

    assert {item["type"] for item in details} == {"string_type", "int_parsing"}


def test_invalid_field_constraints(validation_client):

    response = validation_client.post(
        "/test-validation", json={"name": "ab", "quantity": 0}
    )

    assert response.status_code == 422

    details = response.json()["error"]["details"]

    assert {item["type"] for item in details} == {"string_too_short", "greater_than"}


def test_sensitive_input_not_exposed(validation_client):

    response = validation_client.post(
        "/test-validation", json={"name": "Document", "quantity": "private-test-value"}
    )

    assert response.status_code == 422

    assert "private-test-value" not in response.text

    details = response.json()["error"]["details"]

    for item in details:
        assert "input" not in item

        assert "ctx" not in item


def test_malformed_json(validation_client):

    response = validation_client.post(
        "/test-validation",
        content='{"name":',
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("VALIDATION_ERROR")


def test_http_exception_headers(validation_client):

    response = validation_client.get("/test-http-error")

    assert response.status_code == 401

    assert response.json()["error"]["code"] == ("UNAUTHORIZED")

    assert response.headers["WWW-Authenticate"] == ("Bearer")
