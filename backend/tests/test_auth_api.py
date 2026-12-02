from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from sqlalchemy.orm import Session

from app.api.dependencies import get_db, get_security_db

from app.core.config import settings

from app.db.session import engine

from app.main import create_app

from app.repositories.user_repository import UserRepository

from app.security.tokens import decode_token


from datetime import timedelta
from uuid import UUID

from app.repositories.user_repository import UserRepository

from app.security.tokens import _create_token, create_access_token

REGISTER_URL = "/api/v1/auth/register"

LOGIN_URL = "/api/v1/auth/login"

TEST_PASSWORD = "ExamplePassword123!"


@pytest.fixture
def auth_client():

    with engine.connect() as connection:
        transaction = connection.begin()

        application = create_app()

        def override_get_db():

            with Session(
                bind=connection,
                expire_on_commit=False,
                join_transaction_mode="create_savepoint",
            ) as session:
                yield session

        application.dependency_overrides[get_db] = override_get_db

        application.dependency_overrides[get_security_db] = override_get_db

        try:
            with TestClient(application) as client:
                yield client

        finally:
            application.dependency_overrides.clear()

            transaction.rollback()


@pytest.fixture
def credentials():

    return {"email": f"test-{uuid4().hex}@example.com", "password": TEST_PASSWORD}


def test_register_user(auth_client, credentials):

    response = auth_client.post(REGISTER_URL, json=credentials)

    assert response.status_code == 201

    data = response.json()

    assert data["email"] == credentials["email"]

    assert data["id"]

    assert data["is_active"] is True

    assert data["created_at"]

    assert data["updated_at"]

    assert "password_hash" not in data

    assert "password" not in data

    assert TEST_PASSWORD not in response.text


def test_duplicate_registration(auth_client, credentials):

    first = auth_client.post(REGISTER_URL, json=credentials)

    assert first.status_code == 201

    duplicate = auth_client.post(
        REGISTER_URL, json={**credentials, "email": credentials["email"].upper()}
    )

    assert duplicate.status_code == 409

    assert duplicate.json() == {
        "error": {"code": "CONFLICT", "message": "Account already exists"}
    }


def test_invalid_registration_password(auth_client, credentials):

    response = auth_client.post(REGISTER_URL, json={**credentials, "password": "short"})

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("VALIDATION_ERROR")

    # assert "short" not in response.text or all(
    #     "input" not in detail for detail in response.json()["error"]["details"]
    # )
    details = response.json()["error"]["details"]

    assert any(
        detail["type"] in ("string_too_short", "too_short") for detail in details
    )

    assert any(
        detail["message"] == "Value must contain at least 15 characters"
        for detail in details
    )

    assert all("input" not in detail and "ctx" not in detail for detail in details)


def test_extra_registration_fields(auth_client, credentials):

    response = auth_client.post(REGISTER_URL, json={**credentials, "role": "admin"})

    assert response.status_code == 422

    assert any(
        detail["type"] == "extra_forbidden"
        for detail in response.json()["error"]["details"]
    )


def test_successful_login(auth_client, credentials):

    registration = auth_client.post(REGISTER_URL, json=credentials)

    assert registration.status_code == 201

    response = auth_client.post(LOGIN_URL, json=credentials)

    assert response.status_code == 200

    data = response.json()

    assert data["token_type"] == "bearer"

    assert data["expires_in"] == (settings.access_token_expire_minutes * 60)

    access_claims = decode_token(data["access_token"], "access")

    refresh_claims = decode_token(data["refresh_token"], "refresh")

    assert str(access_claims.sub) == (registration.json()["id"])

    assert access_claims.sub == refresh_claims.sub

    assert response.headers["Cache-Control"] == ("no-store")

    assert response.headers["Pragma"] == "no-cache"


def test_incorrect_password(auth_client, credentials):

    registration = auth_client.post(REGISTER_URL, json=credentials)

    assert registration.status_code == 201

    response = auth_client.post(
        LOGIN_URL, json={**credentials, "password": "WrongPassword"}
    )

    assert response.status_code == 401

    assert response.json() == {
        "error": {"code": "UNAUTHORIZED", "message": "Invalid email or password"}
    }

    assert response.headers["WWW-Authenticate"] == ("Bearer")


def test_nonexistent_user(auth_client, credentials):

    response = auth_client.post(LOGIN_URL, json=credentials)

    assert response.status_code == 401

    assert response.json() == {
        "error": {"code": "UNAUTHORIZED", "message": "Invalid email or password"}
    }


def test_login_email_normalization(auth_client, credentials):

    registration = auth_client.post(REGISTER_URL, json=credentials)

    assert registration.status_code == 201

    response = auth_client.post(
        LOGIN_URL, json={**credentials, "email": credentials["email"].upper()}
    )

    assert response.status_code == 200


def test_auth_openapi_contract(auth_client):

    response = auth_client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    registration = paths[REGISTER_URL]["post"]

    login = paths[LOGIN_URL]["post"]

    assert "201" in registration["responses"]

    assert "409" in registration["responses"]

    assert "200" in login["responses"]

    assert "401" in login["responses"]

    for operation in (registration, login):
        responses = operation["responses"]

        assert "422" in responses

        assert "500" in responses


ME_URL = "/api/v1/auth/me"


def register_and_login(auth_client, credentials):

    registration = auth_client.post(REGISTER_URL, json=credentials)

    assert registration.status_code == 201

    login = auth_client.post(LOGIN_URL, json=credentials)

    assert login.status_code == 200

    return registration.json(), login.json()


def bearer_headers(token):

    return {"Authorization": f"Bearer {token}"}


def test_get_current_user(auth_client, credentials):

    user, tokens = register_and_login(auth_client, credentials)

    response = auth_client.get(ME_URL, headers=bearer_headers(tokens["access_token"]))

    assert response.status_code == 200

    assert response.json() == user

    assert "password_hash" not in response.json()


def test_missing_access_token(auth_client):

    response = auth_client.get(ME_URL)

    assert response.status_code == 401

    assert response.json()["error"]["code"] == ("UNAUTHORIZED")

    assert response.headers["WWW-Authenticate"] == ("Bearer")


def test_invalid_access_token(auth_client):

    response = auth_client.get(ME_URL, headers=bearer_headers("invalid-access-token"))

    assert response.status_code == 401


def test_expired_access_token(auth_client):

    token = _create_token(
        user_id=uuid4(), token_type="access", expires_delta=timedelta(seconds=-60)
    )

    response = auth_client.get(ME_URL, headers=bearer_headers(token))

    assert response.status_code == 401


def test_refresh_token_cannot_access_me(auth_client, credentials):

    _, tokens = register_and_login(auth_client, credentials)

    response = auth_client.get(ME_URL, headers=bearer_headers(tokens["refresh_token"]))

    assert response.status_code == 401


def test_token_for_nonexistent_user(auth_client):

    token = create_access_token(uuid4())

    response = auth_client.get(ME_URL, headers=bearer_headers(token))

    assert response.status_code == 401


def test_invalid_authentication_scheme(auth_client):

    response = auth_client.get(ME_URL, headers={"Authorization": "Basic invalid"})

    assert response.status_code == 401


def test_inactive_user_access_denied(auth_client, credentials):

    user, tokens = register_and_login(auth_client, credentials)

    override = auth_client.app.dependency_overrides[get_db]

    dependency = override()

    try:
        session = next(dependency)

        with session.begin():
            repository = UserRepository(session)

            assert repository.set_active(UUID(user["id"]), False)

    finally:
        dependency.close()

    response = auth_client.get(ME_URL, headers=bearer_headers(tokens["access_token"]))

    assert response.status_code == 401


def test_authentication_openapi_security(auth_client):

    response = auth_client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    security_scheme = schema["components"]["securitySchemes"]["BearerAuth"]

    assert security_scheme["type"] == "http"

    assert security_scheme["scheme"] == "bearer"

    assert security_scheme["bearerFormat"] == "JWT"

    operation = schema["paths"][ME_URL]["get"]

    assert {"BearerAuth": []} in operation["security"]

    assert "401" in operation["responses"]


REFRESH_URL = "/api/v1/auth/refresh"

LOGOUT_URL = "/api/v1/auth/logout"


def test_successful_refresh(auth_client, credentials):

    user, original = register_and_login(auth_client, credentials)

    response = auth_client.post(
        REFRESH_URL, json={"refresh_token": original["refresh_token"]}
    )

    assert response.status_code == 200

    rotated = response.json()

    assert rotated["access_token"] != (original["access_token"])

    assert rotated["refresh_token"] != (original["refresh_token"])

    access_claims = decode_token(rotated["access_token"], "access")

    refresh_claims = decode_token(rotated["refresh_token"], "refresh")

    assert str(access_claims.sub) == user["id"]

    assert access_claims.sub == refresh_claims.sub

    assert rotated["token_type"] == "bearer"

    assert rotated["expires_in"] == (settings.access_token_expire_minutes * 60)

    assert response.headers["Cache-Control"] == ("no-store")

    assert response.headers["Pragma"] == "no-cache"


def test_refreshed_access_token(auth_client, credentials):

    user, tokens = register_and_login(auth_client, credentials)

    refreshed = auth_client.post(
        REFRESH_URL, json={"refresh_token": tokens["refresh_token"]}
    )

    assert refreshed.status_code == 200

    response = auth_client.get(
        ME_URL, headers=bearer_headers(refreshed.json()["access_token"])
    )

    assert response.status_code == 200

    assert response.json() == user


def test_refresh_token_replay(auth_client, credentials):

    _, original = register_and_login(auth_client, credentials)

    rotated = auth_client.post(
        REFRESH_URL, json={"refresh_token": original["refresh_token"]}
    )

    assert rotated.status_code == 200

    replay = auth_client.post(
        REFRESH_URL, json={"refresh_token": original["refresh_token"]}
    )

    assert replay.status_code == 401

    replacement = auth_client.post(
        REFRESH_URL, json={"refresh_token": (rotated.json()["refresh_token"])}
    )

    assert replacement.status_code == 401


def test_invalid_refresh_token(auth_client):

    response = auth_client.post(REFRESH_URL, json={"refresh_token": "invalid-token"})

    assert response.status_code == 401

    assert response.json()["error"]["code"] == ("UNAUTHORIZED")


def test_missing_refresh_token(auth_client):

    response = auth_client.post(REFRESH_URL, json={})

    assert response.status_code == 422

    assert response.json()["error"]["code"] == ("VALIDATION_ERROR")


def test_access_token_cannot_refresh(auth_client, credentials):

    _, tokens = register_and_login(auth_client, credentials)

    response = auth_client.post(
        REFRESH_URL, json={"refresh_token": tokens["access_token"]}
    )

    assert response.status_code == 401


def test_successful_logout(auth_client, credentials):

    _, tokens = register_and_login(auth_client, credentials)

    response = auth_client.post(
        LOGOUT_URL, json={"refresh_token": tokens["refresh_token"]}
    )

    assert response.status_code == 204

    assert response.content == b""


def test_refresh_after_logout(auth_client, credentials):

    _, tokens = register_and_login(auth_client, credentials)

    payload = {"refresh_token": tokens["refresh_token"]}

    logout_response = auth_client.post(LOGOUT_URL, json=payload)

    assert logout_response.status_code == 204

    refresh_response = auth_client.post(REFRESH_URL, json=payload)

    assert refresh_response.status_code == 401


def test_repeated_logout(auth_client, credentials):

    _, tokens = register_and_login(auth_client, credentials)

    payload = {"refresh_token": tokens["refresh_token"]}

    first = auth_client.post(LOGOUT_URL, json=payload)

    second = auth_client.post(LOGOUT_URL, json=payload)

    assert first.status_code == 204

    assert second.status_code == 204


def test_invalid_logout_token(auth_client):

    response = auth_client.post(LOGOUT_URL, json={"refresh_token": "invalid-token"})

    assert response.status_code == 401


def test_access_token_cannot_logout(auth_client, credentials):

    _, tokens = register_and_login(auth_client, credentials)

    response = auth_client.post(
        LOGOUT_URL, json={"refresh_token": tokens["access_token"]}
    )

    assert response.status_code == 401


def test_access_token_valid_after_logout(auth_client, credentials):

    _, tokens = register_and_login(auth_client, credentials)

    response = auth_client.post(
        LOGOUT_URL, json={"refresh_token": tokens["refresh_token"]}
    )

    assert response.status_code == 204

    me_response = auth_client.get(
        ME_URL, headers=bearer_headers(tokens["access_token"])
    )

    assert me_response.status_code == 200


def test_refresh_logout_openapi_contract(auth_client):

    response = auth_client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    refresh = paths[REFRESH_URL]["post"]

    logout = paths[LOGOUT_URL]["post"]

    assert "200" in refresh["responses"]

    assert "204" in logout["responses"]

    assert "content" not in (logout["responses"]["204"])

    for operation in (refresh, logout):
        assert "401" in operation["responses"]

        assert "422" in operation["responses"]

        assert "500" in operation["responses"]

        assert not operation.get("security")
