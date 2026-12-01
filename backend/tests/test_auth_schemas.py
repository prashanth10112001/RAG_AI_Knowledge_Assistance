from datetime import datetime, timezone
from uuid import uuid4

import pytest

from pydantic import ValidationError

from app.models.user import User

from app.schemas.auth import (
    RegisterRequest,
    LoginRequest,
    UserResponse,
    TokenResponse,
    RefreshTokenRequest,
    LogoutRequest,
    MIN_REGISTRATION_PASSWORD_LENGTH,
    MAX_TOKEN_LENGTH,
)

from app.security.password import MAX_PASSWORD_LENGTH


TEST_PASSWORD = "ExamplePassword123!"


def test_valid_registration():

    request = RegisterRequest(email=" Example@EXAMPLE.COM ", password=TEST_PASSWORD)

    assert request.email == ("example@example.com")

    assert request.password.get_secret_value() == TEST_PASSWORD


@pytest.mark.parametrize(
    "password",
    ["", "a" * (MIN_REGISTRATION_PASSWORD_LENGTH - 1), "a" * (MAX_PASSWORD_LENGTH + 1)],
)
def test_invalid_registration_password(password):

    with pytest.raises(ValidationError):
        RegisterRequest(email="example@example.com", password=password)


@pytest.mark.parametrize(
    "length", [MIN_REGISTRATION_PASSWORD_LENGTH, MAX_PASSWORD_LENGTH]
)
def test_registration_password_boundaries(length):

    request = RegisterRequest(email="example@example.com", password="a" * length)

    assert len(request.password.get_secret_value()) == length


def test_invalid_registration_email():

    with pytest.raises(ValidationError):
        RegisterRequest(email="invalid-email", password=TEST_PASSWORD)


def test_extra_registration_fields():

    with pytest.raises(ValidationError):
        RegisterRequest(
            email="example@example.com", password=TEST_PASSWORD, role="admin"
        )


def test_password_preserves_spaces():

    password = "  ExamplePassword123!  "

    request = RegisterRequest(email="example@example.com", password=password)

    assert request.password.get_secret_value() == password


def test_password_is_masked():

    request = RegisterRequest(email="example@example.com", password=TEST_PASSWORD)

    assert TEST_PASSWORD not in repr(request)

    assert TEST_PASSWORD not in request.model_dump_json()


def test_valid_login():

    request = LoginRequest(email="EXAMPLE@EXAMPLE.COM", password="old")

    assert request.email == ("example@example.com")

    assert request.password.get_secret_value() == "old"


@pytest.mark.parametrize("password", ["", "a" * (MAX_PASSWORD_LENGTH + 1)])
def test_invalid_login_password(password):

    with pytest.raises(ValidationError):
        LoginRequest(email="example@example.com", password=password)


def test_user_response_excludes_password_hash():

    now = datetime.now(timezone.utc)

    user = User(
        id=uuid4(),
        email="example@example.com",
        password_hash="private-test-hash",
        is_active=True,
        created_at=now,
        updated_at=now,
    )

    response = UserResponse.model_validate(user)

    data = response.model_dump(mode="json")

    assert data["id"] == str(user.id)

    assert data["email"] == user.email

    assert data["is_active"] is True

    assert "password_hash" not in data

    assert "private-test-hash" not in response.model_dump_json()


def test_token_response():

    response = TokenResponse(
        access_token="test-access-token",
        refresh_token="test-refresh-token",
        expires_in=900,
    )

    assert response.model_dump() == {
        "access_token": "test-access-token",
        "refresh_token": "test-refresh-token",
        "token_type": "bearer",
        "expires_in": 900,
    }


def test_invalid_token_expiration():

    with pytest.raises(ValidationError):
        TokenResponse(
            access_token="test-access-token",
            refresh_token="test-refresh-token",
            expires_in=0,
        )


@pytest.mark.parametrize("schema", [RefreshTokenRequest, LogoutRequest])
def test_refresh_token_request(schema):

    request = schema(refresh_token="test-refresh-token")

    assert request.refresh_token.get_secret_value() == "test-refresh-token"

    assert "test-refresh-token" not in repr(request)


@pytest.mark.parametrize("token", ["", "a" * (MAX_TOKEN_LENGTH + 1)])
def test_invalid_refresh_token_request(token):

    with pytest.raises(ValidationError):
        RefreshTokenRequest(refresh_token=token)
