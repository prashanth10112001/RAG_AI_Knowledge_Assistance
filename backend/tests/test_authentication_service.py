from unittest.mock import patch
from uuid import uuid4

import pytest

from sqlalchemy.orm import Session

from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher

from app.core.config import settings

from app.core.exceptions import ConflictError, UnauthorizedError

from app.db.session import engine

from app.repositories.user_repository import UserRepository

from app.schemas.auth import RegisterRequest, LoginRequest

from app.security.password import verify_password

from app.security.tokens import decode_token

from app.services.authentication_service import (
    AuthenticationService,
    DUMMY_PASSWORD_HASH,
)

from app.schemas.auth import RefreshTokenRequest, LogoutRequest

from app.repositories.refresh_session_repository import RefreshSessionRepository

from app.security.tokens import hash_token


TEST_PASSWORD = "ExamplePassword123!"


@pytest.fixture
def session():

    with engine.connect() as connection:
        transaction = connection.begin()

        try:
            with Session(
                bind=connection,
                expire_on_commit=False,
                join_transaction_mode="create_savepoint",
            ) as db:
                yield db

        finally:
            transaction.rollback()


@pytest.fixture
def service(session):

    return AuthenticationService(session)


@pytest.fixture
def email():

    return f"test-{uuid4().hex}@example.com"


def register_user(service, email):

    return service.register(RegisterRequest(email=email, password=TEST_PASSWORD))


def test_register_user(service, session, email):

    response = register_user(service, email)

    assert response.id is not None

    assert response.email == email

    assert response.is_active is True

    assert "password_hash" not in (response.model_dump())

    with session.begin():
        user = UserRepository(session).get_by_id(response.id)

        assert user is not None

        assert user.password_hash != TEST_PASSWORD

        assert user.password_hash.startswith("$argon2id$")

        assert verify_password(TEST_PASSWORD, user.password_hash)


def test_duplicate_registration(service, email):

    register_user(service, email)

    with pytest.raises(ConflictError, match="Account already exists"):
        register_user(service, email.upper())


def test_authenticate_user(service, email):

    user = register_user(service, email)

    user_id = service.authenticate(LoginRequest(email=email, password=TEST_PASSWORD))

    assert user_id == user.id


def test_login_token_pair(service, email):

    user = register_user(service, email)

    response = service.login(LoginRequest(email=email.upper(), password=TEST_PASSWORD))

    access_claims = decode_token(response.access_token, "access")

    refresh_claims = decode_token(response.refresh_token, "refresh")

    assert access_claims.sub == user.id

    assert refresh_claims.sub == user.id

    assert access_claims.jti != refresh_claims.jti

    assert response.token_type == "bearer"

    assert response.expires_in == (settings.access_token_expire_minutes * 60)


def test_incorrect_password(service, email):

    register_user(service, email)

    with pytest.raises(UnauthorizedError, match="Invalid email or password"):
        service.login(LoginRequest(email=email, password="WrongPassword"))


def test_nonexistent_user(service, email):

    with pytest.raises(UnauthorizedError, match="Invalid email or password"):
        service.login(LoginRequest(email=email, password=TEST_PASSWORD))


def test_dummy_password_verification(service, email):

    with patch(
        "app.services.authentication_service.verify_password", return_value=False
    ) as mock_verify:
        with pytest.raises(UnauthorizedError):
            service.authenticate(LoginRequest(email=email, password=TEST_PASSWORD))

        mock_verify.assert_called_once_with(TEST_PASSWORD, DUMMY_PASSWORD_HASH)


def test_inactive_user(service, session, email):

    user = register_user(service, email)

    with session.begin():
        UserRepository(session).set_active(user.id, False)

    with pytest.raises(UnauthorizedError, match="Invalid email or password"):
        service.login(LoginRequest(email=email, password=TEST_PASSWORD))


def test_password_hash_upgrade(service, session, email):

    old_hasher = PasswordHash(
        (Argon2Hasher(time_cost=1, memory_cost=8192, parallelism=1),)
    )

    old_hash = old_hasher.hash(TEST_PASSWORD)

    with session.begin():
        user = UserRepository(session).create(email=email, password_hash=old_hash)

        user_id = user.id

    authenticated_id = service.authenticate(
        LoginRequest(email=email, password=TEST_PASSWORD)
    )

    assert authenticated_id == user_id

    with session.begin():
        updated_user = UserRepository(session).get_by_id(user_id)

        assert updated_user.password_hash != old_hash

        assert verify_password(TEST_PASSWORD, updated_user.password_hash)


def test_session_reusable_after_conflict(service, email):

    user = register_user(service, email)

    with pytest.raises(ConflictError):
        register_user(service, email)

    authenticated_id = service.authenticate(
        LoginRequest(email=email, password=TEST_PASSWORD)
    )

    assert authenticated_id == user.id


def test_login_persists_refresh_session(service, session, email):

    user = register_user(service, email)

    tokens = service.login(LoginRequest(email=email, password=TEST_PASSWORD))

    claims = decode_token(tokens.refresh_token, "refresh")

    with session.begin():
        record = RefreshSessionRepository(session).get_by_id(claims.jti)

        assert record is not None

        assert record.user_id == user.id

        assert record.token_hash == hash_token(tokens.refresh_token)

        assert record.revoked_at is None


def test_authentication_service_refresh(service, email):

    user = register_user(service, email)

    original = service.login(LoginRequest(email=email, password=TEST_PASSWORD))

    rotated = service.refresh(RefreshTokenRequest(refresh_token=original.refresh_token))

    assert rotated.refresh_token != (original.refresh_token)

    claims = decode_token(rotated.access_token, "access")

    assert claims.sub == user.id


def test_authentication_service_logout(service, email):

    register_user(service, email)

    tokens = service.login(LoginRequest(email=email, password=TEST_PASSWORD))

    service.logout(LogoutRequest(refresh_token=tokens.refresh_token))

    with pytest.raises(UnauthorizedError):
        service.refresh(RefreshTokenRequest(refresh_token=tokens.refresh_token))
