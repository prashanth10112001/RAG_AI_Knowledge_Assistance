from unittest.mock import patch
from uuid import uuid4

import pytest

from sqlalchemy.orm import Session

from app.core.exceptions import UnauthorizedError

from app.db.session import engine

from app.repositories.user_repository import UserRepository

from app.repositories.refresh_session_repository import RefreshSessionRepository

from app.security.tokens import decode_token, create_refresh_token, hash_token

from app.services.refresh_session_service import RefreshSessionService

from datetime import datetime, timedelta, timezone

from app.security.tokens import _create_token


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
def user_id(session):

    with session.begin():
        user = UserRepository(session).create(
            email=f"test-{uuid4().hex}@example.com",
            password_hash="placeholder-test-hash",
        )

        return user.id


@pytest.fixture
def service(session):

    return RefreshSessionService(session)


def get_session_data(session, token):

    claims = decode_token(token, "refresh")

    with session.begin():
        record = RefreshSessionRepository(session).get_by_id(claims.jti)

        assert record is not None

        return {
            "id": record.id,
            "user_id": record.user_id,
            "family_id": record.family_id,
            "token_hash": record.token_hash,
            "revoked_at": record.revoked_at,
            "replaced_by_id": record.replaced_by_id,
        }


def test_issue_tokens(service, session, user_id):

    tokens = service.issue_tokens(user_id)

    record = get_session_data(session, tokens.refresh_token)

    claims = decode_token(tokens.refresh_token, "refresh")

    assert record["id"] == claims.jti

    assert record["user_id"] == user_id

    assert record["token_hash"] == hash_token(tokens.refresh_token)

    assert record["token_hash"] != (tokens.refresh_token)

    assert record["revoked_at"] is None

    assert decode_token(tokens.access_token, "access").sub == user_id


def test_independent_token_families(service, session, user_id):

    first = service.issue_tokens(user_id)

    second = service.issue_tokens(user_id)

    first_record = get_session_data(session, first.refresh_token)

    second_record = get_session_data(session, second.refresh_token)

    assert first_record["family_id"] != second_record["family_id"]


def test_rotate_refresh_token(service, session, user_id):

    original = service.issue_tokens(user_id)

    rotated = service.rotate(original.refresh_token)

    old_record = get_session_data(session, original.refresh_token)

    new_record = get_session_data(session, rotated.refresh_token)

    assert original.refresh_token != (rotated.refresh_token)

    assert old_record["revoked_at"] is not None

    assert new_record["revoked_at"] is None

    assert old_record["family_id"] == (new_record["family_id"])

    assert old_record["replaced_by_id"] == (new_record["id"])


def test_refresh_token_replay(service, session, user_id):

    original = service.issue_tokens(user_id)

    rotated = service.rotate(original.refresh_token)

    with pytest.raises(UnauthorizedError):
        service.rotate(original.refresh_token)

    replacement = get_session_data(session, rotated.refresh_token)

    assert replacement["revoked_at"] is not None

    with pytest.raises(UnauthorizedError):
        service.rotate(rotated.refresh_token)


def test_replay_isolated_to_token_family(service, session, user_id):

    first = service.issue_tokens(user_id)

    independent = service.issue_tokens(user_id)

    service.rotate(first.refresh_token)

    with pytest.raises(UnauthorizedError):
        service.rotate(first.refresh_token)

    other_record = get_session_data(session, independent.refresh_token)

    assert other_record["revoked_at"] is None

    renewed = service.rotate(independent.refresh_token)

    assert renewed.refresh_token


def test_unregistered_refresh_token(service, user_id):

    token = create_refresh_token(user_id)

    with pytest.raises(UnauthorizedError):
        service.rotate(token)


def test_access_token_cannot_be_rotated(service, user_id):

    tokens = service.issue_tokens(user_id)

    with pytest.raises(UnauthorizedError):
        service.rotate(tokens.access_token)


def test_inactive_user_refresh_rejected(service, session, user_id):

    tokens = service.issue_tokens(user_id)

    with session.begin():
        UserRepository(session).set_active(user_id, False)

    with pytest.raises(UnauthorizedError):
        service.rotate(tokens.refresh_token)

    with pytest.raises(UnauthorizedError):
        service.issue_tokens(user_id)


def test_token_fingerprint_mismatch(service, session, user_id):

    tokens = service.issue_tokens(user_id)

    claims = decode_token(tokens.refresh_token, "refresh")

    with session.begin():
        record = RefreshSessionRepository(session).get_by_id(claims.jti)

        record.token_hash = "0" * 64

    with pytest.raises(UnauthorizedError):
        service.rotate(tokens.refresh_token)


def test_rotation_failure_rolls_back(service, session, user_id):

    original = service.issue_tokens(user_id)

    with patch.object(
        service.repository,
        "set_replacement",
        side_effect=RuntimeError("Simulated rotation failure"),
    ):
        with pytest.raises(RuntimeError, match="Simulated rotation failure"):
            service.rotate(original.refresh_token)

    record = get_session_data(session, original.refresh_token)

    assert record["revoked_at"] is None

    assert record["replaced_by_id"] is None

    rotated = service.rotate(original.refresh_token)

    assert rotated.refresh_token


def test_logout_revokes_session(service, session, user_id):

    tokens = service.issue_tokens(user_id)

    service.revoke_session(tokens.refresh_token)

    record = get_session_data(session, tokens.refresh_token)

    assert record["revoked_at"] is not None

    with pytest.raises(UnauthorizedError):
        service.rotate(tokens.refresh_token)


def test_repeated_logout(service, session, user_id):

    tokens = service.issue_tokens(user_id)

    service.revoke_session(tokens.refresh_token)

    first = get_session_data(session, tokens.refresh_token)

    service.revoke_session(tokens.refresh_token)

    second = get_session_data(session, tokens.refresh_token)

    assert first["revoked_at"] is not None

    assert first["revoked_at"] == (second["revoked_at"])


def test_logout_isolates_token_families(service, session, user_id):

    first = service.issue_tokens(user_id)

    independent = service.issue_tokens(user_id)

    service.revoke_session(first.refresh_token)

    record = get_session_data(session, independent.refresh_token)

    assert record["revoked_at"] is None

    renewed = service.rotate(independent.refresh_token)

    assert renewed.refresh_token


def test_logout_using_rotated_token(service, session, user_id):

    original = service.issue_tokens(user_id)

    rotated = service.rotate(original.refresh_token)

    service.revoke_session(original.refresh_token)

    replacement = get_session_data(session, rotated.refresh_token)

    assert replacement["revoked_at"] is not None

    with pytest.raises(UnauthorizedError):
        service.rotate(rotated.refresh_token)


def test_access_token_cannot_logout(service, user_id):

    tokens = service.issue_tokens(user_id)

    with pytest.raises(UnauthorizedError):
        service.revoke_session(tokens.access_token)


def test_expired_refresh_token(service, session, user_id):

    expired_token = _create_token(
        user_id=user_id, token_type="refresh", expires_delta=timedelta(seconds=-60)
    )

    with pytest.raises(UnauthorizedError):
        service.rotate(expired_token)

    with pytest.raises(UnauthorizedError):
        service.revoke_session(expired_token)


def test_expired_database_session(service, session, user_id):

    tokens = service.issue_tokens(user_id)

    claims = decode_token(tokens.refresh_token, "refresh")

    now = datetime.now(timezone.utc)

    with session.begin():
        record = RefreshSessionRepository(session).get_by_id(claims.jti)

        record.created_at = now - timedelta(days=8)

        record.expires_at = now - timedelta(days=1)

    with pytest.raises(UnauthorizedError):
        service.rotate(tokens.refresh_token)

    with pytest.raises(UnauthorizedError):
        service.revoke_session(tokens.refresh_token)
