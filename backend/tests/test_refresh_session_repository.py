import hashlib

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from sqlalchemy.exc import IntegrityError

from app.db.session import SessionLocal

from app.repositories.user_repository import UserRepository

from app.repositories.refresh_session_repository import RefreshSessionRepository


@pytest.fixture
def session():

    with SessionLocal() as db:
        try:
            yield db

        finally:
            db.rollback()


@pytest.fixture
def user(session):

    return UserRepository(session).create(
        email=f"test-{uuid4().hex}@example.com", password_hash="placeholder-test-hash"
    )


@pytest.fixture
def repository(session):

    return RefreshSessionRepository(session)


def create_test_session(repository, user_id, family_id=None):

    token_id = uuid4()

    now = datetime.now(timezone.utc)

    token_hash = hashlib.sha256(str(token_id).encode("utf-8")).hexdigest()

    return repository.create(
        token_id=token_id,
        user_id=user_id,
        family_id=family_id or uuid4(),
        token_hash=token_hash,
        created_at=now,
        expires_at=now + timedelta(days=7),
    )


def test_create_refresh_session(repository, user):

    token = create_test_session(repository, user.id)

    assert token.id is not None

    assert token.user_id == user.id

    assert token.family_id is not None

    assert len(token.token_hash) == 64

    assert token.expires_at > token.created_at

    assert token.revoked_at is None

    assert token.replaced_by_id is None


def test_get_refresh_session(repository, user):

    token = create_test_session(repository, user.id)

    found = repository.get_by_id(token.id)

    assert found is not None

    assert found.id == token.id

    assert found.token_hash == token.token_hash


def test_get_refresh_session_for_update(repository, user):

    token = create_test_session(repository, user.id)

    found = repository.get_by_id_for_update(token.id)

    assert found is not None

    assert found.id == token.id


def test_missing_refresh_session(repository):

    missing_id = uuid4()

    assert repository.get_by_id(missing_id) is None

    assert repository.get_by_id_for_update(missing_id) is None

    assert repository.revoke(missing_id, datetime.now(timezone.utc)) is False


def test_revoke_refresh_session(repository, user):

    token = create_test_session(repository, user.id)

    now = datetime.now(timezone.utc)

    assert repository.revoke(token.id, now) is True

    repository.session.refresh(token)

    assert token.revoked_at == now


def test_repeated_revocation(repository, user):

    token = create_test_session(repository, user.id)

    now = datetime.now(timezone.utc)

    assert repository.revoke(token.id, now) is True

    assert repository.revoke(token.id, now + timedelta(minutes=1)) is False

    repository.session.refresh(token)

    assert token.revoked_at == now


def test_set_replacement(repository, user):

    original = create_test_session(repository, user.id)

    repository.revoke(original.id, datetime.now(timezone.utc))

    replacement = create_test_session(repository, user.id, original.family_id)

    assert repository.set_replacement(original.id, replacement.id) is True

    repository.session.refresh(original)

    assert original.replaced_by_id == replacement.id

    assert original.revoked_at is not None

    assert replacement.revoked_at is None


def test_replacement_family_mismatch(repository, user):

    original = create_test_session(repository, user.id)

    repository.revoke(original.id, datetime.now(timezone.utc))

    replacement = create_test_session(repository, user.id)

    with pytest.raises(ValueError, match="same user and token family"):
        repository.set_replacement(original.id, replacement.id)


def test_revoke_family(repository, user):

    original = create_test_session(repository, user.id)

    first_revocation = datetime.now(timezone.utc)

    repository.revoke(original.id, first_revocation)

    replacement = create_test_session(repository, user.id, original.family_id)

    repository.set_replacement(original.id, replacement.id)

    independent = create_test_session(repository, user.id)

    now = datetime.now(timezone.utc)

    affected = repository.revoke_family(original.family_id, now)

    assert affected == 1

    for token in (original, replacement, independent):
        repository.session.refresh(token)

    assert original.revoked_at == first_revocation

    assert replacement.revoked_at == now

    assert independent.revoked_at is None


def test_revoke_all_for_user(repository, session, user):

    other_user = UserRepository(session).create(
        email=f"test-{uuid4().hex}@example.com", password_hash="placeholder-test-hash"
    )

    first = create_test_session(repository, user.id)

    second = create_test_session(repository, user.id)

    independent = create_test_session(repository, other_user.id)

    now = datetime.now(timezone.utc)

    affected = repository.revoke_all_for_user(user.id, now)

    assert affected == 2

    for token in (first, second, independent):
        session.refresh(token)

    assert first.revoked_at == now

    assert second.revoked_at == now

    assert independent.revoked_at is None


def test_only_one_unrevoked_token_per_family(repository, session, user):

    original = create_test_session(repository, user.id)

    with pytest.raises(IntegrityError):
        with session.begin_nested():
            create_test_session(repository, user.id, original.family_id)

    assert repository.get_by_id(original.id) is not None
