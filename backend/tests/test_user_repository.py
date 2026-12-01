from uuid import uuid4

import pytest

from app.core.normalization import normalize_email
from app.db.session import SessionLocal
from app.repositories.user_repository import UserRepository


@pytest.fixture
def repository():

    with SessionLocal() as session:
        try:
            yield UserRepository(session)

        finally:
            session.rollback()


@pytest.fixture
def test_email():

    return f"test-{uuid4().hex}@example.com"


TEST_HASH = "placeholder-test-hash"


def test_create_user(repository, test_email):

    user = repository.create(email=test_email, password_hash=TEST_HASH)

    assert user.id is not None

    assert user.email == test_email

    assert user.password_hash == TEST_HASH

    assert user.is_active is True

    assert user.created_at is not None

    assert user.updated_at is not None


def test_get_user_by_id(repository, test_email):

    user = repository.create(email=test_email, password_hash=TEST_HASH)

    found = repository.get_by_id(user.id)

    assert found is not None

    assert found.id == user.id


def test_get_user_by_email(repository, test_email):

    user = repository.create(email=test_email.upper(), password_hash=TEST_HASH)

    found = repository.get_by_email(f" {test_email.upper()} ")

    assert found is not None

    assert found.id == user.id

    assert found.email == test_email


def test_missing_user(repository, test_email):

    assert repository.get_by_id(uuid4()) is None

    assert repository.get_by_email(test_email) is None


def test_create_if_absent(repository, test_email):

    user = repository.create_if_absent(email=test_email, password_hash=TEST_HASH)

    assert user is not None

    assert user.id is not None

    duplicate = repository.create_if_absent(
        email=test_email.upper(), password_hash="another-test-hash"
    )

    assert duplicate is None

    existing = repository.get_by_email(test_email)

    assert existing.id == user.id

    assert existing.password_hash == TEST_HASH


def test_update_password_hash(repository, test_email):

    user = repository.create(email=test_email, password_hash=TEST_HASH)

    updated = repository.update_password_hash(user.id, "updated-test-hash")

    assert updated is True

    repository.session.refresh(user)

    assert user.password_hash == ("updated-test-hash")


def test_set_active(repository, test_email):

    user = repository.create(email=test_email, password_hash=TEST_HASH)

    assert repository.set_active(user.id, False) is True

    repository.session.refresh(user)

    assert user.is_active is False

    assert repository.set_active(user.id, True) is True

    repository.session.refresh(user)

    assert user.is_active is True


def test_update_missing_user(repository):

    missing_id = uuid4()

    assert repository.update_password_hash(missing_id, TEST_HASH) is False

    assert repository.set_active(missing_id, False) is False


def test_empty_password_hash(repository, test_email):

    with pytest.raises(ValueError, match="Password hash cannot be empty"):
        repository.create(email=test_email, password_hash=" ")


def test_normalize_email():

    assert normalize_email(" Example@EXAMPLE.COM ") == "example@example.com"


@pytest.mark.parametrize("email", ["", "invalid-email", "@example.com"])
def test_invalid_email(email):

    with pytest.raises(ValueError, match="Invalid email address"):
        normalize_email(email)
