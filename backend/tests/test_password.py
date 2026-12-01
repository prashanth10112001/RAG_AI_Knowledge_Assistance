import pytest

from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher

from app.security.password import (
    MAX_PASSWORD_LENGTH,
    hash_password,
    verify_password,
    verify_and_update_password,
)


TEST_PASSWORD = "ExamplePassword123!"


def test_hash_password():

    hashed = hash_password(TEST_PASSWORD)

    assert isinstance(hashed, str)

    assert hashed != TEST_PASSWORD

    assert hashed.startswith("$argon2id$")


def test_verify_correct_password():

    hashed = hash_password(TEST_PASSWORD)

    assert verify_password(TEST_PASSWORD, hashed) is True


def test_verify_incorrect_password():

    hashed = hash_password(TEST_PASSWORD)

    assert verify_password("WrongPassword", hashed) is False


def test_random_password_salts():

    first_hash = hash_password(TEST_PASSWORD)

    second_hash = hash_password(TEST_PASSWORD)

    assert first_hash != second_hash

    assert verify_password(TEST_PASSWORD, first_hash)

    assert verify_password(TEST_PASSWORD, second_hash)


def test_password_case_sensitivity():

    hashed = hash_password(TEST_PASSWORD)

    assert verify_password(TEST_PASSWORD.lower(), hashed) is False


def test_password_unicode_and_spaces():

    password = "  Secure密码🔐123!  "

    hashed = hash_password(password)

    assert verify_password(password, hashed) is True

    assert verify_password(password.strip(), hashed) is False


@pytest.mark.parametrize("password", ["", None, 123, "a" * (MAX_PASSWORD_LENGTH + 1)])
def test_invalid_password_input(password):

    with pytest.raises(ValueError):
        hash_password(password)


def test_maximum_password_length():

    password = "a" * MAX_PASSWORD_LENGTH

    hashed = hash_password(password)

    assert verify_password(password, hashed) is True


def test_invalid_verification_input():

    hashed = hash_password(TEST_PASSWORD)

    assert verify_password("", hashed) is False

    assert verify_and_update_password("", hashed) == (False, None)


def test_invalid_stored_hash():

    assert verify_password(TEST_PASSWORD, "invalid-hash") is False

    assert verify_and_update_password(TEST_PASSWORD, "invalid-hash") == (False, None)


def test_current_hash_requires_no_update():

    hashed = hash_password(TEST_PASSWORD)

    valid, updated_hash = verify_and_update_password(TEST_PASSWORD, hashed)

    assert valid is True

    assert updated_hash is None


def test_incorrect_password_prevents_update():

    hashed = hash_password(TEST_PASSWORD)

    valid, updated_hash = verify_and_update_password("WrongPassword", hashed)

    assert valid is False

    assert updated_hash is None


def test_outdated_hash_upgrade():

    old_hasher = PasswordHash(
        (Argon2Hasher(time_cost=1, memory_cost=8192, parallelism=1),)
    )

    old_hash = old_hasher.hash(TEST_PASSWORD)

    valid, updated_hash = verify_and_update_password(TEST_PASSWORD, old_hash)

    assert valid is True

    assert updated_hash is not None

    assert updated_hash != old_hash

    assert verify_password(TEST_PASSWORD, updated_hash) is True

    assert verify_and_update_password(TEST_PASSWORD, updated_hash) == (True, None)
