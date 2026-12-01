import logging

from pwdlib import PasswordHash
from pwdlib.exceptions import UnknownHashError


logger = logging.getLogger(__name__)


password_hasher = PasswordHash.recommended()

MAX_PASSWORD_LENGTH = 128


def validate_password_input(password: str) -> None:

    if not isinstance(password, str):
        raise ValueError("Password must be a string")

    if not password:
        raise ValueError("Password cannot be empty")

    if len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError("Password exceeds maximum allowed length")


def hash_password(password: str) -> str:

    validate_password_input(password)

    return password_hasher.hash(password)


def verify_password(password: str, stored_hash: str) -> bool:

    try:
        validate_password_input(password)

    except ValueError:
        return False

    try:
        return password_hasher.verify(password, stored_hash)

    except (UnknownHashError, ValueError):
        logger.warning("Invalid or unsupported stored password hash")

        return False


def verify_and_update_password(
    password: str, stored_hash: str
) -> tuple[bool, str | None]:

    try:
        validate_password_input(password)

    except ValueError:
        return False, None

    try:
        return password_hasher.verify_and_update(password, stored_hash)

    except (UnknownHashError, ValueError):
        logger.warning("Invalid or unsupported stored password hash")

        return False, None
