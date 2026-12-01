from datetime import datetime, timedelta, timezone
from uuid import uuid4

import jwt
import pytest

from app.core.config import settings
from app.core.exceptions import UnauthorizedError

from app.security.tokens import (
    _create_token,
    create_access_token,
    create_refresh_token,
    decode_token,
)


@pytest.fixture
def user_id():

    return uuid4()


def test_access_token(user_id):

    token = create_access_token(user_id)

    claims = decode_token(token, "access")

    assert claims.sub == user_id

    assert claims.type == "access"

    assert claims.iss == settings.jwt_issuer

    assert claims.aud == settings.jwt_audience

    assert claims.exp - claims.iat == (settings.access_token_expire_minutes * 60)


def test_refresh_token(user_id):

    token = create_refresh_token(user_id)

    claims = decode_token(token, "refresh")

    assert claims.sub == user_id

    assert claims.type == "refresh"

    assert claims.exp - claims.iat == (settings.refresh_token_expire_days * 86400)


def test_unique_token_identifiers(user_id):

    first = decode_token(create_access_token(user_id), "access")

    second = decode_token(create_access_token(user_id), "access")

    assert first.jti != second.jti


@pytest.mark.parametrize(
    "actual_type, expected_type", [("access", "refresh"), ("refresh", "access")]
)
def test_wrong_token_type(user_id, actual_type, expected_type):

    token = _create_token(
        user_id=user_id, token_type=actual_type, expires_delta=timedelta(minutes=5)
    )

    with pytest.raises(UnauthorizedError):
        decode_token(token, expected_type)


def test_expired_token(user_id):

    token = _create_token(
        user_id=user_id, token_type="access", expires_delta=timedelta(seconds=-60)
    )

    with pytest.raises(UnauthorizedError):
        decode_token(token, "access")


def test_invalid_signature(user_id):

    claims = decode_token(create_access_token(user_id), "access")

    token = jwt.encode(
        claims.model_dump(mode="json"), "incorrect-test-secret-" * 3, algorithm="HS256"
    )

    with pytest.raises(UnauthorizedError):
        decode_token(token, "access")


def test_tampered_token(user_id):

    token = create_access_token(user_id)

    header, payload, signature = token.split(".")

    first_character = "A" if signature[0] != "A" else "B"

    modified_signature = first_character + signature[1:]

    tampered = f"{header}.{payload}.{modified_signature}"

    with pytest.raises(UnauthorizedError):
        decode_token(tampered, "access")


@pytest.mark.parametrize("token", ["", "invalid-token", "a.b.c"])
def test_malformed_token(token):

    with pytest.raises(UnauthorizedError):
        decode_token(token, "access")


@pytest.mark.parametrize(
    "claim, invalid_value",
    [
        ("iss", "incorrect-issuer"),
        ("aud", "incorrect-audience"),
        ("sub", "invalid-uuid"),
        ("jti", "invalid-uuid"),
        ("type", "unknown"),
    ],
)
def test_invalid_claim(user_id, claim, invalid_value):

    claims = decode_token(create_access_token(user_id), "access")

    payload = claims.model_dump(mode="json")

    payload[claim] = invalid_value

    token = jwt.encode(
        payload,
        settings.jwt_secret_key.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )

    with pytest.raises(UnauthorizedError):
        decode_token(token, "access")


@pytest.mark.parametrize(
    "missing_claim", ["sub", "type", "iss", "aud", "iat", "nbf", "exp", "jti"]
)
def test_missing_required_claim(user_id, missing_claim):

    claims = decode_token(create_access_token(user_id), "access")

    payload = claims.model_dump(mode="json")

    del payload[missing_claim]

    token = jwt.encode(
        payload,
        settings.jwt_secret_key.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )

    with pytest.raises(UnauthorizedError):
        decode_token(token, "access")


def test_token_not_yet_valid(user_id):

    claims = decode_token(create_access_token(user_id), "access")

    payload = claims.model_dump(mode="json")

    future = datetime.now(timezone.utc) + timedelta(hours=1)

    payload["nbf"] = int(future.timestamp())

    payload["exp"] = int((future + timedelta(minutes=15)).timestamp())

    token = jwt.encode(
        payload,
        settings.jwt_secret_key.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )

    with pytest.raises(UnauthorizedError):
        decode_token(token, "access")


def test_unsigned_token_rejected(user_id):

    claims = decode_token(create_access_token(user_id), "access")

    token = jwt.encode(claims.model_dump(mode="json"), key="", algorithm="none")

    with pytest.raises(UnauthorizedError):
        decode_token(token, "access")


def test_unapproved_algorithm(user_id):

    claims = decode_token(create_access_token(user_id), "access")

    token = jwt.encode(
        claims.model_dump(mode="json"),
        settings.jwt_secret_key.get_secret_value(),
        algorithm="HS384",
    )

    with pytest.raises(UnauthorizedError):
        decode_token(token, "access")
