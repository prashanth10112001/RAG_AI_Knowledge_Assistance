import logging

from datetime import datetime, timedelta, timezone
from typing import Literal
from uuid import UUID, uuid4

import jwt

from jwt.exceptions import InvalidTokenError
from pydantic import BaseModel, ValidationError

from app.core.config import settings
from app.core.exceptions import UnauthorizedError

import hashlib


logger = logging.getLogger(__name__)


TokenType = Literal["access", "refresh"]


class TokenClaims(BaseModel):
    sub: UUID

    type: TokenType

    iss: str

    aud: str

    iat: int

    nbf: int

    exp: int

    jti: UUID


def _create_token(
    user_id: UUID, token_type: TokenType, expires_delta: timedelta
) -> str:

    now = datetime.now(timezone.utc)

    claims = TokenClaims(
        sub=user_id,
        type=token_type,
        iss=settings.jwt_issuer,
        aud=settings.jwt_audience,
        iat=int(now.timestamp()),
        nbf=int(now.timestamp()),
        exp=int((now + expires_delta).timestamp()),
        jti=uuid4(),
    )

    return jwt.encode(
        claims.model_dump(mode="json"),
        settings.jwt_secret_key.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )


def create_access_token(user_id: UUID) -> str:

    return _create_token(
        user_id=user_id,
        token_type="access",
        expires_delta=timedelta(minutes=settings.access_token_expire_minutes),
    )


def create_refresh_token(user_id: UUID) -> str:

    return _create_token(
        user_id=user_id,
        token_type="refresh",
        expires_delta=timedelta(days=settings.refresh_token_expire_days),
    )


def decode_token(token: str, expected_type: TokenType) -> TokenClaims:

    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
            options={
                "require": ["sub", "type", "iss", "aud", "iat", "nbf", "exp", "jti"],
                "strict_aud": True,
            },
        )

        claims = TokenClaims.model_validate(payload)

        if claims.type != expected_type:
            raise InvalidTokenError("Unexpected token type")

        if not (claims.iat <= claims.nbf < claims.exp):
            raise InvalidTokenError("Invalid token timestamps")

        return claims

    except (InvalidTokenError, ValidationError, ValueError, TypeError) as error:
        logger.debug("Token validation failed: %s", type(error).__name__)

        raise UnauthorizedError("Invalid or expired token") from None


def hash_token(token: str) -> str:

    return hashlib.sha256(token.encode("utf-8")).hexdigest()
