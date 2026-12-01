import logging
import secrets

from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import UnauthorizedError

from app.models.refresh_session import RefreshSession

from app.repositories.user_repository import UserRepository

from app.repositories.refresh_session_repository import RefreshSessionRepository

from app.schemas.auth import TokenResponse

from app.security.tokens import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_token,
)


logger = logging.getLogger(__name__)


INVALID_REFRESH_MESSAGE = "Invalid or expired refresh token"


class RefreshSessionService:
    def __init__(self, session: Session):

        self.session = session

        self.users = UserRepository(session)

        self.repository = RefreshSessionRepository(session)

    def _create_token_pair(
        self, user_id: UUID, family_id: UUID
    ) -> tuple[TokenResponse, RefreshSession]:

        access_token = create_access_token(user_id)

        refresh_token = create_refresh_token(user_id)

        claims = decode_token(refresh_token, expected_type="refresh")

        refresh_session = self.repository.create(
            token_id=claims.jti,
            user_id=user_id,
            family_id=family_id,
            token_hash=hash_token(refresh_token),
            created_at=datetime.fromtimestamp(claims.iat, tz=timezone.utc),
            expires_at=datetime.fromtimestamp(claims.exp, tz=timezone.utc),
        )

        response = TokenResponse(
            access_token=access_token,
            refresh_token=refresh_token,
            expires_in=(settings.access_token_expire_minutes * 60),
        )

        return response, refresh_session

    def issue_tokens(self, user_id: UUID) -> TokenResponse:

        with self.session.begin():
            user = self.users.get_by_id_for_update(user_id)

            if user is None or not user.is_active:
                raise UnauthorizedError(INVALID_REFRESH_MESSAGE)

            response, _ = self._create_token_pair(user_id=user.id, family_id=uuid4())

        return response

    def rotate(self, refresh_token: str) -> TokenResponse:

        claims = decode_token(refresh_token, expected_type="refresh")

        token_hash = hash_token(refresh_token)

        response = None

        replayed_family_id = None

        with self.session.begin():
            user = self.users.get_by_id_for_update(claims.sub)

            if user is None or not user.is_active:
                raise UnauthorizedError(INVALID_REFRESH_MESSAGE)

            original = self.repository.get_by_id_for_update(claims.jti)

            if original is None:
                raise UnauthorizedError(INVALID_REFRESH_MESSAGE)

            if original.user_id != claims.sub:
                raise UnauthorizedError(INVALID_REFRESH_MESSAGE)

            if not secrets.compare_digest(original.token_hash, token_hash):
                raise UnauthorizedError(INVALID_REFRESH_MESSAGE)

            now = datetime.now(timezone.utc)

            if original.expires_at <= now or claims.exp <= now.timestamp():
                raise UnauthorizedError(INVALID_REFRESH_MESSAGE)

            if original.revoked_at is not None:
                self.repository.revoke_family(original.family_id, now)

                replayed_family_id = original.family_id

            else:
                revoked = self.repository.revoke(original.id, now)

                if not revoked:
                    raise RuntimeError("Refresh-session revocation failed")

                response, replacement = self._create_token_pair(
                    user_id=user.id, family_id=original.family_id
                )

                linked = self.repository.set_replacement(original.id, replacement.id)

                if not linked:
                    raise RuntimeError("Refresh-session replacement failed")

        # The transaction has committed here.

        if replayed_family_id is not None:
            logger.warning(
                "Refresh token reuse detected | user_id=%s | family_id=%s",
                claims.sub,
                replayed_family_id,
            )

            raise UnauthorizedError(INVALID_REFRESH_MESSAGE)

        if response is None:
            raise RuntimeError("Token rotation produced no response")

        return response

    def revoke_session(self, refresh_token: str) -> None:

        claims = decode_token(refresh_token, expected_type="refresh")

        token_hash = hash_token(refresh_token)

        with self.session.begin():
            user = self.users.get_by_id_for_update(claims.sub)

            if user is None:
                raise UnauthorizedError(INVALID_REFRESH_MESSAGE)

            record = self.repository.get_by_id_for_update(claims.jti)

            if record is None:
                raise UnauthorizedError(INVALID_REFRESH_MESSAGE)

            if record.user_id != claims.sub:
                raise UnauthorizedError(INVALID_REFRESH_MESSAGE)

            if not secrets.compare_digest(record.token_hash, token_hash):
                raise UnauthorizedError(INVALID_REFRESH_MESSAGE)

            now = datetime.now(timezone.utc)

            if record.expires_at <= now or claims.exp <= now.timestamp():
                raise UnauthorizedError(INVALID_REFRESH_MESSAGE)

            family_id = record.family_id

            affected = self.repository.revoke_family(family_id, now)

        logger.info(
            "Refresh session logout | user_id=%s | family_id=%s | revoked_tokens=%s",
            claims.sub,
            family_id,
            affected,
        )
