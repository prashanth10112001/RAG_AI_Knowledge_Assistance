import logging
import secrets

from uuid import UUID

from sqlalchemy.orm import Session

from app.core.config import settings

from app.core.exceptions import ConflictError, UnauthorizedError

from app.repositories.user_repository import UserRepository

from app.schemas.auth import (
    RegisterRequest,
    LoginRequest,
    UserResponse,
    TokenResponse,
    RefreshTokenRequest,
    LogoutRequest,
)

from app.security.password import (
    hash_password,
    verify_password,
    verify_and_update_password,
)

from app.security.tokens import create_access_token, create_refresh_token

from app.core.config import settings

from app.security.tokens import create_access_token, create_refresh_token

from app.services.refresh_session_service import RefreshSessionService

logger = logging.getLogger(__name__)


DUMMY_PASSWORD_HASH = hash_password(secrets.token_urlsafe(32))

INVALID_CREDENTIALS_MESSAGE = "Invalid email or password"


class AuthenticationService:
    def __init__(self, session: Session):

        self.session = session

        self.repository = UserRepository(session)

        self.refresh_sessions = RefreshSessionService(session)

    def register(self, request: RegisterRequest) -> UserResponse:

        password = request.password.get_secret_value()

        password_hash = hash_password(password)

        with self.session.begin():
            user = self.repository.create_if_absent(
                email=request.email, password_hash=password_hash
            )

            if user is None:
                raise ConflictError("Account already exists")

            response = UserResponse.model_validate(user)

        logger.info("User registered | user_id=%s", response.id)

        return response

    def authenticate(self, request: LoginRequest) -> UUID:

        password = request.password.get_secret_value()

        with self.session.begin():
            user = self.repository.get_by_email(request.email)

            if user is None:
                verify_password(password, DUMMY_PASSWORD_HASH)

                logger.debug("Authentication failed | reason=user_not_found")

                raise UnauthorizedError(INVALID_CREDENTIALS_MESSAGE)

            valid, updated_hash = verify_and_update_password(
                password, user.password_hash
            )

            if not valid or not user.is_active:
                logger.debug(
                    "Authentication failed | reason=invalid_credentials_or_inactive"
                )

                raise UnauthorizedError(INVALID_CREDENTIALS_MESSAGE)

            if updated_hash is not None:
                self.repository.update_password_hash(user.id, updated_hash)

            user_id = user.id

        return user_id

    def login(self, request: LoginRequest) -> TokenResponse:

        user_id = self.authenticate(request)

        response = self.refresh_sessions.issue_tokens(user_id)

        logger.info("User authenticated | user_id=%s", user_id)

        return response

    def refresh(self, request: RefreshTokenRequest) -> TokenResponse:

        refresh_token = request.refresh_token.get_secret_value()

        return self.refresh_sessions.rotate(refresh_token)

    def logout(self, request: LogoutRequest) -> None:

        refresh_token = request.refresh_token.get_secret_value()

        self.refresh_sessions.revoke_session(refresh_token)
