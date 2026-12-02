from collections.abc import Generator
from typing import Annotated

from fastapi import Depends

from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from sqlalchemy.orm import Session

from app.core.exceptions import UnauthorizedError

from app.db.session import SessionLocal

from app.models.user import User

from app.repositories.user_repository import UserRepository

from app.security.tokens import decode_token


def get_db() -> Generator[Session, None, None]:

    with SessionLocal() as session:
        yield session


DatabaseSession = Annotated[Session, Depends(get_db)]


def get_security_db() -> Generator[Session, None, None]:

    with SessionLocal() as session:
        yield session


SecurityDatabaseSession = Annotated[Session, Depends(get_security_db)]


bearer_scheme = HTTPBearer(
    scheme_name="BearerAuth", bearerFormat="JWT", auto_error=False
)


BearerCredentials = Annotated[
    HTTPAuthorizationCredentials | None, Depends(bearer_scheme)
]


def get_current_user(
    credentials: BearerCredentials, db: SecurityDatabaseSession
) -> User:

    if credentials is None:
        raise UnauthorizedError("Authentication required")

    if credentials.scheme.lower() != "bearer":
        raise UnauthorizedError("Invalid authentication scheme")

    claims = decode_token(credentials.credentials, expected_type="access")

    repository = UserRepository(db)

    user = repository.get_by_id(claims.sub)

    if user is None or not user.is_active:
        raise UnauthorizedError("Invalid or expired authentication")

    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
