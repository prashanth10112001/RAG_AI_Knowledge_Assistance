from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.core.normalization import normalize_email
from app.models.user import User


class UserRepository:
    def __init__(self, session: Session):

        self.session = session

    def get_by_id(self, user_id: UUID) -> User | None:

        return self.session.get(User, user_id)

    def get_by_id_for_update(self, user_id: UUID) -> User | None:

        statement = (
            select(User)
            .where(User.id == user_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )

        return self.session.scalar(statement)

    def get_by_email(self, email: str) -> User | None:

        normalized_email = normalize_email(email)

        statement = select(User).where(User.email == normalized_email)

        return self.session.scalar(statement)

    @staticmethod
    def validate_password_hash(password_hash: str) -> None:

        if not isinstance(password_hash, str) or not password_hash.strip():
            raise ValueError("Password hash cannot be empty")

    def create(self, *, email: str, password_hash: str, is_active: bool = True) -> User:

        normalized_email = normalize_email(email)

        self.validate_password_hash(password_hash)

        user = User(
            email=normalized_email, password_hash=password_hash, is_active=is_active
        )

        self.session.add(user)

        self.session.flush()

        return user

    def create_if_absent(
        self, *, email: str, password_hash: str, is_active: bool = True
    ) -> User | None:

        normalized_email = normalize_email(email)

        self.validate_password_hash(password_hash)

        statement = (
            insert(User)
            .values(
                email=normalized_email, password_hash=password_hash, is_active=is_active
            )
            .on_conflict_do_nothing(constraint="uq_users_email")
            .returning(User)
        )

        return self.session.scalar(statement)

    def update_password_hash(self, user_id: UUID, password_hash: str) -> bool:

        self.validate_password_hash(password_hash)

        user = self.get_by_id(user_id)

        if user is None:
            return False

        user.password_hash = password_hash

        self.session.flush()

        return True

    def set_active(self, user_id: UUID, is_active: bool) -> bool:

        user = self.get_by_id(user_id)

        if user is None:
            return False

        user.is_active = is_active

        self.session.flush()

        return True
