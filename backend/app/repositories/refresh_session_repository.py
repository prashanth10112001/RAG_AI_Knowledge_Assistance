from datetime import datetime
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models.refresh_session import RefreshSession


class RefreshSessionRepository:
    def __init__(self, session: Session):

        self.session = session

    def create(
        self,
        *,
        token_id: UUID,
        user_id: UUID,
        family_id: UUID,
        token_hash: str,
        created_at: datetime,
        expires_at: datetime,
    ) -> RefreshSession:

        refresh_session = RefreshSession(
            id=token_id,
            user_id=user_id,
            family_id=family_id,
            token_hash=token_hash,
            created_at=created_at,
            expires_at=expires_at,
        )

        self.session.add(refresh_session)

        self.session.flush()

        return refresh_session

    def get_by_id(self, token_id: UUID) -> RefreshSession | None:

        return self.session.get(RefreshSession, token_id)

    def get_by_id_for_update(self, token_id: UUID) -> RefreshSession | None:

        statement = (
            select(RefreshSession)
            .where(RefreshSession.id == token_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )

        return self.session.scalar(statement)

    def revoke(self, token_id: UUID, revoked_at: datetime) -> bool:

        statement = (
            update(RefreshSession)
            .where(RefreshSession.id == token_id, RefreshSession.revoked_at.is_(None))
            .values(revoked_at=revoked_at)
        )

        result = self.session.execute(statement)

        return result.rowcount == 1

    def set_replacement(self, token_id: UUID, replacement_id: UUID) -> bool:

        original = self.get_by_id_for_update(token_id)

        replacement = self.get_by_id(replacement_id)

        if original is None or replacement is None:
            return False

        if original.revoked_at is None:
            raise ValueError("Original token must be revoked")

        if original.replaced_by_id is not None:
            raise ValueError("Token already has a replacement")

        if original.id == replacement.id:
            raise ValueError("Token cannot replace itself")

        if (
            original.user_id != replacement.user_id
            or original.family_id != replacement.family_id
        ):
            raise ValueError(
                "Replacement must belong to the same user and token family"
            )

        original.replaced_by_id = replacement.id

        self.session.flush()

        return True

    def revoke_family(self, family_id: UUID, revoked_at: datetime) -> int:

        statement = (
            update(RefreshSession)
            .where(
                RefreshSession.family_id == family_id,
                RefreshSession.revoked_at.is_(None),
            )
            .values(revoked_at=revoked_at)
        )

        result = self.session.execute(statement)

        return result.rowcount

    def revoke_all_for_user(self, user_id: UUID, revoked_at: datetime) -> int:

        statement = (
            update(RefreshSession)
            .where(
                RefreshSession.user_id == user_id, RefreshSession.revoked_at.is_(None)
            )
            .values(revoked_at=revoked_at)
        )

        result = self.session.execute(statement)

        return result.rowcount
