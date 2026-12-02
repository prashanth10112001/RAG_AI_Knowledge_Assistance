from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.core.roles import WorkspaceRole

from app.models.workspace import Workspace
from app.models.workspace_member import WorkspaceMember


class WorkspaceMemberRepository:
    def __init__(self, session: Session):
        self.session = session

    @staticmethod
    def validate_member_role(role: WorkspaceRole) -> WorkspaceRole:

        role = WorkspaceRole(role)

        if role == WorkspaceRole.OWNER:
            raise ValueError("Owner is not a membership role")

        return role

    def get(self, workspace_id: UUID, user_id: UUID) -> WorkspaceMember | None:

        return self.session.get(WorkspaceMember, (workspace_id, user_id))

    def add_if_absent(
        self, *, workspace_id: UUID, user_id: UUID, role: WorkspaceRole
    ) -> WorkspaceMember | None:

        role = self.validate_member_role(role)

        workspace = self.session.get(Workspace, workspace_id)

        if workspace is None:
            raise ValueError("Workspace does not exist")

        if workspace.owner_id == user_id:
            raise ValueError("Workspace owner does not require membership")

        statement = (
            insert(WorkspaceMember)
            .values(workspace_id=workspace_id, user_id=user_id, role=role.value)
            .on_conflict_do_nothing(
                index_elements=[WorkspaceMember.workspace_id, WorkspaceMember.user_id]
            )
            .returning(WorkspaceMember)
        )

        return self.session.scalar(statement)

    def list_by_workspace(
        self, workspace_id: UUID, *, limit: int = 100, offset: int = 0
    ) -> list[WorkspaceMember]:

        if not 1 <= limit <= 100:
            raise ValueError("Limit must be between 1 and 100")

        if offset < 0:
            raise ValueError("Offset cannot be negative")

        statement = (
            select(WorkspaceMember)
            .where(WorkspaceMember.workspace_id == workspace_id)
            .order_by(WorkspaceMember.created_at.asc(), WorkspaceMember.user_id.asc())
            .limit(limit)
            .offset(offset)
        )

        return list(self.session.scalars(statement).all())

    def update_role(
        self, workspace_id: UUID, user_id: UUID, role: WorkspaceRole
    ) -> bool:

        role = self.validate_member_role(role)

        member = self.get(workspace_id, user_id)

        if member is None:
            return False

        member.role = role.value

        self.session.flush()

        return True

    def remove(self, workspace_id: UUID, user_id: UUID) -> bool:

        member = self.get(workspace_id, user_id)

        if member is None:
            return False

        self.session.delete(member)
        self.session.flush()

        return True

    def get_effective_role(
        self, workspace_id: UUID, user_id: UUID
    ) -> WorkspaceRole | None:

        statement = (
            select(Workspace.owner_id, WorkspaceMember.role)
            .outerjoin(
                WorkspaceMember,
                (WorkspaceMember.workspace_id == Workspace.id)
                & (WorkspaceMember.user_id == user_id),
            )
            .where(Workspace.id == workspace_id)
        )

        result = self.session.execute(statement).one_or_none()

        if result is None:
            return None

        owner_id, member_role = result

        if owner_id == user_id:
            return WorkspaceRole.OWNER

        if member_role is None:
            return None

        return WorkspaceRole(member_role)
