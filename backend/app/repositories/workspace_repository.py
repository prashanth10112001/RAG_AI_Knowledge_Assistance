from uuid import UUID

from sqlalchemy import select, or_
from sqlalchemy.orm import Session

from app.models.workspace import Workspace
from app.models.workspace_member import WorkspaceMember


class WorkspaceRepository:
    def __init__(self, session: Session):
        self.session = session

    def create(
        self, *, owner_id: UUID, name: str, description: str | None = None
    ) -> Workspace:

        name = name.strip()

        if not name or len(name) > 100:
            raise ValueError("Invalid workspace name")

        workspace = Workspace(owner_id=owner_id, name=name, description=description)

        self.session.add(workspace)
        self.session.flush()

        return workspace

    def get_by_id(self, workspace_id: UUID) -> Workspace | None:

        return self.session.get(Workspace, workspace_id)

    def get_by_id_for_update(self, workspace_id: UUID) -> Workspace | None:

        statement = (
            select(Workspace)
            .where(Workspace.id == workspace_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )

        return self.session.scalar(statement)

    def _accessible_condition(self, user_id: UUID):

        membership_exists = (
            select(WorkspaceMember.workspace_id)
            .where(
                WorkspaceMember.workspace_id == Workspace.id,
                WorkspaceMember.user_id == user_id,
            )
            .exists()
        )

        return or_(Workspace.owner_id == user_id, membership_exists)

    def get_accessible_by_id(
        self, workspace_id: UUID, user_id: UUID
    ) -> Workspace | None:

        statement = select(Workspace).where(
            Workspace.id == workspace_id, self._accessible_condition(user_id)
        )

        return self.session.scalar(statement)

    def list_for_user(
        self, user_id: UUID, *, limit: int = 100, offset: int = 0
    ) -> list[Workspace]:

        if not 1 <= limit <= 100:
            raise ValueError("Limit must be between 1 and 100")

        if offset < 0:
            raise ValueError("Offset cannot be negative")

        statement = (
            select(Workspace)
            .where(self._accessible_condition(user_id))
            .order_by(Workspace.created_at.desc(), Workspace.id.desc())
            .limit(limit)
            .offset(offset)
        )

        return list(self.session.scalars(statement).all())

    def update(
        self, workspace_id: UUID, *, name: str, description: str | None
    ) -> Workspace | None:

        workspace = self.get_by_id(workspace_id)

        if workspace is None:
            return None

        name = name.strip()

        if not name or len(name) > 100:
            raise ValueError("Invalid workspace name")

        workspace.name = name
        workspace.description = description

        self.session.flush()

        return workspace

    def transfer_ownership(self, workspace_id: UUID, new_owner_id: UUID) -> bool:

        workspace = self.get_by_id(workspace_id)

        if workspace is None:
            return False

        workspace.owner_id = new_owner_id

        self.session.flush()

        return True

    def delete(self, workspace_id: UUID) -> bool:

        workspace = self.get_by_id(workspace_id)

        if workspace is None:
            return False

        self.session.delete(workspace)
        self.session.flush()

        return True
