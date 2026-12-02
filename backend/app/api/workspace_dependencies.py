from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

from fastapi import Depends

from app.api.dependencies import CurrentUser, SecurityDatabaseSession

from app.core.exceptions import NotFoundError

from app.core.roles import WorkspaceRole

from app.core.permissions import WorkspacePermission, require_permission

from app.repositories.workspace_member_repository import WorkspaceMemberRepository


@dataclass(frozen=True, slots=True)
class WorkspaceContext:
    workspace_id: UUID

    user_id: UUID

    role: WorkspaceRole


def get_current_workspace(
    workspace_id: UUID, current_user: CurrentUser, db: SecurityDatabaseSession
) -> WorkspaceContext:

    repository = WorkspaceMemberRepository(db)

    role = repository.get_effective_role(workspace_id, current_user.id)

    if role is None:
        raise NotFoundError("Workspace not found")

    require_permission(role, WorkspacePermission.VIEW_WORKSPACE)

    return WorkspaceContext(
        workspace_id=workspace_id, user_id=current_user.id, role=role
    )


CurrentWorkspace = Annotated[WorkspaceContext, Depends(get_current_workspace)]


def require_workspace_permission(permission: WorkspacePermission):

    def dependency(workspace: CurrentWorkspace) -> WorkspaceContext:

        require_permission(workspace.role, permission)

        return workspace

    return dependency
