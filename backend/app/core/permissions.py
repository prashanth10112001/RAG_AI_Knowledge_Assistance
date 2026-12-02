from enum import StrEnum

from app.core.roles import WorkspaceRole
from app.core.exceptions import ForbiddenError


class WorkspacePermission(StrEnum):
    VIEW_WORKSPACE = "view_workspace"

    UPDATE_WORKSPACE = "update_workspace"

    DELETE_WORKSPACE = "delete_workspace"

    TRANSFER_OWNERSHIP = "transfer_ownership"

    VIEW_MEMBERS = "view_members"

    MANAGE_MEMBERS = "manage_members"

    VIEW_DOCUMENTS = "view_documents"

    UPLOAD_DOCUMENTS = "upload_documents"

    DELETE_DOCUMENTS = "delete_documents"

    ASK_QUESTIONS = "ask_questions"

    CREATE_CHAT = "create_chat"

    DELETE_OWN_CHAT = "delete_own_chat"


VIEWER_PERMISSIONS = frozenset(
    {
        WorkspacePermission.VIEW_WORKSPACE,
        WorkspacePermission.VIEW_DOCUMENTS,
        WorkspacePermission.ASK_QUESTIONS,
        WorkspacePermission.CREATE_CHAT,
        WorkspacePermission.DELETE_OWN_CHAT,
    }
)


EDITOR_PERMISSIONS = VIEWER_PERMISSIONS | frozenset(
    {WorkspacePermission.UPLOAD_DOCUMENTS, WorkspacePermission.DELETE_DOCUMENTS}
)


ADMIN_PERMISSIONS = EDITOR_PERMISSIONS | frozenset(
    {
        WorkspacePermission.UPDATE_WORKSPACE,
        WorkspacePermission.VIEW_MEMBERS,
        WorkspacePermission.MANAGE_MEMBERS,
    }
)


OWNER_PERMISSIONS = ADMIN_PERMISSIONS | frozenset(
    {WorkspacePermission.DELETE_WORKSPACE, WorkspacePermission.TRANSFER_OWNERSHIP}
)


ROLE_PERMISSIONS = {
    WorkspaceRole.VIEWER: VIEWER_PERMISSIONS,
    WorkspaceRole.EDITOR: EDITOR_PERMISSIONS,
    WorkspaceRole.ADMIN: ADMIN_PERMISSIONS,
    WorkspaceRole.OWNER: OWNER_PERMISSIONS,
}


def has_permission(role: WorkspaceRole | None, permission: WorkspacePermission) -> bool:

    return permission in ROLE_PERMISSIONS.get(role, frozenset())


def require_permission(
    role: WorkspaceRole | None, permission: WorkspacePermission
) -> None:

    if not has_permission(role, permission):
        raise ForbiddenError("Insufficient workspace permissions")


def can_manage_member(
    actor_role: WorkspaceRole | None, target_role: WorkspaceRole
) -> bool:

    if actor_role == WorkspaceRole.OWNER:
        return target_role in (
            WorkspaceRole.ADMIN,
            WorkspaceRole.EDITOR,
            WorkspaceRole.VIEWER,
        )

    if actor_role == WorkspaceRole.ADMIN:
        return target_role in (WorkspaceRole.EDITOR, WorkspaceRole.VIEWER)

    return False


def require_member_management(
    actor_role: WorkspaceRole | None, target_role: WorkspaceRole
) -> None:

    if not can_manage_member(actor_role, target_role):
        raise ForbiddenError("Insufficient member management permissions")
