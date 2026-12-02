import pytest

from app.core.roles import WorkspaceRole

from app.core.exceptions import ForbiddenError

from app.core.permissions import (
    WorkspacePermission,
    ROLE_PERMISSIONS,
    has_permission,
    require_permission,
    can_manage_member,
    require_member_management,
)


@pytest.mark.parametrize(
    "role, expected_count",
    [
        (WorkspaceRole.VIEWER, 5),
        (WorkspaceRole.EDITOR, 7),
        (WorkspaceRole.ADMIN, 10),
        (WorkspaceRole.OWNER, 12),
    ],
)
def test_role_permission_count(role, expected_count):

    assert len(ROLE_PERMISSIONS[role]) == expected_count


def test_permission_inheritance():

    assert (
        ROLE_PERMISSIONS[WorkspaceRole.VIEWER]
        < ROLE_PERMISSIONS[WorkspaceRole.EDITOR]
        < ROLE_PERMISSIONS[WorkspaceRole.ADMIN]
        < ROLE_PERMISSIONS[WorkspaceRole.OWNER]
    )


@pytest.mark.parametrize("role", list(WorkspaceRole))
def test_all_roles_can_ask_questions(role):

    assert has_permission(role, WorkspacePermission.ASK_QUESTIONS)


@pytest.mark.parametrize(
    "role, allowed",
    [
        (WorkspaceRole.VIEWER, False),
        (WorkspaceRole.EDITOR, True),
        (WorkspaceRole.ADMIN, True),
        (WorkspaceRole.OWNER, True),
    ],
)
def test_document_upload_permission(role, allowed):

    assert has_permission(role, WorkspacePermission.UPLOAD_DOCUMENTS) is allowed


@pytest.mark.parametrize(
    "role", [WorkspaceRole.VIEWER, WorkspaceRole.EDITOR, WorkspaceRole.ADMIN]
)
def test_only_owner_can_delete_workspace(role):

    assert not has_permission(role, WorkspacePermission.DELETE_WORKSPACE)


def test_owner_has_all_permissions():

    assert ROLE_PERMISSIONS[WorkspaceRole.OWNER] == frozenset(WorkspacePermission)


def test_missing_role_denied():

    assert not has_permission(None, WorkspacePermission.VIEW_WORKSPACE)


def test_require_permission_allowed():

    require_permission(WorkspaceRole.EDITOR, WorkspacePermission.UPLOAD_DOCUMENTS)


def test_require_permission_denied():

    with pytest.raises(ForbiddenError, match="Insufficient workspace permissions"):
        require_permission(WorkspaceRole.VIEWER, WorkspacePermission.UPLOAD_DOCUMENTS)


@pytest.mark.parametrize(
    "actor, target, allowed",
    [
        ("owner", "owner", False),
        ("owner", "admin", True),
        ("owner", "editor", True),
        ("owner", "viewer", True),
        ("admin", "owner", False),
        ("admin", "admin", False),
        ("admin", "editor", True),
        ("admin", "viewer", True),
        ("editor", "owner", False),
        ("editor", "admin", False),
        ("editor", "editor", False),
        ("editor", "viewer", False),
        ("viewer", "owner", False),
        ("viewer", "admin", False),
        ("viewer", "editor", False),
        ("viewer", "viewer", False),
    ],
)
def test_member_management_matrix(actor, target, allowed):

    assert can_manage_member(WorkspaceRole(actor), WorkspaceRole(target)) is allowed


def test_nonmember_cannot_manage_members():

    assert not can_manage_member(None, WorkspaceRole.VIEWER)


def test_require_member_management_allowed():

    require_member_management(WorkspaceRole.ADMIN, WorkspaceRole.EDITOR)


def test_require_member_management_denied():

    with pytest.raises(ForbiddenError):
        require_member_management(WorkspaceRole.ADMIN, WorkspaceRole.ADMIN)


def test_admin_cannot_promote_viewer_to_admin():

    require_member_management(WorkspaceRole.ADMIN, WorkspaceRole.VIEWER)

    with pytest.raises(ForbiddenError):
        require_member_management(WorkspaceRole.ADMIN, WorkspaceRole.ADMIN)
