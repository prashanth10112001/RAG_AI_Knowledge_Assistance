from uuid import uuid4

import pytest

from app.core.roles import WorkspaceRole
from app.db.session import SessionLocal

from app.repositories.user_repository import UserRepository

from app.repositories.workspace_repository import WorkspaceRepository

from app.repositories.workspace_member_repository import WorkspaceMemberRepository


@pytest.fixture
def session():

    with SessionLocal() as db:
        try:
            yield db
        finally:
            db.rollback()


@pytest.fixture
def users(session):

    repository = UserRepository(session)

    return [
        repository.create(
            email=f"test-{uuid4().hex}@example.com",
            password_hash="placeholder-test-hash",
        )
        for _ in range(3)
    ]


@pytest.fixture
def workspaces(session):
    return WorkspaceRepository(session)


@pytest.fixture
def members(session):
    return WorkspaceMemberRepository(session)


@pytest.fixture
def workspace(workspaces, users):

    return workspaces.create(
        owner_id=users[0].id,
        name="Interview Preparation",
        description="Interview documents",
    )


def test_create_workspace(workspace, users):

    assert workspace.id is not None
    assert workspace.owner_id == users[0].id
    assert workspace.name == "Interview Preparation"
    assert workspace.description == "Interview documents"


def test_get_workspace(workspaces, workspace):

    result = workspaces.get_by_id(workspace.id)

    assert result is not None
    assert result.id == workspace.id


def test_get_workspace_for_update(workspaces, workspace):

    result = workspaces.get_by_id_for_update(workspace.id)

    assert result is not None
    assert result.id == workspace.id


def test_missing_workspace(workspaces):

    assert workspaces.get_by_id(uuid4()) is None


def test_workspace_name_normalization(workspaces, users):

    workspace = workspaces.create(owner_id=users[0].id, name="  Research  ")

    assert workspace.name == "Research"


@pytest.mark.parametrize("name", ["", "   ", "a" * 101])
def test_invalid_workspace_name(workspaces, users, name):

    with pytest.raises(ValueError):
        workspaces.create(owner_id=users[0].id, name=name)


def test_list_accessible_workspaces(workspaces, members, users, workspace):

    joined = workspaces.create(owner_id=users[1].id, name="Shared Research")

    unrelated = workspaces.create(owner_id=users[2].id, name="Private Research")

    members.add_if_absent(
        workspace_id=joined.id, user_id=users[0].id, role=WorkspaceRole.EDITOR
    )

    result = workspaces.list_for_user(users[0].id)

    ids = {item.id for item in result}

    assert ids == {workspace.id, joined.id}
    assert unrelated.id not in ids


def test_get_accessible_workspace(workspaces, members, users, workspace):

    members.add_if_absent(
        workspace_id=workspace.id, user_id=users[1].id, role=WorkspaceRole.VIEWER
    )

    assert workspaces.get_accessible_by_id(workspace.id, users[0].id) is not None

    assert workspaces.get_accessible_by_id(workspace.id, users[1].id) is not None

    assert workspaces.get_accessible_by_id(workspace.id, users[2].id) is None


def test_workspace_pagination(workspaces, users):

    for index in range(3):
        workspaces.create(owner_id=users[0].id, name=f"Workspace {index}")

    first = workspaces.list_for_user(users[0].id, limit=2)

    second = workspaces.list_for_user(users[0].id, limit=2, offset=2)

    assert len(first) == 2
    assert len(second) == 1

    assert not ({item.id for item in first} & {item.id for item in second})


def test_update_workspace(workspaces, workspace):

    updated = workspaces.update(
        workspace.id, name="Updated Workspace", description=None
    )

    assert updated is not None
    assert updated.name == "Updated Workspace"
    assert updated.description is None


def test_transfer_workspace_ownership(workspaces, members, users, workspace):

    assert workspaces.transfer_ownership(workspace.id, users[1].id)

    assert members.get_effective_role(workspace.id, users[1].id) == WorkspaceRole.OWNER

    assert members.get_effective_role(workspace.id, users[0].id) is None


def test_add_member(members, users, workspace):

    member = members.add_if_absent(
        workspace_id=workspace.id, user_id=users[1].id, role=WorkspaceRole.EDITOR
    )

    assert member is not None
    assert member.workspace_id == workspace.id
    assert member.user_id == users[1].id
    assert member.role == "editor"


def test_duplicate_membership(members, users, workspace):

    members.add_if_absent(
        workspace_id=workspace.id, user_id=users[1].id, role=WorkspaceRole.EDITOR
    )

    duplicate = members.add_if_absent(
        workspace_id=workspace.id, user_id=users[1].id, role=WorkspaceRole.VIEWER
    )

    assert duplicate is None

    existing = members.get(workspace.id, users[1].id)

    assert existing.role == "editor"


def test_owner_cannot_be_added_as_member(members, users, workspace):

    with pytest.raises(ValueError):
        members.add_if_absent(
            workspace_id=workspace.id, user_id=users[0].id, role=WorkspaceRole.ADMIN
        )


def test_owner_membership_role_rejected(members, users, workspace):

    with pytest.raises(ValueError):
        members.add_if_absent(
            workspace_id=workspace.id, user_id=users[1].id, role=WorkspaceRole.OWNER
        )


def test_list_workspace_members(members, users, workspace):

    members.add_if_absent(
        workspace_id=workspace.id, user_id=users[1].id, role=WorkspaceRole.EDITOR
    )

    members.add_if_absent(
        workspace_id=workspace.id, user_id=users[2].id, role=WorkspaceRole.VIEWER
    )

    result = members.list_by_workspace(workspace.id)

    assert len(result) == 2

    assert {item.user_id for item in result} == {users[1].id, users[2].id}


def test_update_member_role(members, users, workspace):

    members.add_if_absent(
        workspace_id=workspace.id, user_id=users[1].id, role=WorkspaceRole.VIEWER
    )

    assert members.update_role(workspace.id, users[1].id, WorkspaceRole.EDITOR)

    assert members.get_effective_role(workspace.id, users[1].id) == WorkspaceRole.EDITOR


def test_remove_member(members, users, workspace):

    members.add_if_absent(
        workspace_id=workspace.id, user_id=users[1].id, role=WorkspaceRole.VIEWER
    )

    assert members.remove(workspace.id, users[1].id)

    assert members.get(workspace.id, users[1].id) is None

    assert members.get_effective_role(workspace.id, users[1].id) is None


def test_effective_owner_role(members, users, workspace):

    assert members.get_effective_role(workspace.id, users[0].id) == WorkspaceRole.OWNER


@pytest.mark.parametrize(
    "role", [WorkspaceRole.ADMIN, WorkspaceRole.EDITOR, WorkspaceRole.VIEWER]
)
def test_effective_member_role(members, users, workspace, role):

    members.add_if_absent(workspace_id=workspace.id, user_id=users[1].id, role=role)

    assert members.get_effective_role(workspace.id, users[1].id) == role


def test_nonmember_has_no_role(members, users, workspace):

    assert members.get_effective_role(workspace.id, users[2].id) is None


def test_missing_workspace_has_no_role(members, users):

    assert members.get_effective_role(uuid4(), users[0].id) is None


def test_delete_workspace_cascades_memberships(
    workspaces, members, users, workspace, session
):

    workspace_id = workspace.id

    members.add_if_absent(
        workspace_id=workspace_id, user_id=users[1].id, role=WorkspaceRole.EDITOR
    )

    assert workspaces.delete(workspace_id)

    session.expire_all()

    assert workspaces.get_by_id(workspace_id) is None

    assert members.list_by_workspace(workspace_id) == []
