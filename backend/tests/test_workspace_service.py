from uuid import uuid4

import pytest

from sqlalchemy.orm import Session

from app.core.roles import WorkspaceRole

from app.core.exceptions import ForbiddenError, NotFoundError, UnauthorizedError

from app.db.session import engine

from app.repositories.user_repository import UserRepository

from app.repositories.workspace_member_repository import WorkspaceMemberRepository

from app.schemas.workspace import WorkspaceCreateRequest, WorkspaceUpdateRequest

from app.services.workspace_service import WorkspaceService

from unittest.mock import patch

from app.core.exceptions import ConflictError, BadRequestError

from app.schemas.workspace import (
    WorkspaceMemberAddRequest,
    WorkspaceMemberUpdateRequest,
    WorkspaceOwnershipTransferRequest,
)


@pytest.fixture
def session():

    with engine.connect() as connection:
        transaction = connection.begin()

        try:
            with Session(
                bind=connection,
                expire_on_commit=False,
                join_transaction_mode="create_savepoint",
            ) as db:
                yield db

        finally:
            transaction.rollback()


@pytest.fixture
def users(session):

    with session.begin():
        repository = UserRepository(session)

        return [
            repository.create(
                email=f"test-{uuid4().hex}@example.com",
                password_hash="placeholder-test-hash",
            ).id
            for _ in range(5)
        ]


@pytest.fixture
def service(session):

    return WorkspaceService(session)


@pytest.fixture
def workspace(service, users):

    return service.create(
        users[0],
        WorkspaceCreateRequest(name="Research", description="Research documents"),
    )


@pytest.fixture
def shared_workspace(session, workspace, users):

    with session.begin():
        repository = WorkspaceMemberRepository(session)

        for user_id, role in zip(
            users[1:4],
            [WorkspaceRole.ADMIN, WorkspaceRole.EDITOR, WorkspaceRole.VIEWER],
        ):
            repository.add_if_absent(
                workspace_id=workspace.id, user_id=user_id, role=role
            )

    return workspace


def test_create_workspace(service, users):

    response = service.create(
        users[0], WorkspaceCreateRequest(name="Interview Preparation")
    )

    assert response.id is not None

    assert response.owner_id == users[0]

    assert response.role == WorkspaceRole.OWNER

    assert response.name == "Interview Preparation"


def test_create_workspace_unknown_user(service):

    with pytest.raises(UnauthorizedError):
        service.create(uuid4(), WorkspaceCreateRequest(name="Unauthorized Workspace"))


def test_inactive_user_cannot_create(service, session, users):

    with session.begin():
        UserRepository(session).set_active(users[0], False)

    with pytest.raises(UnauthorizedError):
        service.create(users[0], WorkspaceCreateRequest(name="Research"))


def test_list_owned_and_joined_workspaces(service, users, shared_workspace):

    owned = service.create(users[1], WorkspaceCreateRequest(name="Personal Workspace"))

    service.create(users[4], WorkspaceCreateRequest(name="Private Workspace"))

    response = service.list_workspaces(users[1])

    roles = {item.id: item.role for item in response.items}

    assert roles == {
        owned.id: WorkspaceRole.OWNER,
        shared_workspace.id: WorkspaceRole.ADMIN,
    }


def test_empty_workspace_list(service, users):

    response = service.list_workspaces(users[0])

    assert response.items == []


@pytest.mark.parametrize(
    "user_index, expected_role",
    [
        (0, WorkspaceRole.OWNER),
        (1, WorkspaceRole.ADMIN),
        (2, WorkspaceRole.EDITOR),
        (3, WorkspaceRole.VIEWER),
    ],
)
def test_authorized_workspace_access(
    service, users, shared_workspace, user_index, expected_role
):

    response = service.get_workspace(shared_workspace.id, users[user_index])

    assert response.id == shared_workspace.id

    assert response.role == expected_role


def test_nonmember_workspace_access(service, users, shared_workspace):

    with pytest.raises(NotFoundError, match="Workspace not found"):
        service.get_workspace(shared_workspace.id, users[4])


def test_missing_workspace(service, users):

    with pytest.raises(NotFoundError, match="Workspace not found"):
        service.get_workspace(uuid4(), users[0])


@pytest.mark.parametrize("user_index", [0, 1])
def test_authorized_workspace_update(service, users, shared_workspace, user_index):

    response = service.update(
        shared_workspace.id,
        users[user_index],
        WorkspaceUpdateRequest(name="Updated Research", description=None),
    )

    assert response.name == "Updated Research"

    assert response.description is None


@pytest.mark.parametrize("user_index", [2, 3])
def test_insufficient_update_permission(service, users, shared_workspace, user_index):

    with pytest.raises(ForbiddenError):
        service.update(
            shared_workspace.id,
            users[user_index],
            WorkspaceUpdateRequest(name="Unauthorized Update"),
        )

    unchanged = service.get_workspace(shared_workspace.id, users[0])

    assert unchanged.name == "Research"


def test_nonmember_cannot_update(service, users, shared_workspace):

    with pytest.raises(NotFoundError):
        service.update(
            shared_workspace.id,
            users[4],
            WorkspaceUpdateRequest(name="Unauthorized Update"),
        )


def test_owner_can_delete_workspace(service, users, shared_workspace):

    service.delete(shared_workspace.id, users[0])

    with pytest.raises(NotFoundError):
        service.get_workspace(shared_workspace.id, users[0])


@pytest.mark.parametrize("user_index", [1, 2, 3])
def test_members_cannot_delete_workspace(service, users, shared_workspace, user_index):

    with pytest.raises(ForbiddenError):
        service.delete(shared_workspace.id, users[user_index])

    response = service.get_workspace(shared_workspace.id, users[0])

    assert response.id == shared_workspace.id


def test_nonmember_cannot_delete(service, users, shared_workspace):

    with pytest.raises(NotFoundError):
        service.delete(shared_workspace.id, users[4])


def test_removed_member_loses_access(service, session, users, shared_workspace):

    response = service.get_workspace(shared_workspace.id, users[2])

    assert response.role == WorkspaceRole.EDITOR

    with session.begin():
        WorkspaceMemberRepository(session).remove(shared_workspace.id, users[2])

    with pytest.raises(NotFoundError):
        service.get_workspace(shared_workspace.id, users[2])


def test_workspace_pagination(service, users):

    for index in range(3):
        service.create(users[0], WorkspaceCreateRequest(name=f"Workspace {index}"))

    first = service.list_workspaces(users[0], limit=2, offset=0)

    second = service.list_workspaces(users[0], limit=2, offset=2)

    assert len(first.items) == 2

    assert len(second.items) == 1

    assert not ({item.id for item in first.items} & {item.id for item in second.items})


def get_user_email(session, user_id):

    with session.begin():
        user = UserRepository(session).get_by_id(user_id)

        return user.email


def test_list_members_includes_owner(service, users, shared_workspace):

    response = service.list_members(shared_workspace.id, users[0])

    assert len(response.items) == 4

    assert response.items[0].role == WorkspaceRole.OWNER

    assert {member.user_id: member.role for member in response.items} == {
        users[0]: WorkspaceRole.OWNER,
        users[1]: WorkspaceRole.ADMIN,
        users[2]: WorkspaceRole.EDITOR,
        users[3]: WorkspaceRole.VIEWER,
    }


def test_member_list_pagination(service, users, shared_workspace):

    first = service.list_members(shared_workspace.id, users[0], limit=2)

    second = service.list_members(shared_workspace.id, users[0], limit=2, offset=2)

    assert len(first.items) == 2
    assert len(second.items) == 2

    assert not (
        {item.user_id for item in first.items} & {item.user_id for item in second.items}
    )


@pytest.mark.parametrize("actor_index", [2, 3])
def test_member_list_permission_denied(service, users, shared_workspace, actor_index):

    with pytest.raises(ForbiddenError):
        service.list_members(shared_workspace.id, users[actor_index])


def test_outsider_cannot_list_members(service, users, shared_workspace):

    with pytest.raises(NotFoundError):
        service.list_members(shared_workspace.id, users[4])


@pytest.mark.parametrize(
    "actor_index, role", [(0, "admin"), (1, "editor"), (1, "viewer")]
)
def test_add_authorized_member(
    service, session, users, shared_workspace, actor_index, role
):

    email = get_user_email(session, users[4])

    response = service.add_member(
        shared_workspace.id,
        users[actor_index],
        WorkspaceMemberAddRequest(email=email, role=role),
    )

    assert response.user_id == users[4]

    assert response.role == WorkspaceRole(role)

    workspace_response = service.get_workspace(shared_workspace.id, users[4])

    assert workspace_response.role == WorkspaceRole(role)


def test_admin_cannot_add_admin(service, session, users, shared_workspace):

    email = get_user_email(session, users[4])

    with pytest.raises(ForbiddenError):
        service.add_member(
            shared_workspace.id,
            users[1],
            WorkspaceMemberAddRequest(email=email, role="admin"),
        )


def test_duplicate_member_rejected(service, session, users, shared_workspace):

    email = get_user_email(session, users[2])

    with pytest.raises(ConflictError):
        service.add_member(
            shared_workspace.id,
            users[0],
            WorkspaceMemberAddRequest(email=email, role="viewer"),
        )


def test_cannot_add_owner_as_member(service, session, users, shared_workspace):

    email = get_user_email(session, users[0])

    with pytest.raises(ConflictError):
        service.add_member(
            shared_workspace.id,
            users[0],
            WorkspaceMemberAddRequest(email=email, role="admin"),
        )


def test_unknown_member_email(service, users, shared_workspace):

    with pytest.raises(NotFoundError):
        service.add_member(
            shared_workspace.id,
            users[0],
            WorkspaceMemberAddRequest(
                email=f"missing-{uuid4().hex}@example.com", role="viewer"
            ),
        )


def test_cannot_add_inactive_user(service, session, users, shared_workspace):

    email = get_user_email(session, users[4])

    with session.begin():
        UserRepository(session).set_active(users[4], False)

    with pytest.raises(NotFoundError):
        service.add_member(
            shared_workspace.id,
            users[0],
            WorkspaceMemberAddRequest(email=email, role="viewer"),
        )


def test_admin_can_update_viewer_role(service, users, shared_workspace):

    response = service.update_member_role(
        shared_workspace.id,
        users[1],
        users[3],
        WorkspaceMemberUpdateRequest(role="editor"),
    )

    assert response.role == WorkspaceRole.EDITOR


def test_admin_cannot_promote_to_admin(service, users, shared_workspace):

    with pytest.raises(ForbiddenError):
        service.update_member_role(
            shared_workspace.id,
            users[1],
            users[3],
            WorkspaceMemberUpdateRequest(role="admin"),
        )


def test_admin_cannot_modify_admin(service, users, shared_workspace):

    with pytest.raises(ForbiddenError):
        service.update_member_role(
            shared_workspace.id,
            users[1],
            users[1],
            WorkspaceMemberUpdateRequest(role="viewer"),
        )


def test_owner_role_cannot_be_modified(service, users, shared_workspace):

    with pytest.raises(ForbiddenError):
        service.update_member_role(
            shared_workspace.id,
            users[0],
            users[0],
            WorkspaceMemberUpdateRequest(role="viewer"),
        )


def test_remove_member_revokes_access(service, users, shared_workspace):

    service.remove_member(shared_workspace.id, users[1], users[2])

    with pytest.raises(NotFoundError):
        service.get_workspace(shared_workspace.id, users[2])


def test_admin_cannot_remove_admin(service, users, shared_workspace):

    with pytest.raises(ForbiddenError):
        service.remove_member(shared_workspace.id, users[1], users[1])


def test_owner_cannot_be_removed(service, users, shared_workspace):

    with pytest.raises(ForbiddenError):
        service.remove_member(shared_workspace.id, users[0], users[0])


def test_transfer_ownership(service, session, users, shared_workspace):

    response = service.transfer_ownership(
        shared_workspace.id,
        users[0],
        WorkspaceOwnershipTransferRequest(new_owner_id=users[2]),
    )

    assert response.owner_id == users[2]

    assert response.role == WorkspaceRole.ADMIN

    new_owner = service.get_workspace(shared_workspace.id, users[2])

    assert new_owner.role == WorkspaceRole.OWNER

    old_owner = service.get_workspace(shared_workspace.id, users[0])

    assert old_owner.role == WorkspaceRole.ADMIN

    with session.begin():
        repository = WorkspaceMemberRepository(session)

        assert repository.get(shared_workspace.id, users[2]) is None


def test_nonowner_cannot_transfer_ownership(service, users, shared_workspace):

    with pytest.raises(ForbiddenError):
        service.transfer_ownership(
            shared_workspace.id,
            users[1],
            WorkspaceOwnershipTransferRequest(new_owner_id=users[2]),
        )


def test_cannot_transfer_to_nonmember(service, users, shared_workspace):

    with pytest.raises(NotFoundError):
        service.transfer_ownership(
            shared_workspace.id,
            users[0],
            WorkspaceOwnershipTransferRequest(new_owner_id=users[4]),
        )


def test_cannot_transfer_to_inactive_member(service, session, users, shared_workspace):

    with session.begin():
        UserRepository(session).set_active(users[2], False)

    with pytest.raises(BadRequestError):
        service.transfer_ownership(
            shared_workspace.id,
            users[0],
            WorkspaceOwnershipTransferRequest(new_owner_id=users[2]),
        )


def test_cannot_transfer_ownership_to_self(service, users, shared_workspace):

    with pytest.raises(BadRequestError):
        service.transfer_ownership(
            shared_workspace.id,
            users[0],
            WorkspaceOwnershipTransferRequest(new_owner_id=users[0]),
        )


def test_ownership_transfer_rolls_back(service, users, shared_workspace):

    with patch.object(
        service.members,
        "add_if_absent",
        side_effect=RuntimeError("Simulated transfer failure"),
    ):
        with pytest.raises(RuntimeError, match="Simulated transfer failure"):
            service.transfer_ownership(
                shared_workspace.id,
                users[0],
                WorkspaceOwnershipTransferRequest(new_owner_id=users[2]),
            )

    original_owner = service.get_workspace(shared_workspace.id, users[0])

    original_member = service.get_workspace(shared_workspace.id, users[2])

    assert original_owner.role == WorkspaceRole.OWNER

    assert original_owner.owner_id == users[0]

    assert original_member.role == WorkspaceRole.EDITOR
