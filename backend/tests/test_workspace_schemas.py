from datetime import datetime, timezone
from uuid import uuid4

import pytest

from pydantic import ValidationError

from app.core.roles import WorkspaceRole

from app.schemas.workspace import (
    WorkspaceCreateRequest,
    WorkspaceUpdateRequest,
    WorkspaceResponse,
    WorkspaceListResponse,
    WorkspaceMemberAddRequest,
    WorkspaceMemberUpdateRequest,
    WorkspaceMemberResponse,
    WorkspaceMemberListResponse,
    WorkspaceOwnershipTransferRequest,
)


def test_create_workspace_request():

    request = WorkspaceCreateRequest(
        name="Interview Preparation", description="Interview documents"
    )

    assert request.name == "Interview Preparation"

    assert request.description == "Interview documents"


def test_workspace_name_normalization():

    request = WorkspaceCreateRequest(name="  Research  ")

    assert request.name == "Research"


@pytest.mark.parametrize("name", ["", "   ", "\t\n", "a" * 101])
def test_invalid_workspace_name(name):

    with pytest.raises(ValidationError):
        WorkspaceCreateRequest(name=name)


def test_maximum_workspace_name_length():

    request = WorkspaceCreateRequest(name="a" * 100)

    assert len(request.name) == 100


def test_optional_workspace_description():

    request = WorkspaceCreateRequest(name="Research")

    assert request.description is None


def test_description_normalization():

    request = WorkspaceCreateRequest(
        name="Research", description="  Research documents  "
    )

    assert request.description == "Research documents"


def test_blank_description_becomes_none():

    request = WorkspaceCreateRequest(name="Research", description="   ")

    assert request.description is None


def test_description_too_long():

    with pytest.raises(ValidationError):
        WorkspaceCreateRequest(name="Research", description="a" * 2001)


def test_update_workspace_request():

    request = WorkspaceUpdateRequest(name="Updated Research", description=None)

    assert request.name == "Updated Research"

    assert request.description is None


def test_update_requires_name():

    with pytest.raises(ValidationError):
        WorkspaceUpdateRequest(description="New description")


def test_workspace_extra_fields_rejected():

    with pytest.raises(ValidationError):
        WorkspaceCreateRequest(name="Research", owner_id=uuid4())


@pytest.mark.parametrize("role", ["admin", "editor", "viewer"])
def test_allowed_membership_roles(role):

    request = WorkspaceMemberAddRequest(email="john@example.com", role=role)

    assert request.role == WorkspaceRole(role)


@pytest.mark.parametrize("role", ["owner", "superadmin", "invalid"])
def test_invalid_membership_roles(role):

    with pytest.raises(ValidationError):
        WorkspaceMemberAddRequest(email="john@example.com", role=role)


def test_member_email_normalization():

    request = WorkspaceMemberAddRequest(email="  JOHN@EXAMPLE.COM  ", role="editor")

    assert request.email == "john@example.com"


def test_invalid_member_email():

    with pytest.raises(ValidationError):
        WorkspaceMemberAddRequest(email="invalid-email", role="editor")


def test_update_member_role():

    request = WorkspaceMemberUpdateRequest(role="viewer")

    assert request.role == WorkspaceRole.VIEWER


def test_update_member_to_owner_rejected():

    with pytest.raises(ValidationError):
        WorkspaceMemberUpdateRequest(role="owner")


def test_ownership_transfer_request():

    user_id = uuid4()

    request = WorkspaceOwnershipTransferRequest(new_owner_id=str(user_id))

    assert request.new_owner_id == user_id


def test_invalid_ownership_transfer_uuid():

    with pytest.raises(ValidationError):
        WorkspaceOwnershipTransferRequest(new_owner_id="invalid-uuid")


def test_workspace_response():

    now = datetime.now(timezone.utc)

    response = WorkspaceResponse(
        id=uuid4(),
        owner_id=uuid4(),
        name="Research",
        description=None,
        role=WorkspaceRole.OWNER,
        created_at=now,
        updated_at=now,
    )

    data = response.model_dump(mode="json")

    assert data["role"] == "owner"

    assert data["name"] == "Research"

    assert "password_hash" not in data


def test_workspace_member_response():

    now = datetime.now(timezone.utc)

    response = WorkspaceMemberResponse(
        workspace_id=uuid4(),
        user_id=uuid4(),
        email="john@example.com",
        role=WorkspaceRole.EDITOR,
        created_at=now,
        updated_at=now,
    )

    data = response.model_dump(mode="json")

    assert data["role"] == "editor"

    assert data["email"] == "john@example.com"

    assert "password_hash" not in data


def test_empty_workspace_list():

    response = WorkspaceListResponse(items=[], limit=20, offset=0)

    assert response.items == []

    assert response.limit == 20


def test_empty_workspace_member_list():

    response = WorkspaceMemberListResponse(items=[], limit=20, offset=0)

    assert response.items == []

    assert response.offset == 0


@pytest.mark.parametrize("limit, offset", [(0, 0), (101, 0), (20, -1)])
def test_invalid_pagination(limit, offset):

    with pytest.raises(ValidationError):
        WorkspaceListResponse(items=[], limit=limit, offset=offset)
