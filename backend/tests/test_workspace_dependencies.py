from typing import Annotated
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient

from app.api.dependencies import (
    get_current_user,
    get_security_db,
    get_db,
    DatabaseSession,
)

from app.api.exception_handlers import register_exception_handlers

from app.api.workspace_dependencies import (
    WorkspaceContext,
    CurrentWorkspace,
    require_workspace_permission,
)

from app.core.roles import WorkspaceRole

from app.core.permissions import WorkspacePermission


@pytest.fixture
def user_id():
    return uuid4()


@pytest.fixture
def workspace_id():
    return uuid4()


@pytest.fixture
def client(user_id):

    application = FastAPI()

    register_exception_handlers(application)

    user = MagicMock()
    user.id = user_id
    user.is_active = True

    security_session = MagicMock()

    business_session = MagicMock()

    application.dependency_overrides[get_current_user] = lambda: user

    application.dependency_overrides[get_security_db] = lambda: security_session

    application.dependency_overrides[get_db] = lambda: business_session

    @application.get("/workspaces/{workspace_id}")
    def view_workspace(workspace: CurrentWorkspace):

        return {
            "workspace_id": workspace.workspace_id,
            "user_id": workspace.user_id,
            "role": workspace.role,
        }

    @application.put("/workspaces/{workspace_id}")
    def update_workspace(
        workspace: Annotated[
            WorkspaceContext,
            Depends(require_workspace_permission(WorkspacePermission.UPDATE_WORKSPACE)),
        ],
    ):

        return {"role": workspace.role}

    @application.delete("/workspaces/{workspace_id}")
    def delete_workspace(
        workspace: Annotated[
            WorkspaceContext,
            Depends(require_workspace_permission(WorkspacePermission.DELETE_WORKSPACE)),
        ],
    ):

        return {"role": workspace.role}

    @application.get("/session-check")
    def check_sessions(db: DatabaseSession):

        return {"separate": db is not security_session}

    with TestClient(application) as test_client:
        yield test_client


@pytest.fixture
def role_lookup():

    with patch(
        "app.api.workspace_dependencies.WorkspaceMemberRepository"
    ) as repository:
        yield repository.return_value.get_effective_role


@pytest.mark.parametrize("role", list(WorkspaceRole))
def test_workspace_access(client, workspace_id, user_id, role_lookup, role):

    role_lookup.return_value = role

    response = client.get(f"/workspaces/{workspace_id}")

    assert response.status_code == 200

    assert response.json() == {
        "workspace_id": str(workspace_id),
        "user_id": str(user_id),
        "role": role.value,
    }

    role_lookup.assert_called_once_with(workspace_id, user_id)


def test_inaccessible_workspace(client, workspace_id, role_lookup):

    role_lookup.return_value = None

    response = client.get(f"/workspaces/{workspace_id}")

    assert response.status_code == 404

    assert response.json() == {
        "error": {"code": "NOT_FOUND", "message": "Workspace not found"}
    }


@pytest.mark.parametrize(
    "role, expected_status",
    [
        (WorkspaceRole.OWNER, 200),
        (WorkspaceRole.ADMIN, 200),
        (WorkspaceRole.EDITOR, 403),
        (WorkspaceRole.VIEWER, 403),
        (None, 404),
    ],
)
def test_update_permission(client, workspace_id, role_lookup, role, expected_status):

    role_lookup.return_value = role

    response = client.put(f"/workspaces/{workspace_id}")

    assert response.status_code == expected_status


@pytest.mark.parametrize(
    "role, expected_status",
    [
        (WorkspaceRole.OWNER, 200),
        (WorkspaceRole.ADMIN, 403),
        (WorkspaceRole.EDITOR, 403),
        (WorkspaceRole.VIEWER, 403),
        (None, 404),
    ],
)
def test_delete_permission(client, workspace_id, role_lookup, role, expected_status):

    role_lookup.return_value = role

    response = client.delete(f"/workspaces/{workspace_id}")

    assert response.status_code == expected_status


def test_invalid_workspace_uuid(client, role_lookup):

    response = client.get("/workspaces/invalid-uuid")

    assert response.status_code == 422

    role_lookup.assert_not_called()


def test_separate_business_session(client):

    response = client.get("/session-check")

    assert response.status_code == 200

    assert response.json() == {"separate": True}
