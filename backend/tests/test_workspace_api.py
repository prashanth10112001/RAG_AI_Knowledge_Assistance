from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from sqlalchemy import delete

from app.core.roles import WorkspaceRole

from app.db.session import SessionLocal

from app.main import create_app

from app.models.user import User

from app.models.workspace import Workspace

from app.repositories.user_repository import UserRepository

from app.repositories.workspace_repository import WorkspaceRepository

from app.repositories.workspace_member_repository import WorkspaceMemberRepository

from app.security.tokens import create_access_token


WORKSPACES_URL = "/api/v1/workspaces"


@pytest.fixture
def users():

    user_ids = []

    try:
        with SessionLocal.begin() as session:
            repository = UserRepository(session)

            for _ in range(5):
                user = repository.create(
                    email=f"workspace-test-{uuid4().hex}@example.com",
                    password_hash="placeholder-test-hash",
                )

                user_ids.append(user.id)

        yield user_ids

    finally:
        if user_ids:
            with SessionLocal.begin() as session:
                session.execute(
                    delete(Workspace).where(Workspace.owner_id.in_(user_ids))
                )

                session.execute(delete(User).where(User.id.in_(user_ids)))


@pytest.fixture
def workspace_client(users):

    application = create_app()

    with TestClient(application) as client:
        yield client


def auth_headers(user_id):

    token = create_access_token(user_id)

    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def shared_workspace(users):

    with SessionLocal.begin() as session:
        workspaces = WorkspaceRepository(session)

        members = WorkspaceMemberRepository(session)

        workspace = workspaces.create(
            owner_id=users[0], name="Research", description="Research documents"
        )

        for user_id, role in zip(
            users[1:4],
            [WorkspaceRole.ADMIN, WorkspaceRole.EDITOR, WorkspaceRole.VIEWER],
        ):
            members.add_if_absent(workspace_id=workspace.id, user_id=user_id, role=role)

        return workspace.id


def test_create_workspace(workspace_client, users):

    response = workspace_client.post(
        WORKSPACES_URL,
        headers=auth_headers(users[0]),
        json={"name": "Interview Preparation", "description": "Interview documents"},
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"]

    assert data["owner_id"] == str(users[0])

    assert data["role"] == "owner"

    assert data["name"] == "Interview Preparation"

    assert data["description"] == "Interview documents"


def test_create_workspace_without_authentication(workspace_client):

    response = workspace_client.post(WORKSPACES_URL, json={"name": "Research"})

    assert response.status_code == 401


def test_invalid_workspace_name(workspace_client, users):

    response = workspace_client.post(
        WORKSPACES_URL, headers=auth_headers(users[0]), json={"name": "   "}
    )

    assert response.status_code == 422


def test_client_cannot_assign_owner(workspace_client, users):

    response = workspace_client.post(
        WORKSPACES_URL,
        headers=auth_headers(users[0]),
        json={"name": "Research", "owner_id": str(users[1])},
    )

    assert response.status_code == 422


def test_list_accessible_workspaces(workspace_client, users, shared_workspace):

    personal = workspace_client.post(
        WORKSPACES_URL,
        headers=auth_headers(users[1]),
        json={"name": "Personal Workspace"},
    )

    assert personal.status_code == 201

    unrelated = workspace_client.post(
        WORKSPACES_URL,
        headers=auth_headers(users[4]),
        json={"name": "Private Workspace"},
    )

    assert unrelated.status_code == 201

    response = workspace_client.get(WORKSPACES_URL, headers=auth_headers(users[1]))

    assert response.status_code == 200

    items = response.json()["items"]

    assert {item["id"]: item["role"] for item in items} == {
        str(shared_workspace): "admin",
        personal.json()["id"]: "owner",
    }


def test_empty_workspace_list(workspace_client, users):

    response = workspace_client.get(WORKSPACES_URL, headers=auth_headers(users[4]))

    assert response.status_code == 200

    assert response.json()["items"] == []

    assert response.json()["limit"] == 20

    assert response.json()["offset"] == 0


def test_workspace_list_without_authentication(workspace_client):

    response = workspace_client.get(WORKSPACES_URL)

    assert response.status_code == 401


def test_workspace_pagination(workspace_client, users):

    headers = auth_headers(users[0])

    for index in range(3):
        response = workspace_client.post(
            WORKSPACES_URL, headers=headers, json={"name": f"Workspace {index}"}
        )

        assert response.status_code == 201

    first = workspace_client.get(
        WORKSPACES_URL, headers=headers, params={"limit": 2, "offset": 0}
    )

    second = workspace_client.get(
        WORKSPACES_URL, headers=headers, params={"limit": 2, "offset": 2}
    )

    assert first.status_code == 200

    assert second.status_code == 200

    first_items = first.json()["items"]

    second_items = second.json()["items"]

    assert len(first_items) == 2

    assert len(second_items) == 1

    assert not (
        {item["id"] for item in first_items} & {item["id"] for item in second_items}
    )


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 101}, {"offset": -1}])
def test_invalid_pagination(workspace_client, users, params):

    response = workspace_client.get(
        WORKSPACES_URL, headers=auth_headers(users[0]), params=params
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "user_index, expected_role",
    [(0, "owner"), (1, "admin"), (2, "editor"), (3, "viewer")],
)
def test_authorized_workspace_access(
    workspace_client, users, shared_workspace, user_index, expected_role
):

    response = workspace_client.get(
        f"{WORKSPACES_URL}/{shared_workspace}", headers=auth_headers(users[user_index])
    )

    assert response.status_code == 200

    assert response.json()["role"] == expected_role

    assert response.json()["id"] == str(shared_workspace)


def test_outsider_cannot_access_workspace(workspace_client, users, shared_workspace):

    response = workspace_client.get(
        f"{WORKSPACES_URL}/{shared_workspace}", headers=auth_headers(users[4])
    )

    assert response.status_code == 404

    assert response.json() == {
        "error": {"code": "NOT_FOUND", "message": "Workspace not found"}
    }


def test_missing_workspace(workspace_client, users):

    response = workspace_client.get(
        f"{WORKSPACES_URL}/{uuid4()}", headers=auth_headers(users[0])
    )

    assert response.status_code == 404


def test_invalid_workspace_uuid(workspace_client, users):

    response = workspace_client.get(
        f"{WORKSPACES_URL}/invalid-uuid", headers=auth_headers(users[0])
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "user_index, expected_status", [(0, 200), (1, 200), (2, 403), (3, 403), (4, 404)]
)
def test_workspace_update_permissions(
    workspace_client, users, shared_workspace, user_index, expected_status
):

    url = f"{WORKSPACES_URL}/{shared_workspace}"

    response = workspace_client.put(
        url,
        headers=auth_headers(users[user_index]),
        json={"name": "Updated Research", "description": None},
    )

    assert response.status_code == expected_status

    current = workspace_client.get(url, headers=auth_headers(users[0]))

    assert current.status_code == 200

    if expected_status == 200:
        assert current.json()["name"] == ("Updated Research")

        assert current.json()["description"] is None

    else:
        assert current.json()["name"] == "Research"


@pytest.mark.parametrize(
    "user_index, expected_status", [(0, 204), (1, 403), (2, 403), (3, 403), (4, 404)]
)
def test_workspace_delete_permissions(
    workspace_client, users, shared_workspace, user_index, expected_status
):

    url = f"{WORKSPACES_URL}/{shared_workspace}"

    response = workspace_client.delete(url, headers=auth_headers(users[user_index]))

    assert response.status_code == expected_status

    current = workspace_client.get(url, headers=auth_headers(users[0]))

    if expected_status == 204:
        assert response.content == b""

        assert current.status_code == 404

    else:
        assert current.status_code == 200


def test_removed_member_cannot_access_workspace(
    workspace_client, users, shared_workspace
):

    url = f"{WORKSPACES_URL}/{shared_workspace}"

    headers = auth_headers(users[2])

    first = workspace_client.get(url, headers=headers)

    assert first.status_code == 200

    with SessionLocal.begin() as session:
        repository = WorkspaceMemberRepository(session)

        repository.remove(shared_workspace, users[2])

    second = workspace_client.get(url, headers=headers)

    assert second.status_code == 404


def test_workspace_openapi_contract(workspace_client):

    response = workspace_client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    collection = paths[WORKSPACES_URL]

    resource = paths[WORKSPACES_URL + "/{workspace_id}"]

    operations = [
        collection["post"],
        collection["get"],
        resource["get"],
        resource["put"],
        resource["delete"],
    ]

    for operation in operations:
        assert {"BearerAuth": []} in (operation["security"])

        assert "401" in operation["responses"]

        assert "422" in operation["responses"]

        assert "500" in operation["responses"]

    assert "201" in collection["post"]["responses"]

    assert "403" in resource["put"]["responses"]

    assert "404" in resource["get"]["responses"]

    assert "204" in resource["delete"]["responses"]

    assert "content" not in (resource["delete"]["responses"]["204"])


def get_user_email(user_id):

    with SessionLocal() as session:
        user = UserRepository(session).get_by_id(user_id)

        return user.email


@pytest.mark.parametrize(
    "actor_index, expected_status", [(0, 200), (1, 200), (2, 403), (3, 403), (4, 404)]
)
def test_list_workspace_members(
    workspace_client, users, shared_workspace, actor_index, expected_status
):

    response = workspace_client.get(
        f"{WORKSPACES_URL}/{shared_workspace}/members",
        headers=auth_headers(users[actor_index]),
    )

    assert response.status_code == expected_status

    if expected_status == 200:
        items = response.json()["items"]

        assert len(items) == 4

        assert {item["user_id"]: item["role"] for item in items} == {
            str(users[0]): "owner",
            str(users[1]): "admin",
            str(users[2]): "editor",
            str(users[3]): "viewer",
        }

        assert all("password_hash" not in item for item in items)


def test_member_list_api_pagination(workspace_client, users, shared_workspace):

    url = f"{WORKSPACES_URL}/{shared_workspace}/members"

    headers = auth_headers(users[0])

    first = workspace_client.get(url, headers=headers, params={"limit": 2, "offset": 0})

    second = workspace_client.get(
        url, headers=headers, params={"limit": 2, "offset": 2}
    )

    assert first.status_code == 200
    assert second.status_code == 200

    first_items = first.json()["items"]
    second_items = second.json()["items"]

    assert len(first_items) == 2
    assert len(second_items) == 2

    assert first_items[0]["role"] == "owner"

    assert not (
        {item["user_id"] for item in first_items}
        & {item["user_id"] for item in second_items}
    )


@pytest.mark.parametrize(
    "actor_index, role, expected_status",
    [
        (0, "admin", 201),
        (1, "editor", 201),
        (1, "viewer", 201),
        (1, "admin", 403),
        (2, "viewer", 403),
        (3, "viewer", 403),
    ],
)
def test_add_workspace_member_permissions(
    workspace_client, users, shared_workspace, actor_index, role, expected_status
):

    workspace_url = f"{WORKSPACES_URL}/{shared_workspace}"

    response = workspace_client.post(
        f"{workspace_url}/members",
        headers=auth_headers(users[actor_index]),
        json={"email": get_user_email(users[4]), "role": role},
    )

    assert response.status_code == expected_status

    access = workspace_client.get(workspace_url, headers=auth_headers(users[4]))

    if expected_status == 201:
        assert response.json()["role"] == role

        assert response.json()["user_id"] == str(users[4])

        assert access.status_code == 200

        assert access.json()["role"] == role

    else:
        assert access.status_code == 404


def test_duplicate_member_api(workspace_client, users, shared_workspace):

    response = workspace_client.post(
        f"{WORKSPACES_URL}/{shared_workspace}/members",
        headers=auth_headers(users[0]),
        json={"email": get_user_email(users[2]), "role": "viewer"},
    )

    assert response.status_code == 409


def test_invalid_membership_role_api(workspace_client, users, shared_workspace):

    response = workspace_client.post(
        f"{WORKSPACES_URL}/{shared_workspace}/members",
        headers=auth_headers(users[0]),
        json={"email": get_user_email(users[4]), "role": "owner"},
    )

    assert response.status_code == 422


def test_unknown_member_email_api(workspace_client, users, shared_workspace):

    response = workspace_client.post(
        f"{WORKSPACES_URL}/{shared_workspace}/members",
        headers=auth_headers(users[0]),
        json={"email": f"missing-{uuid4().hex}@example.com", "role": "viewer"},
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "actor_index, target_index, role, expected_status",
    [
        (0, 3, "admin", 200),
        (1, 3, "editor", 200),
        (1, 3, "admin", 403),
        (1, 1, "viewer", 403),
        (0, 0, "viewer", 403),
        (2, 3, "editor", 403),
    ],
)
def test_update_member_role_api(
    workspace_client,
    users,
    shared_workspace,
    actor_index,
    target_index,
    role,
    expected_status,
):

    url = f"{WORKSPACES_URL}/{shared_workspace}/members/{users[target_index]}"

    response = workspace_client.patch(
        url, headers=auth_headers(users[actor_index]), json={"role": role}
    )

    assert response.status_code == expected_status

    current = workspace_client.get(
        f"{WORKSPACES_URL}/{shared_workspace}",
        headers=auth_headers(users[target_index]),
    )

    assert current.status_code == 200

    original_roles = ["owner", "admin", "editor", "viewer"]

    expected_role = role if expected_status == 200 else original_roles[target_index]

    assert current.json()["role"] == expected_role


@pytest.mark.parametrize(
    "actor_index, target_index, expected_status",
    [(0, 1, 204), (1, 2, 204), (1, 1, 403), (0, 0, 403), (2, 3, 403)],
)
def test_remove_member_api(
    workspace_client,
    users,
    shared_workspace,
    actor_index,
    target_index,
    expected_status,
):

    workspace_url = f"{WORKSPACES_URL}/{shared_workspace}"

    response = workspace_client.delete(
        f"{workspace_url}/members/{users[target_index]}",
        headers=auth_headers(users[actor_index]),
    )

    assert response.status_code == expected_status

    access = workspace_client.get(
        workspace_url, headers=auth_headers(users[target_index])
    )

    if expected_status == 204:
        assert response.content == b""

        assert access.status_code == 404

    else:
        assert access.status_code == 200


def test_transfer_ownership_api(workspace_client, users, shared_workspace):

    workspace_url = f"{WORKSPACES_URL}/{shared_workspace}"

    response = workspace_client.post(
        f"{workspace_url}/transfer-ownership",
        headers=auth_headers(users[0]),
        json={"new_owner_id": str(users[2])},
    )

    assert response.status_code == 200

    assert response.json()["owner_id"] == str(users[2])

    assert response.json()["role"] == "admin"

    new_owner = workspace_client.get(workspace_url, headers=auth_headers(users[2]))

    assert new_owner.status_code == 200

    assert new_owner.json()["role"] == "owner"

    old_owner = workspace_client.get(workspace_url, headers=auth_headers(users[0]))

    assert old_owner.status_code == 200

    assert old_owner.json()["role"] == "admin"

    denied = workspace_client.delete(workspace_url, headers=auth_headers(users[0]))

    assert denied.status_code == 403


@pytest.mark.parametrize(
    "actor_index, target_index, expected_status",
    [(1, 2, 403), (0, 4, 404), (0, 0, 400)],
)
def test_invalid_ownership_transfer_api(
    workspace_client,
    users,
    shared_workspace,
    actor_index,
    target_index,
    expected_status,
):

    workspace_url = f"{WORKSPACES_URL}/{shared_workspace}"

    response = workspace_client.post(
        f"{workspace_url}/transfer-ownership",
        headers=auth_headers(users[actor_index]),
        json={"new_owner_id": str(users[target_index])},
    )

    assert response.status_code == expected_status

    current = workspace_client.get(workspace_url, headers=auth_headers(users[0]))

    assert current.status_code == 200

    assert current.json()["owner_id"] == str(users[0])

    assert current.json()["role"] == "owner"


def test_membership_endpoints_require_authentication(
    workspace_client, users, shared_workspace
):

    workspace_url = f"{WORKSPACES_URL}/{shared_workspace}"

    members_url = f"{workspace_url}/members"

    member_url = f"{members_url}/{users[2]}"

    responses = [
        workspace_client.get(members_url),
        workspace_client.post(
            members_url, json={"email": get_user_email(users[4]), "role": "viewer"}
        ),
        workspace_client.patch(member_url, json={"role": "viewer"}),
        workspace_client.delete(member_url),
        workspace_client.post(
            f"{workspace_url}/transfer-ownership", json={"new_owner_id": str(users[2])}
        ),
    ]

    assert all(response.status_code == 401 for response in responses)


def test_outsider_cannot_manage_members(workspace_client, users, shared_workspace):

    response = workspace_client.post(
        f"{WORKSPACES_URL}/{shared_workspace}/members",
        headers=auth_headers(users[4]),
        json={"email": get_user_email(users[4]), "role": "viewer"},
    )

    assert response.status_code == 404


def test_cross_workspace_membership_update(workspace_client, users, shared_workspace):

    second = workspace_client.post(
        WORKSPACES_URL,
        headers=auth_headers(users[0]),
        json={"name": "Second Workspace"},
    )

    assert second.status_code == 201

    second_id = second.json()["id"]

    response = workspace_client.patch(
        f"{WORKSPACES_URL}/{second_id}/members/{users[2]}",
        headers=auth_headers(users[0]),
        json={"role": "viewer"},
    )

    assert response.status_code == 404

    original = workspace_client.get(
        f"{WORKSPACES_URL}/{shared_workspace}", headers=auth_headers(users[2])
    )

    assert original.status_code == 200

    assert original.json()["role"] == "editor"


def test_membership_openapi_contract(workspace_client):

    response = workspace_client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    base = WORKSPACES_URL + "/{workspace_id}"

    members = paths[base + "/members"]

    member = paths[base + "/members/{member_id}"]

    transfer = paths[base + "/transfer-ownership"]

    operations = [
        members["get"],
        members["post"],
        member["patch"],
        member["delete"],
        transfer["post"],
    ]

    for operation in operations:
        assert {"BearerAuth": []} in operation["security"]

        for code in ("401", "403", "404", "422", "500"):
            assert code in operation["responses"]

    assert "201" in members["post"]["responses"]

    assert "409" in members["post"]["responses"]

    assert "204" in member["delete"]["responses"]

    assert "content" not in (member["delete"]["responses"]["204"])

    assert "400" in transfer["post"]["responses"]
