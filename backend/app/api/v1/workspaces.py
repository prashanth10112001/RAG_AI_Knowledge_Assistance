from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response, status

from app.api.dependencies import CurrentUser, DatabaseSession

from app.api.workspace_dependencies import (
    CurrentWorkspace,
    WorkspaceContext,
    require_workspace_permission,
)

from app.core.permissions import WorkspacePermission

from app.schemas.error import ErrorResponse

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

from app.services.workspace_service import WorkspaceService

from uuid import UUID


router = APIRouter(
    prefix="/workspaces",
    tags=["Workspaces"],
    responses={401: {"model": ErrorResponse, "description": "Authentication required"}},
)


CanUpdateWorkspace = Annotated[
    WorkspaceContext,
    Depends(require_workspace_permission(WorkspacePermission.UPDATE_WORKSPACE)),
]


CanDeleteWorkspace = Annotated[
    WorkspaceContext,
    Depends(require_workspace_permission(WorkspacePermission.DELETE_WORKSPACE)),
]


CanViewMembers = Annotated[
    WorkspaceContext,
    Depends(require_workspace_permission(WorkspacePermission.VIEW_MEMBERS)),
]


CanManageMembers = Annotated[
    WorkspaceContext,
    Depends(require_workspace_permission(WorkspacePermission.MANAGE_MEMBERS)),
]


CanTransferOwnership = Annotated[
    WorkspaceContext,
    Depends(require_workspace_permission(WorkspacePermission.TRANSFER_OWNERSHIP)),
]


@router.post("", response_model=WorkspaceResponse, status_code=status.HTTP_201_CREATED)
def create_workspace(
    request: WorkspaceCreateRequest, current_user: CurrentUser, db: DatabaseSession
) -> WorkspaceResponse:

    service = WorkspaceService(db)

    return service.create(current_user.id, request)


@router.get("", response_model=WorkspaceListResponse)
def list_workspaces(
    current_user: CurrentUser,
    db: DatabaseSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> WorkspaceListResponse:

    service = WorkspaceService(db)

    return service.list_workspaces(current_user.id, limit=limit, offset=offset)


@router.get(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    responses={404: {"model": ErrorResponse, "description": "Workspace not found"}},
)
def get_workspace(
    workspace: CurrentWorkspace, db: DatabaseSession
) -> WorkspaceResponse:

    service = WorkspaceService(db)

    return service.get_workspace(workspace.workspace_id, workspace.user_id)


@router.put(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    responses={
        403: {
            "model": ErrorResponse,
            "description": "Insufficient workspace permissions",
        },
        404: {"model": ErrorResponse, "description": "Workspace not found"},
    },
)
def update_workspace(
    request: WorkspaceUpdateRequest, workspace: CanUpdateWorkspace, db: DatabaseSession
) -> WorkspaceResponse:

    service = WorkspaceService(db)

    return service.update(workspace.workspace_id, workspace.user_id, request)


@router.delete(
    "/{workspace_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses={
        403: {
            "model": ErrorResponse,
            "description": "Insufficient workspace permissions",
        },
        404: {"model": ErrorResponse, "description": "Workspace not found"},
    },
)
def delete_workspace(workspace: CanDeleteWorkspace, db: DatabaseSession) -> Response:

    service = WorkspaceService(db)

    service.delete(workspace.workspace_id, workspace.user_id)

    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/{workspace_id}/members",
    response_model=WorkspaceMemberListResponse,
    responses={
        403: {
            "model": ErrorResponse,
            "description": "Insufficient workspace permissions",
        },
        404: {"model": ErrorResponse, "description": "Workspace not found"},
    },
)
def list_workspace_members(
    workspace: CanViewMembers,
    db: DatabaseSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> WorkspaceMemberListResponse:

    service = WorkspaceService(db)

    return service.list_members(
        workspace.workspace_id, workspace.user_id, limit=limit, offset=offset
    )


@router.post(
    "/{workspace_id}/members",
    response_model=WorkspaceMemberResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        403: {
            "model": ErrorResponse,
            "description": "Insufficient member management permissions",
        },
        404: {
            "model": ErrorResponse,
            "description": "Workspace or eligible user not found",
        },
        409: {
            "model": ErrorResponse,
            "description": "User already belongs to the workspace",
        },
    },
)
def add_workspace_member(
    request: WorkspaceMemberAddRequest, workspace: CanManageMembers, db: DatabaseSession
) -> WorkspaceMemberResponse:

    service = WorkspaceService(db)

    return service.add_member(workspace.workspace_id, workspace.user_id, request)


@router.patch(
    "/{workspace_id}/members/{member_id}",
    response_model=WorkspaceMemberResponse,
    responses={
        403: {
            "model": ErrorResponse,
            "description": "Insufficient member management permissions",
        },
        404: {"model": ErrorResponse, "description": "Workspace or member not found"},
    },
)
def update_workspace_member(
    member_id: UUID,
    request: WorkspaceMemberUpdateRequest,
    workspace: CanManageMembers,
    db: DatabaseSession,
) -> WorkspaceMemberResponse:

    service = WorkspaceService(db)

    return service.update_member_role(
        workspace.workspace_id, workspace.user_id, member_id, request
    )


@router.delete(
    "/{workspace_id}/members/{member_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses={
        403: {
            "model": ErrorResponse,
            "description": "Insufficient member management permissions",
        },
        404: {"model": ErrorResponse, "description": "Workspace or member not found"},
    },
)
def remove_workspace_member(
    member_id: UUID, workspace: CanManageMembers, db: DatabaseSession
) -> Response:

    service = WorkspaceService(db)

    service.remove_member(workspace.workspace_id, workspace.user_id, member_id)

    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{workspace_id}/transfer-ownership",
    response_model=WorkspaceResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid ownership transfer"},
        403: {
            "model": ErrorResponse,
            "description": "Only the owner can transfer ownership",
        },
        404: {"model": ErrorResponse, "description": "Workspace or member not found"},
    },
)
def transfer_workspace_ownership(
    request: WorkspaceOwnershipTransferRequest,
    workspace: CanTransferOwnership,
    db: DatabaseSession,
) -> WorkspaceResponse:

    service = WorkspaceService(db)

    return service.transfer_ownership(
        workspace.workspace_id, workspace.user_id, request
    )
