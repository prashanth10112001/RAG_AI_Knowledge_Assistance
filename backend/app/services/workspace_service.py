import logging

from uuid import UUID

from sqlalchemy.orm import Session

from app.core.roles import WorkspaceRole

from app.core.exceptions import (
    NotFoundError,
    UnauthorizedError,
    ForbiddenError,
    ConflictError,
    BadRequestError,
)

from app.core.permissions import (
    WorkspacePermission,
    require_permission,
    require_member_management,
)

from app.models.workspace import Workspace

from app.repositories.user_repository import UserRepository

from app.repositories.workspace_repository import WorkspaceRepository

from app.repositories.workspace_member_repository import WorkspaceMemberRepository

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

from sqlalchemy import select, literal, union_all

from app.models.user import User
from app.models.workspace_member import WorkspaceMember

logger = logging.getLogger(__name__)


class WorkspaceService:
    def __init__(self, session: Session):

        self.session = session

        self.users = UserRepository(session)

        self.workspaces = WorkspaceRepository(session)

        self.members = WorkspaceMemberRepository(session)

    @staticmethod
    def _build_response(workspace: Workspace, role: WorkspaceRole) -> WorkspaceResponse:

        return WorkspaceResponse(
            id=workspace.id,
            owner_id=workspace.owner_id,
            name=workspace.name,
            description=workspace.description,
            role=role,
            created_at=workspace.created_at,
            updated_at=workspace.updated_at,
        )

    def _require_active_user(self, user_id: UUID) -> None:

        user = self.users.get_by_id(user_id)

        if user is None or not user.is_active:
            raise UnauthorizedError("Invalid or inactive user")

    def _get_authorized_workspace(
        self,
        workspace_id: UUID,
        user_id: UUID,
        permission: WorkspacePermission,
        *,
        for_update: bool = False,
    ) -> tuple[Workspace, WorkspaceRole]:

        workspace = self.workspaces.get_accessible_by_id(workspace_id, user_id)

        if workspace is None:
            raise NotFoundError("Workspace not found")

        if for_update:
            workspace = self.workspaces.get_by_id_for_update(workspace_id)

            if workspace is None:
                raise NotFoundError("Workspace not found")

        role = self.members.get_effective_role(workspace_id, user_id)

        if role is None:
            raise NotFoundError("Workspace not found")

        require_permission(role, permission)

        return workspace, role

    def create(
        self, user_id: UUID, request: WorkspaceCreateRequest
    ) -> WorkspaceResponse:

        with self.session.begin():
            self._require_active_user(user_id)

            workspace = self.workspaces.create(
                owner_id=user_id, name=request.name, description=request.description
            )

            response = self._build_response(workspace, WorkspaceRole.OWNER)

        logger.info(
            "Workspace created | workspace_id=%s | owner_id=%s", response.id, user_id
        )

        return response

    def list_workspaces(
        self, user_id: UUID, *, limit: int = 100, offset: int = 0
    ) -> WorkspaceListResponse:

        with self.session.begin():
            self._require_active_user(user_id)

            workspaces = self.workspaces.list_for_user(
                user_id, limit=limit, offset=offset
            )

            items = []

            for workspace in workspaces:
                role = self.members.get_effective_role(workspace.id, user_id)

                if role is not None:
                    items.append(self._build_response(workspace, role))

            response = WorkspaceListResponse(items=items, limit=limit, offset=offset)

        return response

    def get_workspace(self, workspace_id: UUID, user_id: UUID) -> WorkspaceResponse:

        with self.session.begin():
            self._require_active_user(user_id)

            workspace, role = self._get_authorized_workspace(
                workspace_id, user_id, WorkspacePermission.VIEW_WORKSPACE
            )

            response = self._build_response(workspace, role)

        return response

    def update(
        self, workspace_id: UUID, user_id: UUID, request: WorkspaceUpdateRequest
    ) -> WorkspaceResponse:

        with self.session.begin():
            self._require_active_user(user_id)

            workspace, role = self._get_authorized_workspace(
                workspace_id,
                user_id,
                WorkspacePermission.UPDATE_WORKSPACE,
                for_update=True,
            )

            updated = self.workspaces.update(
                workspace.id, name=request.name, description=request.description
            )

            response = self._build_response(updated, role)

        logger.info(
            "Workspace updated | workspace_id=%s | user_id=%s", workspace_id, user_id
        )

        return response

    def delete(self, workspace_id: UUID, user_id: UUID) -> None:

        with self.session.begin():
            self._require_active_user(user_id)

            workspace, _ = self._get_authorized_workspace(
                workspace_id,
                user_id,
                WorkspacePermission.DELETE_WORKSPACE,
                for_update=True,
            )

            self.workspaces.delete(workspace.id)

        logger.info(
            "Workspace deleted | workspace_id=%s | user_id=%s", workspace_id, user_id
        )

    @staticmethod
    def _build_member_response(
        member: WorkspaceMember, user: User
    ) -> WorkspaceMemberResponse:

        return WorkspaceMemberResponse(
            workspace_id=member.workspace_id,
            user_id=member.user_id,
            email=user.email,
            role=WorkspaceRole(member.role),
            created_at=member.created_at,
            updated_at=member.updated_at,
        )

    def list_members(
        self, workspace_id: UUID, user_id: UUID, *, limit: int = 100, offset: int = 0
    ) -> WorkspaceMemberListResponse:

        if not 1 <= limit <= 100:
            raise BadRequestError("Invalid pagination limit")

        if offset < 0:
            raise BadRequestError("Invalid pagination offset")

        with self.session.begin():
            self._require_active_user(user_id)

            workspace, _ = self._get_authorized_workspace(
                workspace_id, user_id, WorkspacePermission.VIEW_MEMBERS
            )

            owner_query = (
                select(
                    Workspace.id.label("workspace_id"),
                    User.id.label("user_id"),
                    User.email.label("email"),
                    literal("owner").label("role"),
                    Workspace.created_at.label("created_at"),
                    Workspace.updated_at.label("updated_at"),
                    literal(0).label("sort_priority"),
                )
                .join(User, User.id == Workspace.owner_id)
                .where(Workspace.id == workspace.id)
            )

            member_query = (
                select(
                    WorkspaceMember.workspace_id,
                    WorkspaceMember.user_id,
                    User.email,
                    WorkspaceMember.role,
                    WorkspaceMember.created_at,
                    WorkspaceMember.updated_at,
                    literal(1).label("sort_priority"),
                )
                .join(User, User.id == WorkspaceMember.user_id)
                .where(
                    WorkspaceMember.workspace_id == workspace.id,
                    WorkspaceMember.user_id != workspace.owner_id,
                )
            )

            combined = union_all(owner_query, member_query).subquery()

            statement = (
                select(combined)
                .order_by(
                    combined.c.sort_priority, combined.c.created_at, combined.c.user_id
                )
                .limit(limit)
                .offset(offset)
            )

            rows = self.session.execute(statement).mappings().all()

            items = [WorkspaceMemberResponse.model_validate(dict(row)) for row in rows]

            response = WorkspaceMemberListResponse(
                items=items, limit=limit, offset=offset
            )

        return response

    def add_member(
        self, workspace_id: UUID, user_id: UUID, request: WorkspaceMemberAddRequest
    ) -> WorkspaceMemberResponse:

        with self.session.begin():
            self._require_active_user(user_id)

            workspace, actor_role = self._get_authorized_workspace(
                workspace_id,
                user_id,
                WorkspacePermission.MANAGE_MEMBERS,
                for_update=True,
            )

            requested_role = WorkspaceRole(request.role)

            require_member_management(actor_role, requested_role)

            target_user = self.users.get_by_email(request.email)

            if target_user is None or not target_user.is_active:
                raise NotFoundError("Eligible user not found")

            if target_user.id == workspace.owner_id:
                raise ConflictError("User is already the workspace owner")

            member = self.members.add_if_absent(
                workspace_id=workspace.id, user_id=target_user.id, role=requested_role
            )

            if member is None:
                raise ConflictError("User is already a workspace member")

            response = self._build_member_response(member, target_user)

        logger.info(
            "Workspace member added | workspace_id=%s | member_id=%s | role=%s",
            workspace_id,
            response.user_id,
            response.role.value,
        )

        return response

    def update_member_role(
        self,
        workspace_id: UUID,
        user_id: UUID,
        member_id: UUID,
        request: WorkspaceMemberUpdateRequest,
    ) -> WorkspaceMemberResponse:

        with self.session.begin():
            self._require_active_user(user_id)

            workspace, actor_role = self._get_authorized_workspace(
                workspace_id,
                user_id,
                WorkspacePermission.MANAGE_MEMBERS,
                for_update=True,
            )

            if member_id == workspace.owner_id:
                raise ForbiddenError("Workspace owner role cannot be modified")

            member = self.members.get(workspace_id, member_id)

            if member is None:
                raise NotFoundError("Workspace member not found")

            current_role = WorkspaceRole(member.role)

            requested_role = WorkspaceRole(request.role)

            require_member_management(actor_role, current_role)

            require_member_management(actor_role, requested_role)

            target_user = self.users.get_by_id(member_id)

            if target_user is None:
                raise NotFoundError("Workspace member not found")

            self.members.update_role(workspace_id, member_id, requested_role)

            self.session.refresh(member)

            response = self._build_member_response(member, target_user)

        logger.info(
            "Workspace member role updated | workspace_id=%s | member_id=%s | role=%s",
            workspace_id,
            member_id,
            requested_role.value,
        )

        return response

    def remove_member(self, workspace_id: UUID, user_id: UUID, member_id: UUID) -> None:

        with self.session.begin():
            self._require_active_user(user_id)

            workspace, actor_role = self._get_authorized_workspace(
                workspace_id,
                user_id,
                WorkspacePermission.MANAGE_MEMBERS,
                for_update=True,
            )

            if member_id == workspace.owner_id:
                raise ForbiddenError("Workspace owner cannot be removed")

            member = self.members.get(workspace_id, member_id)

            if member is None:
                raise NotFoundError("Workspace member not found")

            require_member_management(actor_role, WorkspaceRole(member.role))

            self.members.remove(workspace_id, member_id)

        logger.info(
            "Workspace member removed | workspace_id=%s | member_id=%s",
            workspace_id,
            member_id,
        )

    def transfer_ownership(
        self,
        workspace_id: UUID,
        user_id: UUID,
        request: WorkspaceOwnershipTransferRequest,
    ) -> WorkspaceResponse:

        with self.session.begin():
            self._require_active_user(user_id)

            workspace, _ = self._get_authorized_workspace(
                workspace_id,
                user_id,
                WorkspacePermission.TRANSFER_OWNERSHIP,
                for_update=True,
            )

            old_owner_id = workspace.owner_id

            new_owner_id = request.new_owner_id

            if new_owner_id == old_owner_id:
                raise BadRequestError("User is already the workspace owner")

            target_member = self.members.get(workspace_id, new_owner_id)

            if target_member is None:
                raise NotFoundError("Workspace member not found")

            target_user = self.users.get_by_id_for_update(new_owner_id)

            if target_user is None or not target_user.is_active:
                raise BadRequestError("New owner must be an active user")

            removed = self.members.remove(workspace_id, new_owner_id)

            if not removed:
                raise RuntimeError("Failed to remove redundant membership")

            transferred = self.workspaces.transfer_ownership(workspace_id, new_owner_id)

            if not transferred:
                raise RuntimeError("Workspace ownership transfer failed")

            previous_owner = self.members.add_if_absent(
                workspace_id=workspace_id,
                user_id=old_owner_id,
                role=WorkspaceRole.ADMIN,
            )

            if previous_owner is None:
                raise RuntimeError("Failed to assign previous owner role")

            self.session.refresh(workspace)

            response = self._build_response(workspace, WorkspaceRole.ADMIN)

        logger.info(
            "Workspace ownership transferred | "
            "workspace_id=%s | old_owner_id=%s | "
            "new_owner_id=%s",
            workspace_id,
            old_owner_id,
            new_owner_id,
        )

        return response
