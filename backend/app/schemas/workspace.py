from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.roles import WorkspaceRole
from app.core.normalization import normalize_email


MAX_WORKSPACE_NAME_LENGTH = 100

MAX_WORKSPACE_DESCRIPTION_LENGTH = 2000


MembershipRole = Literal[
    WorkspaceRole.ADMIN, WorkspaceRole.EDITOR, WorkspaceRole.VIEWER
]


class WorkspaceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class WorkspaceDetailsRequest(WorkspaceRequest):
    name: str = Field(min_length=1, max_length=MAX_WORKSPACE_NAME_LENGTH)

    description: str | None = Field(
        default=None, max_length=MAX_WORKSPACE_DESCRIPTION_LENGTH
    )

    @field_validator("name", mode="before")
    @classmethod
    def normalize_name(cls, value):

        if isinstance(value, str):
            return value.strip()

        return value

    @field_validator("description", mode="before")
    @classmethod
    def normalize_description(cls, value):

        if isinstance(value, str):
            return value.strip() or None

        return value


class WorkspaceCreateRequest(WorkspaceDetailsRequest):
    pass


class WorkspaceUpdateRequest(WorkspaceDetailsRequest):
    pass


class WorkspaceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID

    owner_id: UUID

    name: str

    description: str | None

    role: WorkspaceRole

    created_at: datetime

    updated_at: datetime


class WorkspaceListResponse(BaseModel):
    items: list[WorkspaceResponse]

    limit: int = Field(ge=1, le=100)

    offset: int = Field(ge=0)


class WorkspaceMemberAddRequest(WorkspaceRequest):
    email: str = Field(min_length=1, max_length=320)

    role: MembershipRole

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:

        return normalize_email(value)


class WorkspaceMemberUpdateRequest(WorkspaceRequest):
    role: MembershipRole


class WorkspaceMemberResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    workspace_id: UUID

    user_id: UUID

    email: str

    role: WorkspaceRole

    created_at: datetime

    updated_at: datetime


class WorkspaceMemberListResponse(BaseModel):
    items: list[WorkspaceMemberResponse]

    limit: int = Field(ge=1, le=100)

    offset: int = Field(ge=0)


class WorkspaceOwnershipTransferRequest(WorkspaceRequest):
    new_owner_id: UUID
