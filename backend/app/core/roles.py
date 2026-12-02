from enum import StrEnum


class WorkspaceRole(StrEnum):
    OWNER = "owner"

    ADMIN = "admin"

    EDITOR = "editor"

    VIEWER = "viewer"
