from typing import Literal

from pydantic import BaseModel, Field


class LivenessResponse(BaseModel):
    status: Literal["alive"]

    uptime_seconds: float = Field(ge=0)


class LivenessFailureResponse(BaseModel):
    status: Literal["not_alive"]


class ReadinessChecks(BaseModel):
    application: Literal["healthy", "unavailable"]

    database: Literal["healthy", "unavailable"] | None = None


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]

    checks: ReadinessChecks
