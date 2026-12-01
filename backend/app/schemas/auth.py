from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from app.core.normalization import normalize_email

from app.security.password import MAX_PASSWORD_LENGTH


MIN_REGISTRATION_PASSWORD_LENGTH = 15

MAX_TOKEN_LENGTH = 4096


class CredentialsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    email: str = Field(min_length=1, max_length=320)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:

        return normalize_email(value)


class RegisterRequest(CredentialsRequest):
    password: SecretStr = Field(
        min_length=MIN_REGISTRATION_PASSWORD_LENGTH, max_length=MAX_PASSWORD_LENGTH
    )


class LoginRequest(CredentialsRequest):
    password: SecretStr = Field(min_length=1, max_length=MAX_PASSWORD_LENGTH)


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID

    email: str

    is_active: bool

    created_at: datetime

    updated_at: datetime


class TokenResponse(BaseModel):
    access_token: str

    refresh_token: str

    token_type: Literal["bearer"] = "bearer"

    expires_in: int = Field(gt=0)


class RefreshTokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    refresh_token: SecretStr = Field(min_length=1, max_length=MAX_TOKEN_LENGTH)


class LogoutRequest(RefreshTokenRequest):
    pass
