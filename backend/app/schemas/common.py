from typing import Literal

from pydantic import BaseModel


class RootResponse(BaseModel):
    message: str

    status: Literal["running"]


class APIInfoResponse(BaseModel):
    api_version: str

    status: Literal["available"]
