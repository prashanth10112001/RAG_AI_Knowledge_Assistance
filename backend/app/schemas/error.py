from pydantic import BaseModel


class ValidationErrorDetail(BaseModel):
    location: list[str | int]

    message: str

    type: str


class ErrorDetail(BaseModel):
    code: str

    message: str

    details: list[ValidationErrorDetail] | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
