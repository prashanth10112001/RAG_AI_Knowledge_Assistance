from fastapi import APIRouter

from app.schemas.common import APIInfoResponse
from app.schemas.error import ErrorResponse


api_router = APIRouter(
    prefix="/api/v1",
    responses={
        422: {"model": ErrorResponse, "description": "Request validation failed"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)


@api_router.get("/info", tags=["API"], response_model=APIInfoResponse)
def api_info():

    return APIInfoResponse(api_version="v1", status="available")
