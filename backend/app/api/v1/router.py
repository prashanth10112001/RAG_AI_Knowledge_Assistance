from fastapi import APIRouter

from app.schemas.common import APIInfoResponse
from app.schemas.error import ErrorResponse
from app.api.v1.auth import router as auth_router
from app.api.v1.workspaces import router as workspace_router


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


api_router.include_router(auth_router)
api_router.include_router(workspace_router)
