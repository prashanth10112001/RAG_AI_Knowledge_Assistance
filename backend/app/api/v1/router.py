from fastapi import APIRouter


api_router = APIRouter(prefix="/api/v1")


@api_router.get("/info", tags=["API"])
def api_info():

    return {"api_version": "v1", "status": "available"}
