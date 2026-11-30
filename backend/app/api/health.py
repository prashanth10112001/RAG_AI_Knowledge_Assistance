import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.db.health import check_database_health

from app.schemas.health import (
    LivenessResponse,
    LivenessFailureResponse,
    ReadinessChecks,
    ReadinessResponse,
)


router = APIRouter(prefix="/health", tags=["Health"])


@router.get(
    "/live",
    response_model=LivenessResponse,
    responses={
        503: {
            "model": LivenessFailureResponse,
            "description": "Application unavailable",
        }
    },
)
def liveness(request: Request):

    started = getattr(request.app.state, "started", False)

    if not started:
        response = LivenessFailureResponse(status="not_alive")

        return JSONResponse(status_code=503, content=response.model_dump(mode="json"))

    uptime = time.monotonic() - request.app.state.startup_monotonic

    return LivenessResponse(status="alive", uptime_seconds=round(uptime, 2))


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={
        503: {"model": ReadinessResponse, "description": "Application not ready"}
    },
)
def readiness(request: Request):

    started = getattr(request.app.state, "started", False)

    if not started:
        response = ReadinessResponse(
            status="not_ready", checks=ReadinessChecks(application="unavailable")
        )

        return JSONResponse(
            status_code=503, content=response.model_dump(mode="json", exclude_none=True)
        )

    database_healthy = check_database_health()

    response = ReadinessResponse(
        status=("ready" if database_healthy else "not_ready"),
        checks=ReadinessChecks(
            application="healthy",
            database=("healthy" if database_healthy else "unavailable"),
        ),
    )

    return JSONResponse(
        status_code=(200 if database_healthy else 503),
        content=response.model_dump(mode="json", exclude_none=True),
    )
