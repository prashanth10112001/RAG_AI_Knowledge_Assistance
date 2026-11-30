import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.db.health import check_database_health


router = APIRouter(prefix="/health", tags=["Health"])


@router.get("/live")
def liveness(request: Request):

    started = getattr(request.app.state, "started", False)

    if not started:
        return JSONResponse(status_code=503, content={"status": "not_alive"})

    uptime = time.monotonic() - request.app.state.startup_monotonic

    return {"status": "alive", "uptime_seconds": round(uptime, 2)}


@router.get("/ready")
def readiness(request: Request):

    started = getattr(request.app.state, "started", False)

    if not started:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "checks": {"application": "unavailable"}},
        )

    database_healthy = check_database_health()

    return JSONResponse(
        status_code=(200 if database_healthy else 503),
        content={
            "status": ("ready" if database_healthy else "not_ready"),
            "checks": {
                "application": "healthy",
                "database": ("healthy" if database_healthy else "unavailable"),
            },
        },
    )
