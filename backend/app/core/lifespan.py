import logging
import time

from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI

from app.db.session import engine


logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(application: FastAPI):

    application.state.started = False

    application.state.started_at = datetime.now(timezone.utc)

    application.state.startup_monotonic = time.monotonic()

    application.state.shutdown_at = None

    logger.info("Initializing application lifecycle")

    try:
        application.state.started = True

        logger.info("Application resources initialized")

        yield

    finally:
        application.state.started = False

        application.state.shutdown_at = datetime.now(timezone.utc)

        logger.info("Releasing application resources")

        engine.dispose()

        logger.info("Database connection pool disposed")

        uptime = time.monotonic() - application.state.startup_monotonic

        logger.info("Application lifecycle completed. Uptime: %.2f seconds", uptime)
