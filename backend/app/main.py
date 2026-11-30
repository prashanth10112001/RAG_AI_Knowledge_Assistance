from fastapi import FastAPI

from app.core.config import Settings, settings
from app.core.lifespan import lifespan

from app.api.health import router as health_router
from app.api.v1.router import api_router


def create_app(config: Settings | None = None) -> FastAPI:

    config = config if config is not None else settings

    application = FastAPI(
        title=config.app_name,
        description=config.app_description,
        version=config.app_version,
        debug=config.debug,
        lifespan=lifespan,
        docs_url=("/docs" if config.api_docs_enabled else None),
        redoc_url=("/redoc" if config.api_docs_enabled else None),
        openapi_url=("/openapi.json" if config.api_docs_enabled else None),
    )

    @application.get("/")
    def root():

        return {"message": f"{config.app_name} API", "status": "running"}

    application.include_router(health_router)

    application.include_router(api_router)

    return application


app = create_app()
