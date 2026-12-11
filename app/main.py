import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_v1_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, request_id_ctx
from app.db.pool import db_pool
from app.db.redis import redis_manager

logger = logging.getLogger(__name__)

# In FastAPI, asynccontextmanager and lifespan are used to manage application startup and shutdown operations.
# async def + return X →here  return type is X
# async def + yield X → here return type is AsyncIterator[X] (or AsyncIterator[None] for bare yield)
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage startup and graceful shutdown of PostgreSQL pool and Redis client."""
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)

    try:
        await db_pool.init_pool(settings)
    except Exception:
        if settings.APP_ENV in ("production", "staging"):
            raise
        logger.warning(
            "PostgreSQL unavailable at startup (dev mode); /health will report degraded",
            exc_info=True,
        )

    try:
        await redis_manager.init_redis(settings)
    except Exception:
        if settings.APP_ENV in ("production", "staging"):
            raise
        logger.warning(
            "Redis unavailable at startup (dev mode); /health will report degraded",
            exc_info=True,
        )

    yield

    await redis_manager.close_redis()
    await db_pool.close_pool()




# - async with is used to use an asynchronous context manager.
# - @asynccontextmanager is used to create an asynchronous context manager easily.



def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory creating and configuring the FastAPI instance."""
    cfg = settings or get_settings()

    app = FastAPI(
        title=cfg.APP_NAME,
        version="0.1.0",
        docs_url="/docs" if cfg.APP_ENV != "production" else None,
        redoc_url="/redoc" if cfg.APP_ENV != "production" else None,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        token = request_id_ctx.set(req_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            request_id_ctx.reset(token)

    register_exception_handlers(app)
    app.include_router(api_v1_router, prefix=cfg.API_V1_PREFIX)
    return app


app = create_app()
