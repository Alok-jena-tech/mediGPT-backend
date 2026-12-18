import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import FastAPI, Response, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import SQLAlchemyError

from app.config import settings
from app.database import check_db_health, create_tables, engine
from app.routes import admin_ops, auth, chat, kb, patient, voice

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Create tables on startup (dev convenience) and close DB pool on shutdown."""
    try:
        await create_tables()
    except (SQLAlchemyError, OSError) as exc:
        logger.warning("Could not connect to PostgreSQL at startup: %s", exc)
    yield
    await engine.dispose()


app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health", tags=["Health"])
async def health_check(response: Response) -> dict:
    """Check if FastAPI and PostgreSQL are up."""
    db_ok = await check_db_health()
    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return {
        "success": db_ok,
        "status": "healthy" if db_ok else "degraded",
        "app": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "timestamp": datetime.now(UTC).isoformat(),
        "dependencies": {
            "postgres": "up" if db_ok else "down",
            "redis": "down",
        },
    }


app.include_router(auth.router, prefix="/api/v1")
app.include_router(patient.router, prefix="/api/v1")
app.include_router(chat.router, prefix="/api/v1")
app.include_router(kb.router, prefix="/api/v1")
app.include_router(voice.router, prefix="/api/v1")
app.include_router(admin_ops.router, prefix="/api/v1")
