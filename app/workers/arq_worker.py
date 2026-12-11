import logging
from typing import Any, ClassVar

from arq.connections import RedisSettings

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.pool import db_pool

logger = logging.getLogger(__name__)


async def on_startup(ctx: dict[str, Any]) -> None:
    """Initialize shared asyncpg pool once when ARQ worker boots."""
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)
    await db_pool.init_pool(settings)
    ctx["db_pool"] = db_pool
    logger.info("ARQ worker started")


async def on_shutdown(ctx: dict[str, Any]) -> None:
    """Close shared asyncpg pool gracefully on worker shutdown."""
    await db_pool.close_pool()
    logger.info("ARQ worker stopped")


async def ping_worker_task(ctx: dict[str, Any], payload: str = "ping") -> dict[str, Any]:
    """Sample background task verifying ARQ + PostgreSQL pool connectivity."""
    pool = ctx["db_pool"]
    db_ok = await pool.ping()
    return {"payload": payload, "postgres_ok": db_ok}


def _build_redis_settings() -> RedisSettings:
    settings = get_settings()
    return RedisSettings.from_dsn(settings.REDIS_URL)


class WorkerSettings:
    """ARQ worker configuration class run via `arq app.workers.arq_worker.WorkerSettings`."""

    functions: ClassVar[list[Any]] = [ping_worker_task]
    on_startup = on_startup
    on_shutdown = on_shutdown
    redis_settings = _build_redis_settings()
    max_jobs = 10
    job_timeout = 300
