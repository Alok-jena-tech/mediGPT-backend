from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import get_db_pool, get_redis_manager
from app.core.config import Settings, get_settings
from app.db.pool import DatabasePool
from app.db.redis import RedisManager
from app.schemas.health import DependencyStatus, HealthCheckResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthCheckResponse)
async def health_check(
    response: Response,
    settings: Annotated[Settings, Depends(get_settings)],
    pool: Annotated[DatabasePool, Depends(get_db_pool)],
    redis: Annotated[RedisManager, Depends(get_redis_manager)],
) -> HealthCheckResponse:
    """Return service liveness plus PostgreSQL and Redis readiness."""
    pg_ok = await pool.ping()
    redis_ok = await redis.ping()

    overall_healthy = pg_ok and redis_ok
    if not overall_healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthCheckResponse(
        success=overall_healthy,
        status="healthy" if overall_healthy else "degraded",
        app=settings.APP_NAME,
        environment=settings.APP_ENV,
        timestamp=datetime.now(UTC),
        dependencies=DependencyStatus(
            postgres="up" if pg_ok else "down",
            redis="up" if redis_ok else "down",
        ),
    )
