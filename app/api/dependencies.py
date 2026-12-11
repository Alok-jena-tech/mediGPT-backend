from app.db.pool import DatabasePool, db_pool
from app.db.redis import RedisManager, redis_manager


def get_db_pool() -> DatabasePool:
    """Dependency providing the shared asyncpg DatabasePool."""
    return db_pool


def get_redis_manager() -> RedisManager:
    """Dependency providing the shared RedisManager."""
    return redis_manager
