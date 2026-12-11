import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import asyncpg

from app.core.config import Settings

logger = logging.getLogger(__name__)


class DatabasePool:
    """Manages an asyncpg connection pool for raw SQL queries."""

    def __init__(self) -> None:
        self._pool: asyncpg.Pool | None = None

    @property
    def is_initialized(self) -> bool:
        return self._pool is not None

    async def init_pool(self, settings: Settings) -> None:
        """Create the asyncpg connection pool at application startup."""
        if self._pool is not None:
            return
        self._pool = await asyncpg.create_pool(
            dsn=settings.DATABASE_URL,
            min_size=settings.DB_POOL_MIN_SIZE,
            max_size=settings.DB_POOL_MAX_SIZE,
            command_timeout=settings.DB_COMMAND_TIMEOUT,
        )
        logger.info(
            "PostgreSQL pool initialized (min=%s, max=%s)",
            settings.DB_POOL_MIN_SIZE,
            settings.DB_POOL_MAX_SIZE,
        )

    async def close_pool(self) -> None:
        """Gracefully close all pooled PostgreSQL connections."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
            logger.info("PostgreSQL pool closed")

    def _require_pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("Database pool is not initialized")
        return self._pool

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[asyncpg.Connection]:
        """Borrow a connection from the pool and release it automatically."""
        pool = self._require_pool()
        async with pool.acquire() as conn:
            yield conn

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[asyncpg.Connection]:
        """Acquire a connection and wrap operations in an atomic SQL transaction."""
        async with self.acquire() as conn, conn.transaction():
            yield conn

    async def fetch_one(self, query: str, *args: Any) -> asyncpg.Record | None:
        """Execute a parameterized SELECT returning a single row or None."""
        async with self.acquire() as conn:
            return await conn.fetchrow(query, *args)

    async def fetch_all(self, query: str, *args: Any) -> list[asyncpg.Record]:
        """Execute a parameterized SELECT returning all matching rows."""
        async with self.acquire() as conn:
            return await conn.fetch(query, *args)

    async def execute(self, query: str, *args: Any) -> str:
        """Execute a parameterized INSERT/UPDATE/DELETE statement."""
        async with self.acquire() as conn:
            return await conn.execute(query, *args)

    async def ping(self) -> bool:
        """Check PostgreSQL connectivity using a minimal SELECT 1 query."""
        if self._pool is None:
            return False
        try:
            value = await self.fetch_one("SELECT 1 AS ok")
            return bool(value and value["ok"] == 1)
        except Exception:
            logger.warning("PostgreSQL ping failed", exc_info=True)
            return False


db_pool = DatabasePool()
