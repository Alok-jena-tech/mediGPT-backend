import logging

import redis.asyncio as aioredis

from app.core.config import Settings

logger = logging.getLogger(__name__)


class RedisManager:
    """Manages an async Redis connection client for caching, rate limiting, and queues."""

    def __init__(self) -> None:
        self._client: aioredis.Redis | None = None

    @property
    def client(self) -> aioredis.Redis:
        if self._client is None:
            raise RuntimeError("Redis client is not initialized")
        return self._client

    async def init_redis(self, settings: Settings) -> None:
        """Initialize the shared async Redis client."""
        if self._client is not None:
            return
        self._client = aioredis.from_url(
            settings.REDIS_URL,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
        )
        logger.info("Redis client initialized")

    async def close_redis(self) -> None:
        """Close the async Redis client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None
            logger.info("Redis client closed")

    async def ping(self) -> bool:
        """Check Redis responsiveness with PING."""
        if self._client is None:
            return False
        try:
            return bool(await self._client.ping())
        except Exception:
            logger.warning("Redis ping failed", exc_info=True)
            return False


redis_manager = RedisManager()
