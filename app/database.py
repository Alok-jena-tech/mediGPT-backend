from collections.abc import AsyncIterator

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import settings


def _make_async_url(url: str) -> str:
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return url


engine = create_async_engine(_make_async_url(settings.DATABASE_URL), echo=False)
AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    """All SQLAlchemy table models inherit from this Base."""


async def create_tables() -> None:
    """Create database tables automatically if they do not exist yet."""
    import app.models  # noqa: F401 - ensures models are registered on Base

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        if conn.dialect.name == "postgresql":
            await conn.execute(
                text(
                    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS "
                    "citations JSON NOT NULL DEFAULT '[]'::json"
                )
            )


async def get_db() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency: gives each request a DB session and closes it afterwards."""
    async with AsyncSessionLocal() as session:
        yield session


async def check_db_health() -> bool:
    """Quick SELECT 1 check for /api/v1/health."""
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except (SQLAlchemyError, OSError):
        return False
