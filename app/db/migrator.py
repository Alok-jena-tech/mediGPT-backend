import asyncio
import hashlib
import logging
from pathlib import Path

import asyncpg

from app.core.config import get_settings

logger = logging.getLogger(__name__)

DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


def discover_migrations(migrations_dir: Path = DEFAULT_MIGRATIONS_DIR) -> list[Path]:
    """Return sorted .sql migration files from the migrations directory."""
    if not migrations_dir.exists():
        return []
    return sorted(migrations_dir.glob("*.sql"))


def compute_checksum(sql_text: str) -> str:
    """Compute SHA-256 checksum to detect accidental edits to applied migrations."""
    return hashlib.sha256(sql_text.encode("utf-8")).hexdigest()


async def apply_migrations(
    database_url: str, migrations_dir: Path = DEFAULT_MIGRATIONS_DIR
) -> list[str]:
    """Apply unapplied raw SQL migrations sequentially inside transactions."""
    files = discover_migrations(migrations_dir)
    if not files:
        logger.info("No migration files found in %s", migrations_dir)
        return []

    conn = await asyncpg.connect(dsn=database_url)
    applied_now: list[str] = []
    try:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version TEXT PRIMARY KEY,
                checksum TEXT NOT NULL,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )

        rows = await conn.fetch("SELECT version, checksum FROM schema_migrations")
        applied_map = {row["version"]: row["checksum"] for row in rows}

        for sql_file in files:
            version = sql_file.name
            sql_text = sql_file.read_text(encoding="utf-8")
            checksum = compute_checksum(sql_text)

            if version in applied_map:
                if applied_map[version] != checksum:
                    raise RuntimeError(
                        f"Checksum mismatch for already-applied migration: {version}"
                    )
                continue

            logger.info("Applying migration %s", version)
            async with conn.transaction():
                await conn.execute(sql_text)
                await conn.execute(
                    "INSERT INTO schema_migrations (version, checksum) VALUES ($1, $2)",
                    version,
                    checksum,
                )
            applied_now.append(version)

        return applied_now
    finally:
        await conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    applied = asyncio.run(apply_migrations(settings.DATABASE_URL))
    print(f"Applied migrations: {applied}")
