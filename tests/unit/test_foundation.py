import logging
from pathlib import Path

import pytest
from fastapi import APIRouter
from httpx import ASGITransport, AsyncClient

from app.api.dependencies import get_db_pool, get_redis_manager
from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.core.logging import RequestContextAndPHIFilter, redact_sensitive_data
from app.db.migrator import compute_checksum, discover_migrations
from app.main import create_app


class FakePool:
    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy

    async def ping(self) -> bool:
        return self.healthy


class FakeRedis:
    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy

    async def ping(self) -> bool:
        return self.healthy


def _make_test_settings() -> Settings:
    return Settings(
        APP_NAME="MediGPT Test API",
        APP_ENV="test",
        JWT_SECRET_KEY="test-secret-key-at-least-32-characters-long",
        DATABASE_URL="postgresql://medigpt:test@localhost:5432/medigpt_test",
        REDIS_URL="redis://localhost:6379/1",
    )


@pytest.mark.asyncio
async def test_health_endpoint_returns_healthy_when_dependencies_up() -> None:
    app = create_app(_make_test_settings())
    app.dependency_overrides[get_db_pool] = lambda: FakePool(healthy=True)
    app.dependency_overrides[get_redis_manager] = lambda: FakeRedis(healthy=True)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        res = await client.get("/api/v1/health")

    assert res.status_code == 200
    body = res.json()
    assert body["success"] is True
    assert body["status"] == "healthy"
    assert body["dependencies"] == {"postgres": "up", "redis": "up"}
    assert "X-Request-ID" in res.headers


@pytest.mark.asyncio
async def test_health_endpoint_returns_503_when_dependency_down() -> None:
    app = create_app(_make_test_settings())
    app.dependency_overrides[get_db_pool] = lambda: FakePool(healthy=False)
    app.dependency_overrides[get_redis_manager] = lambda: FakeRedis(healthy=True)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        res = await client.get("/api/v1/health")

    assert res.status_code == 503
    body = res.json()
    assert body["success"] is False
    assert body["status"] == "degraded"
    assert body["dependencies"] == {"postgres": "down", "redis": "up"}


@pytest.mark.asyncio
async def test_centralized_exception_handler_format() -> None:
    app = create_app(_make_test_settings())
    test_router = APIRouter()

    @test_router.get("/boom")
    async def boom() -> None:
        raise NotFoundError("Patient record missing")

    app.include_router(test_router, prefix="/api/v1")

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        res = await client.get("/api/v1/boom", headers={"X-Request-ID": "req-123"})

    assert res.status_code == 404
    body = res.json()
    assert body["success"] is False
    assert body["error"]["code"] == "NOT_FOUND"
    assert body["error"]["message"] == "Patient record missing"
    assert body["error"]["request_id"] == "req-123"


def test_phi_and_secret_redaction() -> None:
    payload = {
        "email": "patient@example.com",
        "password": "super-secret-password",
        "medical_history_notes": "Type 2 diabetes",
        "nested": {"access_token": "jwt-token-value"},
    }
    redacted = redact_sensitive_data(payload)
    assert redacted["email"] == "***@example.com"
    assert redacted["password"] == "[REDACTED]"
    assert redacted["medical_history_notes"] == "[REDACTED]"
    assert redacted["nested"]["access_token"] == "[REDACTED]"

    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="User john.doe@clinic.org failed login",
        args=(),
        exc_info=None,
    )
    assert RequestContextAndPHIFilter().filter(record) is True
    assert "john.doe@clinic.org" not in str(record.msg)
    assert "***@clinic.org" in str(record.msg)


def test_migration_discovery_and_checksum() -> None:
    migrations_dir = Path(__file__).resolve().parents[2] / "migrations"
    files = discover_migrations(migrations_dir)
    names = [f.name for f in files]
    assert "000_schema_migrations.sql" in names
    assert "001_init_extensions.sql" in names
    assert compute_checksum("SELECT 1;") == compute_checksum("SELECT 1;")
