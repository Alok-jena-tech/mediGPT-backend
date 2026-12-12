import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.database import Base, get_db
from app.main import app


async def _setup_test_db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_db():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    return engine


@pytest.mark.asyncio
async def test_patient_profile_crud_and_memory_toggle() -> None:
    engine = await _setup_test_db()
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Unauthenticated access blocked
            unauth = await client.get("/api/v1/patient/profile")
            assert unauth.status_code == 401

            # Register patient
            reg = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "meera@example.com",
                    "full_name": "Meera Nair",
                    "password": "Password123!",
                },
            )
            token = reg.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            # First GET auto-creates clean default profile
            initial = await client.get("/api/v1/patient/profile", headers=headers)
            assert initial.status_code == 200
            assert initial.json()["memory_enabled"] is True
            assert initial.json()["allergies"] == []

            # PUT updates demographics, cleans duplicate/blank tags, and computes age
            updated = await client.put(
                "/api/v1/patient/profile",
                headers=headers,
                json={
                    "date_of_birth": "1995-05-15",
                    "biological_sex": "female",
                    "blood_group": "o+",
                    "height_cm": 162,
                    "weight_kg": 58.5,
                    "allergies": [" Penicillin ", "penicillin", "", "Peanuts"],
                    "chronic_conditions": ["Asthma"],
                    "current_medications": ["Albuterol inhaler"],
                    "medical_history_notes": "Mild childhood asthma.",
                    "preferred_language": "en",
                    "memory_enabled": True,
                },
            )
            assert updated.status_code == 200
            body = updated.json()
            assert body["blood_group"] == "O+"
            assert body["allergies"] == ["Penicillin", "Peanuts"]
            assert body["age_years"] is not None and body["age_years"] >= 25

            # PATCH toggles AI memory cleanly
            toggled = await client.patch(
                "/api/v1/patient/memory-preference",
                headers=headers,
                json={"memory_enabled": False},
            )
            assert toggled.status_code == 200
            assert toggled.json()["memory_enabled"] is False
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
