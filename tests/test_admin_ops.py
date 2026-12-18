from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.database import Base, get_db
from app.main import app
from app.models.user import User
from app.routes.chat import get_llm_factory
from app.routes.kb import get_kb_vector_store
from app.routes.voice import (
    get_audio_storage,
    get_voice_llm_factory,
    get_voice_stt_fn,
    get_voice_tts_fn,
)
from app.security import create_access_token, hash_password


class FakeUsageStreamingLLM:
    async def astream(self, _messages):
        yield SimpleNamespace(
            content="Please monitor symptoms and hydrate well.",
            usage_metadata={"input_tokens": 120, "output_tokens": 35},
        )

    async def ainvoke(self, _messages):
        return SimpleNamespace(content="Hydrate and consult a doctor if symptoms persist.")


class _FakeAudioStorage:
    def __init__(self) -> None:
        self.items: dict[str, bytes] = {}

    async def put_audio(self, *, key: str, data: bytes, content_type: str) -> str:
        _ = content_type
        self.items[key] = data
        return "local"

    async def get_audio(self, *, key: str, backend: str) -> bytes | None:
        _ = backend
        return self.items.get(key)

    async def delete_audio(self, *, key: str, backend: str) -> None:
        _ = backend
        self.items.pop(key, None)


async def _setup_test_db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_db():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    return engine, session_factory


@pytest.mark.asyncio
async def test_usage_logging_and_admin_revenue_analytics() -> None:
    engine, session_factory = await _setup_test_db()
    fake_llm = FakeUsageStreamingLLM()

    async def fake_stt(*, audio_bytes: bytes, filename: str, language: str = "auto"):
        assert len(audio_bytes) > 0
        return "Why do I have mild fever?", "en"

    async def fake_tts(*, text: str, language_code: str):
        return b"ID3fakemp3", "audio/mpeg", "mp3", "en-US-JennyNeural"

    app.dependency_overrides[get_llm_factory] = lambda: (lambda: fake_llm)
    app.dependency_overrides[get_voice_llm_factory] = lambda: (lambda: fake_llm)
    app.dependency_overrides[get_kb_vector_store] = lambda: SimpleNamespace(is_configured=False)
    app.dependency_overrides[get_voice_stt_fn] = lambda: fake_stt
    app.dependency_overrides[get_voice_tts_fn] = lambda: fake_tts
    app.dependency_overrides[get_audio_storage] = lambda: _FakeAudioStorage()

    try:
        async with session_factory() as db:
            admin_user = User(
                email="analyticsadmin@example.com",
                full_name="Analytics Admin",
                password_hash=hash_password("AdminPass123!"),
                role="admin",
                permissions={"ai_config:manage": True},
                is_active=True,
            )
            restricted_admin = User(
                email="kbadmin@example.com",
                full_name="KB Admin",
                password_hash=hash_password("AdminPass123!"),
                role="admin",
                permissions={"kb:manage": True, "ai_config:manage": False},
                is_active=True,
            )
            db.add_all([admin_user, restricted_admin])
            await db.commit()
            await db.refresh(admin_user)
            await db.refresh(restricted_admin)

        admin_headers = {
            "Authorization": f"Bearer {create_access_token(str(admin_user.id), 'admin')}"
        }
        restricted_headers = {
            "Authorization": f"Bearer {create_access_token(str(restricted_admin.id), 'admin')}"
        }

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            denied = await client.get(
                "/api/v1/admin/analytics/usage?days=30",
                headers=restricted_headers,
            )
            assert denied.status_code == 403

            reg = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "patientanalytics@example.com",
                    "full_name": "Patient One",
                    "password": "PatientPassword123!",
                },
            )
            assert reg.status_code == 201
            patient_headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

            conv_res = await client.post(
                "/api/v1/chat/conversations",
                headers=patient_headers,
                json={},
            )
            assert conv_res.status_code == 201
            conv_id = conv_res.json()["id"]

            stream_res = await client.post(
                f"/api/v1/chat/conversations/{conv_id}/stream",
                headers=patient_headers,
                json={"content": "What should I do for mild dehydration?"},
            )
            assert stream_res.status_code == 200

            voice_sess = await client.post(
                "/api/v1/voice/sessions",
                headers=patient_headers,
                json={"preferred_language": "auto"},
            )
            assert voice_sess.status_code == 201
            sess_id = voice_sess.json()["id"]

            turn_res = await client.post(
                f"/api/v1/voice/sessions/{sess_id}/turns",
                headers=patient_headers,
                files={"audio": ("question.webm", b"fake-audio-payload-1234", "audio/webm")},
                data={"language": "auto"},
            )
            assert turn_res.status_code == 201

            analytics = await client.get(
                "/api/v1/admin/analytics/usage?days=30&plan_price_usd=29",
                headers=admin_headers,
            )
            assert analytics.status_code == 200
            data = analytics.json()

            assert data["total_requests"] == 4
            assert data["error_requests"] == 0
            assert data["active_patients"] == 1
            assert data["monthly_plan_price_usd"] == pytest.approx(29.0)
            assert data["estimated_monthly_revenue_usd"] == pytest.approx(29.0)
            assert data["total_ai_cost_usd"] > 0
            assert data["estimated_net_margin_usd"] == pytest.approx(
                round(29.0 - data["total_ai_cost_usd"], 4), abs=1e-4
            )

            features = {item["feature"] for item in data["by_feature"]}
            assert features == {"chat", "voice_stt", "voice_llm", "voice_tts"}
            assert len(data["by_model"]) >= 3
            assert len(data["daily_series"]) == 1
            assert len(data["recent_logs"]) == 4
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
