from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.ai.voice_assistant import END_CONVERSATION_TAG, detect_stop_intent
from app.database import Base, get_db
from app.main import app
from app.routes.kb import get_kb_vector_store
from app.routes.voice import get_voice_llm_factory, get_voice_stt_fn, get_voice_tts_fn
from app.storage.audio_storage import get_audio_storage


class FakeLocalAudioStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    async def put_audio(self, *, key: str, data: bytes, content_type: str) -> str:
        self.objects[key] = data
        return "local"

    async def get_audio(self, *, key: str, backend: str) -> bytes | None:
        return self.objects.get(key)

    async def delete_audio(self, *, key: str, backend: str) -> None:
        self.objects.pop(key, None)


class FakeVoiceLLM:
    def __init__(self) -> None:
        self.received_messages = []

    async def ainvoke(self, messages):
        self.received_messages = messages
        return SimpleNamespace(
            content="सिरदर्द के लिए पर्याप्त पानी पिएं और आराम करें। यदि तेज दर्द हो तो डॉक्टर से मिलें।"
        )


@pytest.mark.asyncio
async def test_multilingual_voice_session_stt_ai_tts_and_cleanup() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    fake_storage = FakeLocalAudioStorage()
    fake_llm = FakeVoiceLLM()

    async def override_get_db():
        async with session_factory() as session:
            yield session

    async def fake_stt(*, audio_bytes: bytes, filename: str, language: str):
        assert len(audio_bytes) > 0
        return "मुझे कल से हल्का सिरदर्द है", "hi"

    async def fake_tts(*, text: str, language_code: str):
        assert language_code == "hi"
        return b"ID3fake-mp3-bytes", "audio/mpeg", "mp3", "hi-IN-SwaraNeural"

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_voice_llm_factory] = lambda: (lambda: fake_llm)
    app.dependency_overrides[get_kb_vector_store] = lambda: SimpleNamespace(is_configured=False)
    app.dependency_overrides[get_audio_storage] = lambda: fake_storage
    app.dependency_overrides[get_voice_stt_fn] = lambda: fake_stt
    app.dependency_overrides[get_voice_tts_fn] = lambda: fake_tts

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            reg1 = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "voice1@example.com",
                    "full_name": "Priya Sharma",
                    "password": "Password123!",
                },
            )
            headers1 = {"Authorization": f"Bearer {reg1.json()['access_token']}"}

            reg2 = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "voice2@example.com",
                    "full_name": "Other User",
                    "password": "Password123!",
                },
            )
            headers2 = {"Authorization": f"Bearer {reg2.json()['access_token']}"}

            # Language catalog
            langs = await client.get("/api/v1/voice/languages")
            assert langs.status_code == 200
            assert any(item["code"] == "hi" for item in langs.json())

            # Create session
            created = await client.post(
                "/api/v1/voice/sessions",
                headers=headers1,
                json={"preferred_language": "auto"},
            )
            assert created.status_code == 201
            session_id = created.json()["id"]

            # Submit recorded browser webm audio
            turn_res = await client.post(
                f"/api/v1/voice/sessions/{session_id}/turns",
                headers=headers1,
                data={"language": "auto"},
                files={
                    "audio": ("mic_input.webm", b"webm-fake-audio-bytes", "audio/webm")
                },
            )
            assert turn_res.status_code == 201
            turn = turn_res.json()
            assert turn["detected_language"] == "hi"
            assert turn["storage_backend"] == "local"
            assert turn["tts_voice"] == "hi-IN-SwaraNeural"
            assert "सिरदर्द" in turn["transcript"]
            assert turn["user_audio_url"].endswith("/audio/user")
            assert turn["assistant_audio_url"].endswith("/audio/assistant")
            assert turn["assistant_audio_b64"].startswith("data:audio/mpeg;base64,")
            assert len(fake_storage.objects) == 2

            # Verify system prompt asked LLM to respond in Hindi
            assert "Hindi" in fake_llm.received_messages[0].content

            # Fetch session list & turns history
            sessions_res = await client.get("/api/v1/voice/sessions", headers=headers1)
            assert sessions_res.status_code == 200
            assert sessions_res.json()[0]["turn_count"] == 1

            turns_res = await client.get(
                f"/api/v1/voice/sessions/{session_id}/turns", headers=headers1
            )
            assert turns_res.status_code == 200
            assert len(turns_res.json()) == 1

            # Owner can stream both user & assistant audio; another user gets 404
            audio_ok = await client.get(
                f"/api/v1{turn['assistant_audio_url']}", headers=headers1
            )
            assert audio_ok.status_code == 200
            assert audio_ok.content == b"ID3fake-mp3-bytes"

            audio_forbidden = await client.get(
                f"/api/v1{turn['assistant_audio_url']}", headers=headers2
            )
            assert audio_forbidden.status_code == 404

            # Delete session cleans up stored audio files
            del_res = await client.delete(
                f"/api/v1/voice/sessions/{session_id}", headers=headers1
            )
            assert del_res.status_code == 204
            assert len(fake_storage.objects) == 0
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


def test_detect_stop_intent_multilingual() -> None:
    assert detect_stop_intent("Let's stop our conversation now.") is True
    assert detect_stop_intent("चलो बातचीत बंद करते हैं") is True
    assert detect_stop_intent("Gracias, terminar la conversación") is True
    assert detect_stop_intent("Should I stop taking ibuprofen?") is False
    assert detect_stop_intent("How do I stop chest pain?") is False


@pytest.mark.asyncio
async def test_voice_stop_command_ends_handsfree_session() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    fake_storage = FakeLocalAudioStorage()

    class FakeGoodbyeLLM:
        async def ainvoke(self, _messages):
            return SimpleNamespace(
                content=f"ठीक है, हम बातचीत यहीं समाप्त करते हैं। अपना ख्याल रखें! {END_CONVERSATION_TAG}"
            )

    async def override_get_db():
        async with session_factory() as session:
            yield session

    async def fake_stt(*, audio_bytes: bytes, filename: str, language: str):
        return "अब बातचीत बंद करते हैं", "hi"

    async def fake_tts(*, text: str, language_code: str):
        assert END_CONVERSATION_TAG not in text
        return b"ID3bye", "audio/mpeg", "mp3", "hi-IN-SwaraNeural"

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_voice_llm_factory] = lambda: (lambda: FakeGoodbyeLLM())
    app.dependency_overrides[get_kb_vector_store] = lambda: SimpleNamespace(is_configured=False)
    app.dependency_overrides[get_audio_storage] = lambda: fake_storage
    app.dependency_overrides[get_voice_stt_fn] = lambda: fake_stt
    app.dependency_overrides[get_voice_tts_fn] = lambda: fake_tts

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            reg = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "voicestop@example.com",
                    "full_name": "Kabir Joshi",
                    "password": "Password123!",
                },
            )
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            created = await client.post("/api/v1/voice/sessions", headers=headers, json={})
            session_id = created.json()["id"]

            turn_res = await client.post(
                f"/api/v1/voice/sessions/{session_id}/turns",
                headers=headers,
                data={"language": "auto"},
                files={"audio": ("stop.webm", b"fake-audio", "audio/webm")},
            )
            assert turn_res.status_code == 201
            payload = turn_res.json()
            assert payload["should_end_session"] is True
            assert END_CONVERSATION_TAG not in payload["assistant_text"]
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
