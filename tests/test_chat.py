from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.ai.llm_factory import generate_dynamic_follow_ups
from app.ai.safety import build_medical_system_prompt, detect_emergency_symptoms
from app.database import Base, get_db
from app.main import app
from app.models.kb import KnowledgeBaseVersion
from app.models.patient import PatientProfile
from app.routes.chat import get_llm_factory, get_vision_llm_factory
from app.routes.kb import get_kb_embedder, get_kb_vector_store


class FakeStreamingLLM:
    """Deterministic fake LangChain model yielding medical tokens without API keys."""

    def __init__(self) -> None:
        self.received_messages = []

    async def astream(self, messages):
        self.received_messages = messages
        for chunk in ["Stay ", "hydrated ", "and ", "consult a doctor."]:
            yield SimpleNamespace(content=chunk)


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


def test_emergency_detection_and_patient_memory_prompt() -> None:
    is_emerg, msg = detect_emergency_symptoms("I have severe chest pain and difficulty breathing")
    assert is_emerg is True
    assert msg is not None and "emergency" in msg.lower()

    is_safe, _ = detect_emergency_symptoms("What are common side effects of vitamin D?")
    assert is_safe is False

    profile = PatientProfile(
        allergies=["Penicillin"],
        chronic_conditions=["Asthma"],
        current_medications=["Albuterol"],
        memory_enabled=True,
    )
    prompt_with_mem = build_medical_system_prompt(profile=profile, is_emergency=False)
    assert "Penicillin" in prompt_with_mem
    assert "Asthma" in prompt_with_mem

    profile.memory_enabled = False
    prompt_without_mem = build_medical_system_prompt(profile=profile, is_emergency=False)
    assert "Penicillin" not in prompt_without_mem
    assert "disabled" in prompt_without_mem.lower()


@pytest.mark.asyncio
async def test_conversation_crud_streaming_and_regenerate() -> None:
    engine = await _setup_test_db()
    fake_llm = FakeStreamingLLM()
    app.dependency_overrides[get_llm_factory] = lambda: (lambda: fake_llm)
    app.dependency_overrides[get_kb_vector_store] = lambda: SimpleNamespace(is_configured=False)

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            reg = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "chatpatient@example.com",
                    "full_name": "Rohan Verma",
                    "password": "Password123!",
                },
            )
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

            # Create conversation
            created = await client.post(
                "/api/v1/chat/conversations",
                headers=headers,
                json={},
            )
            assert created.status_code == 201
            conv_id = created.json()["id"]
            assert created.json()["title"] == "New Medical Chat"

            # Stream a message
            stream_res = await client.post(
                f"/api/v1/chat/conversations/{conv_id}/stream",
                headers=headers,
                json={"content": "What causes mild seasonal allergies?"},
            )
            assert stream_res.status_code == 200
            sse_text = stream_res.text
            assert "event: meta" in sse_text
            assert "event: token" in sse_text
            assert "event: done" in sse_text
            assert "consult a doctor." in sse_text

            # Auto-titled conversation appears in list
            listed = await client.get("/api/v1/chat/conversations", headers=headers)
            assert listed.status_code == 200
            assert listed.json()[0]["title"].startswith("What causes mild seasonal")

            # Fetch persisted messages
            msgs = await client.get(
                f"/api/v1/chat/conversations/{conv_id}/messages", headers=headers
            )
            assert msgs.status_code == 200
            assert len(msgs.json()) == 2
            assistant_msg_id = msgs.json()[1]["id"]

            # Regenerate assistant reply
            regen = await client.post(
                f"/api/v1/chat/messages/{assistant_msg_id}/regenerate",
                headers=headers,
            )
            assert regen.status_code == 200
            assert "event: done" in regen.text

            # Attach a report file directly in chat and stream
            file_stream = await client.post(
                f"/api/v1/chat/conversations/{conv_id}/stream-file",
                headers=headers,
                data={"content": "Summarize this lab result"},
                files={
                    "file": (
                        "quick_lab.txt",
                        b"HbA1c: 6.7 percent high",
                        "text/plain",
                    )
                },
            )
            assert file_stream.status_code == 200
            assert "event: done" in file_stream.text
            assert "6.7 percent high" in fake_llm.received_messages[-1].content

            # Rename & Delete conversation
            renamed = await client.patch(
                f"/api/v1/chat/conversations/{conv_id}",
                headers=headers,
                json={"title": "Allergy Questions"},
            )
            assert renamed.status_code == 200
            assert renamed.json()["title"] == "Allergy Questions"

            deleted = await client.delete(
                f"/api/v1/chat/conversations/{conv_id}", headers=headers
            )
            assert deleted.status_code == 204
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_dynamic_follow_ups_and_fallback() -> None:
    class FakeFollowUpLLM:
        def __init__(self, reply: str) -> None:
            self._reply = reply

        async def ainvoke(self, _messages):
            return SimpleNamespace(content=self._reply)

    dynamic = await generate_dynamic_follow_ups(
        model=FakeFollowUpLLM(
            '```json\n["How long does tension headache last?", "Can dehydration cause headaches?", "When should I see a doctor?"]\n```'
        ),
        user_message="Why do I get afternoon headaches?",
        assistant_reply="Tension and dehydration are common triggers.",
        is_emergency=False,
    )
    assert dynamic == [
        "How long does tension headache last?",
        "Can dehydration cause headaches?",
        "When should I see a doctor?",
    ]

    fallback = await generate_dynamic_follow_ups(
        model=FakeFollowUpLLM("not valid json"),
        user_message="Why do I get afternoon headaches?",
        assistant_reply="...",
        is_emergency=False,
    )
    assert len(fallback) == 3

    emergency_follow_ups = await generate_dynamic_follow_ups(
        model=FakeFollowUpLLM('["Ignored question?"]'),
        user_message="I have chest pain",
        assistant_reply="Seek immediate emergency care.",
        is_emergency=True,
    )
    assert "ambulance" in emergency_follow_ups[0].lower()


@pytest.mark.asyncio
async def test_stream_chat_with_medical_image_and_validation() -> None:
    engine = await _setup_test_db()
    fake_vision_llm = FakeStreamingLLM()
    app.dependency_overrides[get_vision_llm_factory] = lambda: (lambda: fake_vision_llm)
    app.dependency_overrides[get_kb_vector_store] = lambda: SimpleNamespace(is_configured=False)

    # Minimal valid 1x1 PNG header + bytes
    valid_png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
        b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            reg = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "visionpatient@example.com",
                    "full_name": "Asha Nair",
                    "password": "Password123!",
                },
            )
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

            created = await client.post(
                "/api/v1/chat/conversations",
                headers=headers,
                json={},
            )
            conv_id = created.json()["id"]

            # Reject fake PNG (invalid magic bytes)
            bad_res = await client.post(
                f"/api/v1/chat/conversations/{conv_id}/stream-image",
                headers=headers,
                data={"content": "What is this?"},
                files={"file": ("fake.png", b"not-a-real-image", "image/png")},
            )
            assert bad_res.status_code == 400

            # Stream valid PNG observation
            ok_res = await client.post(
                f"/api/v1/chat/conversations/{conv_id}/stream-image",
                headers=headers,
                data={"content": "Please observe this skin rash photo."},
                files={"file": ("rash_photo.png", valid_png, "image/png")},
            )
            assert ok_res.status_code == 200
            assert "event: done" in ok_res.text

            # Verify multimodal message + non-diagnostic safety prompt sent to vision LLM
            system_msg = fake_vision_llm.received_messages[0].content
            assert "visual observations only" in system_msg.lower()
            human_content = fake_vision_llm.received_messages[-1].content
            assert isinstance(human_content, list)
            assert human_content[0]["type"] == "text"
            assert "skin rash" in human_content[0]["text"]
            assert human_content[1]["type"] == "image_url"
            assert human_content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_stream_image_pattern1_vision_to_rag_citations() -> None:
    engine = await _setup_test_db()
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    # Seed an active KnowledgeBaseVersion so retrieve_medical_context queries Pinecone
    async with session_factory() as session:
        session.add(
            KnowledgeBaseVersion(
                version_label="v1",
                status="active",
                pinecone_namespace="kb_v1",
                is_active=True,
            )
        )
        await session.commit()

    class FakePattern1VisionLLM:
        def __init__(self) -> None:
            self.ainvoke_calls = []
            self.received_messages = []

        async def ainvoke(self, messages):
            self.ainvoke_calls.append(messages)
            # First ainvoke is Pattern 1 keyword extraction (contains image_url),
            # second is generate_dynamic_follow_ups (text only).
            last_content = messages[-1].content
            if isinstance(last_content, list):
                return SimpleNamespace(content="ibuprofen 400mg NSAID hypertension caution")
            return SimpleNamespace(content='["Should I check with my doctor before taking NSAIDs?"]')

        async def astream(self, messages):
            self.received_messages = messages
            yield SimpleNamespace(content="Visible ibuprofen label noted [1].")

    class FakeCaptureEmbedder:
        def __init__(self) -> None:
            self.queries: list[str] = []

        async def embed_query(self, text: str) -> list[float]:
            self.queries.append(text)
            return [0.2] * 384

    class FakeCaptureStore:
        is_configured = True

        async def query_namespace(self, *, namespace: str, vector: list[float], top_k: int):
            assert namespace == "kb_v1"
            return [
                {
                    "id": "chunk-1",
                    "score": 0.89,
                    "metadata": {
                        "doc_id": "doc-1",
                        "document_title": "Hypertension & NSAID Safety",
                        "source_name": "hypertension_and_nsaid_safety.pdf",
                        "page": 2,
                        "text": "NSAIDs such as ibuprofen may raise blood pressure.",
                    },
                }
            ]

    fake_vision = FakePattern1VisionLLM()
    fake_embedder = FakeCaptureEmbedder()
    fake_store = FakeCaptureStore()

    async def override_get_db():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_vision_llm_factory] = lambda: (lambda: fake_vision)
    app.dependency_overrides[get_kb_embedder] = lambda: fake_embedder
    app.dependency_overrides[get_kb_vector_store] = lambda: fake_store

    valid_png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
        b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            reg = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "pattern1@example.com",
                    "full_name": "Meera Patel",
                    "password": "Password123!",
                },
            )
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            created = await client.post("/api/v1/chat/conversations", headers=headers, json={})
            conv_id = created.json()["id"]

            # Upload image with NO text typed to prove Pattern 1 still retrieves KB RAG
            res = await client.post(
                f"/api/v1/chat/conversations/{conv_id}/stream-image",
                headers=headers,
                data={"content": ""},
                files={"file": ("bottle.png", valid_png, "image/png")},
            )
            assert res.status_code == 200
            assert "Hypertension & NSAID Safety" in res.text
            assert any("ibuprofen 400mg NSAID" in q for q in fake_embedder.queries)
            assert "NSAIDs such as ibuprofen may raise blood pressure." in (
                fake_vision.received_messages[0].content
            )
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
