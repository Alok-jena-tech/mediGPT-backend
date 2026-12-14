from types import SimpleNamespace
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.models.user import User
from app.rag.indexer import index_document_into_kb
from app.routes.chat import get_llm_factory
from app.routes.kb import get_kb_embedder, get_kb_indexer, get_kb_vector_store
from app.security import create_access_token, hash_password


class FakeEmbedder:
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [0.1] * 384


class FakeVectorStore:
    def __init__(self) -> None:
        self.namespaces: dict[str, list[dict]] = {}

    @property
    def is_configured(self) -> bool:
        return True

    async def upsert_chunks(self, *, namespace: str, records: list[dict]) -> None:
        bucket = self.namespaces.setdefault(namespace, [])
        bucket.extend(records)

    async def query_namespace(
        self, *, namespace: str, vector: list[float], top_k: int
    ) -> list[dict]:
        bucket = self.namespaces.get(namespace, [])[:top_k]
        return [
            {
                "id": rec["id"],
                "score": 0.91,
                "metadata": rec["metadata"],
            }
            for rec in bucket
        ]

    async def delete_document_vectors(self, *, namespace: str, document_id: str) -> None:
        if namespace in self.namespaces:
            self.namespaces[namespace] = [
                rec
                for rec in self.namespaces[namespace]
                if rec["metadata"].get("doc_id") != document_id
            ]

    async def delete_namespace(self, *, namespace: str) -> None:
        self.namespaces.pop(namespace, None)


class FakeStreamingRAGLLM:
    def __init__(self) -> None:
        self.received_messages = []

    async def astream(self, messages):
        self.received_messages = messages
        yield SimpleNamespace(content="Based on the clinical guideline [1], HbA1c reflects blood glucose.")


@pytest.mark.asyncio
async def test_kb_versioning_indexing_and_chat_rag_citations(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "KB_UPLOAD_DIR", str(tmp_path / "kb_uploads"))

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    fake_embedder = FakeEmbedder()
    fake_store = FakeVectorStore()
    fake_llm = FakeStreamingRAGLLM()

    async def override_get_db():
        async with session_factory() as session:
            yield session

    async def override_indexer(document_id: UUID) -> None:
        await index_document_into_kb(
            document_id=document_id,
            session_factory=session_factory,
            embedder=fake_embedder,
            vector_store=fake_store,
        )

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_kb_embedder] = lambda: fake_embedder
    app.dependency_overrides[get_kb_vector_store] = lambda: fake_store
    app.dependency_overrides[get_kb_indexer] = lambda: override_indexer
    app.dependency_overrides[get_llm_factory] = lambda: (lambda: fake_llm)

    try:
        async with session_factory() as db:
            admin = User(
                email="kbadmin@example.com",
                full_name="KB Admin",
                password_hash=hash_password("AdminPass123!"),
                role="admin",
                permissions={"kb:manage": True},
            )
            patient = User(
                email="ragpatient@example.com",
                full_name="Meera Patel",
                password_hash=hash_password("PatientPass123!"),
                role="patient",
                permissions={},
            )
            db.add_all([admin, patient])
            await db.commit()
            await db.refresh(admin)
            await db.refresh(patient)

            admin_headers = {
                "Authorization": f"Bearer {create_access_token(str(admin.id), 'admin')}"
            }
            patient_headers = {
                "Authorization": f"Bearer {create_access_token(str(patient.id), 'patient')}"
            }

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            # 1. Patient cannot access admin KB endpoints
            denied = await client.get("/api/v1/kb/versions", headers=patient_headers)
            assert denied.status_code == 403

            # 2. Admin creates KB v1
            v1_res = await client.post(
                "/api/v1/kb/versions",
                headers=admin_headers,
                json={"version_label": "v1.0", "description": "Initial diabetes guidelines"},
            )
            assert v1_res.status_code == 201
            v1_id = v1_res.json()["id"]
            assert v1_res.json()["is_active"] is False

            # Cannot activate empty KB version without indexed documents
            empty_act = await client.post(
                f"/api/v1/kb/versions/{v1_id}/activate", headers=admin_headers
            )
            assert empty_act.status_code == 400

            # 3. Upload guideline file into v1 (runs BackgroundTasks indexer inline in ASGI)
            upload_res = await client.post(
                f"/api/v1/kb/versions/{v1_id}/documents",
                headers=admin_headers,
                data={
                    "title": "ADA Diabetes Monitoring Guide",
                    "source_name": "ADA Standards 2025",
                    "category": "Endocrinology",
                },
                files={
                    "file": (
                        "ada_hba1c.txt",
                        b"HbA1c measures average blood glucose over 2 to 3 months. Many adults target under 7.0 percent.",
                        "text/plain",
                    )
                },
            )
            assert upload_res.status_code == 201
            doc_id = upload_res.json()["id"]

            docs_list = await client.get(
                f"/api/v1/kb/versions/{v1_id}/documents", headers=admin_headers
            )
            assert docs_list.status_code == 200
            assert docs_list.json()[0]["status"] == "indexed"
            assert docs_list.json()[0]["chunk_count"] >= 1

            # 4. Activate v1 and test preview query
            act_res = await client.post(
                f"/api/v1/kb/versions/{v1_id}/activate", headers=admin_headers
            )
            assert act_res.status_code == 200
            assert act_res.json()["is_active"] is True

            preview_res = await client.post(
                "/api/v1/kb/query-preview",
                headers=admin_headers,
                json={"query": "What does HbA1c measure?", "top_k": 3},
            )
            assert preview_res.status_code == 200
            assert preview_res.json()["version_label"] == "v1.0"
            assert len(preview_res.json()["matches"]) == 1
            assert preview_res.json()["matches"][0]["source_name"] == "ADA Standards 2025"

            # 5. Patient chat retrieves RAG context + returns citations
            conv = await client.post(
                "/api/v1/chat/conversations", headers=patient_headers, json={}
            )
            conv_id = conv.json()["id"]
            stream = await client.post(
                f"/api/v1/chat/conversations/{conv_id}/stream",
                headers=patient_headers,
                json={"content": "What does HbA1c measure?"},
            )
            assert stream.status_code == 200
            assert "ADA Diabetes Monitoring Guide" in stream.text
            assert "ADA Standards 2025" in fake_llm.received_messages[0].content

            # Verify citations persisted on DB message
            msgs = await client.get(
                f"/api/v1/chat/conversations/{conv_id}/messages", headers=patient_headers
            )
            assert msgs.status_code == 200
            assert len(msgs.json()[1]["citations"]) == 1
            assert msgs.json()[1]["citations"][0]["index"] == 1

            # 6. Create & activate v2 -> v1 becomes archived and can be deleted cleanly
            v2_res = await client.post(
                "/api/v1/kb/versions",
                headers=admin_headers,
                json={"version_label": "v2.0"},
            )
            v2_id = v2_res.json()["id"]
            v2_upload = await client.post(
                f"/api/v1/kb/versions/{v2_id}/documents",
                headers=admin_headers,
                data={"title": "Updated Guideline"},
                files={"file": ("v2.txt", b"Updated blood pressure threshold notes.", "text/plain")},
            )
            assert v2_upload.status_code == 201
            act_v2 = await client.post(
                f"/api/v1/kb/versions/{v2_id}/activate", headers=admin_headers
            )
            assert act_v2.status_code == 200

            del_doc = await client.delete(
                f"/api/v1/kb/documents/{doc_id}", headers=admin_headers
            )
            assert del_doc.status_code == 204

            del_v1 = await client.delete(
                f"/api/v1/kb/versions/{v1_id}", headers=admin_headers
            )
            assert del_v1.status_code == 204
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
