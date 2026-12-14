import asyncio
import logging
from typing import Any, Protocol

from fastapi import HTTPException, status

from app.config import settings

logger = logging.getLogger(__name__)

EMBEDDING_DIMENSION = 384


class VectorStoreProtocol(Protocol):
    """Interface for Pinecone vector operations (real SDK or test fake)."""

    @property
    def is_configured(self) -> bool: ...

    async def upsert_chunks(
        self,
        *,
        namespace: str,
        records: list[dict[str, Any]],
    ) -> None: ...

    async def query_namespace(
        self,
        *,
        namespace: str,
        vector: list[float],
        top_k: int,
    ) -> list[dict[str, Any]]: ...

    async def delete_document_vectors(
        self,
        *,
        namespace: str,
        document_id: str,
    ) -> None: ...

    async def delete_namespace(self, *, namespace: str) -> None: ...


class PineconeVectorStore:
    """Manages serverless Pinecone index creation, namespace upserts, and queries."""

    def __init__(self) -> None:
        self.api_key = settings.PINECONE_API_KEY.strip()
        self.index_name = settings.PINECONE_INDEX_NAME.strip() or "medigpt-kb"
        self.cloud = settings.PINECONE_CLOUD.strip() or "aws"
        self.region = settings.PINECONE_REGION.strip() or "us-east-1"

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _require_configured(self) -> None:
        if not self.is_configured:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="PINECONE_API_KEY is not configured in backend/.env yet.",
            )

    def _get_index_sync(self):
        from pinecone import Pinecone, ServerlessSpec

        self._require_configured()
        pc = Pinecone(api_key=self.api_key)
        if not pc.has_index(self.index_name):
            logger.info("Creating Pinecone serverless index '%s'", self.index_name)
            pc.create_index(
                name=self.index_name,
                dimension=EMBEDDING_DIMENSION,
                metric="cosine",
                spec=ServerlessSpec(cloud=self.cloud, region=self.region),
            )
        return pc.Index(self.index_name)

    def _upsert_sync(self, namespace: str, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        index = self._get_index_sync()
        batch_size = 100
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            index.upsert(vectors=batch, namespace=namespace)

    def _query_sync(
        self, namespace: str, vector: list[float], top_k: int
    ) -> list[dict[str, Any]]:
        if not self.is_configured:
            return []
        index = self._get_index_sync()
        res = index.query(
            namespace=namespace,
            vector=vector,
            top_k=top_k,
            include_metadata=True,
        )
        matches = getattr(res, "matches", None) or []
        results: list[dict[str, Any]] = []
        for match in matches:
            metadata = getattr(match, "metadata", None) or {}
            score = float(getattr(match, "score", 0.0) or 0.0)
            results.append({"id": getattr(match, "id", ""), "score": score, "metadata": metadata})
        return results

    def _get_existing_index_sync(self):
        from pinecone import Pinecone

        if not self.is_configured:
            return None
        pc = Pinecone(api_key=self.api_key)
        if not pc.has_index(self.index_name):
            return None
        return pc.Index(self.index_name)

    def _delete_doc_sync(self, namespace: str, document_id: str) -> None:
        try:
            index = self._get_existing_index_sync()
            if index is None:
                return
            index.delete(filter={"doc_id": {"$eq": document_id}}, namespace=namespace)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pinecone delete filter failed for doc %s: %s", document_id, exc)

    def _delete_namespace_sync(self, namespace: str) -> None:
        try:
            index = self._get_existing_index_sync()
            if index is None:
                return
            index.delete(delete_all=True, namespace=namespace)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pinecone delete namespace '%s' skipped: %s", namespace, exc)

    async def upsert_chunks(
        self,
        *,
        namespace: str,
        records: list[dict[str, Any]],
    ) -> None:
        await asyncio.to_thread(self._upsert_sync, namespace, records)

    async def query_namespace(
        self,
        *,
        namespace: str,
        vector: list[float],
        top_k: int,
    ) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._query_sync, namespace, vector, top_k)

    async def delete_document_vectors(
        self,
        *,
        namespace: str,
        document_id: str,
    ) -> None:
        await asyncio.to_thread(self._delete_doc_sync, namespace, document_id)

    async def delete_namespace(self, *, namespace: str) -> None:
        await asyncio.to_thread(self._delete_namespace_sync, namespace)


def get_vector_store() -> VectorStoreProtocol:
    """FastAPI/RAG dependency returning the configured Pinecone store."""
    return PineconeVectorStore()
