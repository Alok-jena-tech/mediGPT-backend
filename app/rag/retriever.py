import logging
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models.kb import KnowledgeBaseVersion
from app.rag.embeddings import EmbedderProtocol, get_embedder
from app.rag.vector_store import VectorStoreProtocol, get_vector_store

logger = logging.getLogger(__name__)


async def retrieve_medical_context(
    *,
    db: AsyncSession,
    query: str,
    version_id: UUID | None = None,
    top_k: int | None = None,
    min_score: float | None = None,
    embedder: EmbedderProtocol | None = None,
    vector_store: VectorStoreProtocol | None = None,
) -> tuple[KnowledgeBaseVersion | None, list[dict]]:
    """Retrieve relevant guideline chunks + citation metadata from the active KB version."""
    active_embedder = embedder or get_embedder()
    active_store = vector_store or get_vector_store()

    if not active_store.is_configured:
        return None, []

    if version_id is not None:
        version = await db.scalar(
            select(KnowledgeBaseVersion).where(KnowledgeBaseVersion.id == version_id)
        )
    else:
        version = await db.scalar(
            select(KnowledgeBaseVersion).where(KnowledgeBaseVersion.is_active.is_(True))
        )

    if version is None:
        return None, []

    try:
        query_vec = await active_embedder.embed_query(query)
        if not query_vec:
            return version, []

        raw_matches = await active_store.query_namespace(
            namespace=version.pinecone_namespace,
            vector=query_vec,
            top_k=top_k or settings.RAG_TOP_K,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("RAG retrieval failed (falling back to general LLM): %s", exc)
        return version, []

    threshold = settings.RAG_MIN_SCORE if min_score is None else min_score
    citations: list[dict] = []
    for match in raw_matches:
        score = float(match.get("score", 0.0))
        if score < threshold:
            continue
        meta = match.get("metadata") or {}
        snippet = str(meta.get("text", "")).strip()
        if not snippet:
            continue

        citations.append(
            {
                "index": len(citations) + 1,
                "document_id": meta.get("doc_id"),
                "document_title": str(meta.get("document_title") or "Medical Guideline"),
                "source_name": str(meta.get("source_name") or "Knowledge Base"),
                "category": meta.get("category"),
                "page": int(meta["page"]) if meta.get("page") is not None else None,
                "score": round(score, 3),
                "snippet": snippet[:450],
            }
        )

    return version, citations


def format_rag_context_block(citations: list[dict]) -> str:
    """Format retrieved chunks into a numbered prompt block for inline [1], [2] citations."""
    if not citations:
        return ""

    lines = [
        "MEDICAL KNOWLEDGE BASE REFERENCES (Cite inline as [1], [2], etc. ONLY when supported):"
    ]
    for item in citations:
        page_label = f", Page {item['page']}" if item.get("page") else ""
        lines.append(
            f"[{item['index']}] {item['document_title']} ({item['source_name']}{page_label}): "
            f"{item['snippet']}"
        )
    return "\n".join(lines)
