import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sqlalchemy import select

from app.database import AsyncSessionLocal
from app.models.kb import KnowledgeBaseVersion, KnowledgeDocument
from app.rag.embeddings import EmbedderProtocol, get_embedder
from app.rag.vector_store import VectorStoreProtocol, get_vector_store

logger = logging.getLogger(__name__)


def _extract_pages_sync(file_path: Path) -> list[tuple[int, str]]:
    """Extract (page_number, text) pairs from a local PDF, TXT, or Markdown file."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        return pages

    raw_text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    return [(1, raw_text)] if raw_text else []


def chunk_document_pages(pages: list[tuple[int, str]]) -> list[dict]:
    """Split extracted pages into overlapping chunks while preserving page numbers."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[dict] = []
    chunk_idx = 0
    for page_num, page_text in pages:
        for part in splitter.split_text(page_text):
            cleaned = " ".join(part.split())
            if not cleaned:
                continue
            chunks.append(
                {
                    "chunk_index": chunk_idx,
                    "page": page_num,
                    "text": cleaned,
                }
            )
            chunk_idx += 1
    return chunks


async def index_document_into_kb(
    *,
    document_id: UUID,
    session_factory=AsyncSessionLocal,
    embedder: EmbedderProtocol | None = None,
    vector_store: VectorStoreProtocol | None = None,
) -> None:
    """Extract, chunk, embed via Hugging Face, and upsert a document into Pinecone."""
    active_embedder = embedder or get_embedder()
    active_store = vector_store or get_vector_store()

    async with session_factory() as db:
        row = (
            await db.execute(
                select(KnowledgeDocument, KnowledgeBaseVersion)
                .join(
                    KnowledgeBaseVersion,
                    KnowledgeDocument.version_id == KnowledgeBaseVersion.id,
                )
                .where(KnowledgeDocument.id == document_id)
            )
        ).first()
        if row is None:
            return

        doc, version = row
        doc.status = "processing"
        doc.error_message = None
        await db.commit()

        try:
            if not active_store.is_configured:
                raise RuntimeError("PINECONE_API_KEY is not configured in backend/.env.")

            file_path = Path(doc.file_path)
            if not file_path.exists():
                raise FileNotFoundError(f"Uploaded file missing: {doc.filename}")

            pages = await asyncio.to_thread(_extract_pages_sync, file_path)
            chunks = chunk_document_pages(pages)
            if not chunks:
                raise ValueError("No readable text could be extracted from this file.")

            vectors = await active_embedder.embed_texts([c["text"] for c in chunks])
            records = [
                {
                    "id": f"{doc.id}:{chunk['chunk_index']}",
                    "values": vec,
                    "metadata": {
                        "doc_id": str(doc.id),
                        "version_id": str(version.id),
                        "document_title": doc.title,
                        "source_name": doc.source_name,
                        "category": doc.category,
                        "page": chunk["page"],
                        "chunk_index": chunk["chunk_index"],
                        "text": chunk["text"],
                    },
                }
                for chunk, vec in zip(chunks, vectors, strict=True)
            ]

            await active_store.delete_document_vectors(
                namespace=version.pinecone_namespace,
                document_id=str(doc.id),
            )
            await active_store.upsert_chunks(
                namespace=version.pinecone_namespace,
                records=records,
            )

            doc.status = "indexed"
            doc.chunk_count = len(records)
            doc.indexed_at = datetime.now(UTC)
            doc.error_message = None
            await db.commit()
        except Exception as exc:  # noqa: BLE001
            logger.warning("KB indexing failed for %s: %s", document_id, exc)
            doc.status = "failed"
            doc.error_message = str(exc)[:500]
            await db.commit()


async def index_document_task(document_id: UUID) -> None:
    """FastAPI BackgroundTasks entrypoint using default app dependencies."""
    await index_document_into_kb(document_id=document_id)
