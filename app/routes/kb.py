import re
import shutil
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Response,
    UploadFile,
    status,
)
from sqlalchemy import delete, desc, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.models.kb import KnowledgeBaseVersion, KnowledgeDocument
from app.models.user import User
from app.rag.embeddings import EmbedderProtocol, get_embedder
from app.rag.indexer import index_document_task
from app.rag.retriever import retrieve_medical_context
from app.rag.vector_store import VectorStoreProtocol, get_vector_store
from app.routes.auth import require_permission
from app.schemas.kb import (
    KBDocumentOut,
    KBQueryPreviewChunk,
    KBQueryPreviewRequest,
    KBQueryPreviewResponse,
    KBVersionCreate,
    KBVersionOut,
)

router = APIRouter(prefix="/kb", tags=["Medical Knowledge Base"])

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_FILE_BYTES = 15 * 1024 * 1024  # 15 MB


def get_kb_indexer() -> Callable[[UUID], Awaitable[None]]:
    """Return async indexing worker function (overridable in Pytest)."""
    return index_document_task


def get_kb_embedder() -> EmbedderProtocol:
    """Return Hugging Face embedder dependency (overridable in Pytest)."""
    return get_embedder()


def get_kb_vector_store() -> VectorStoreProtocol:
    """Return Pinecone vector store dependency (overridable in Pytest)."""
    return get_vector_store()


def _sanitize_filename(name: str) -> str:
    base = Path(name or "document.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_")
    return cleaned or "document.pdf"


async def _has_indexed_document(db: AsyncSession, version_id: UUID) -> bool:
    doc_id = await db.scalar(
        select(KnowledgeDocument.id)
        .where(
            KnowledgeDocument.version_id == version_id,
            KnowledgeDocument.status == "indexed",
        )
        .limit(1)
    )
    return doc_id is not None


async def _version_to_out(
    db: AsyncSession, version: KnowledgeBaseVersion
) -> KBVersionOut:
    docs = (
        await db.scalars(
            select(KnowledgeDocument).where(KnowledgeDocument.version_id == version.id)
        )
    ).all()
    indexed_count = sum(1 for d in docs if d.status == "indexed")
    return KBVersionOut(
        id=version.id,
        version_label=version.version_label,
        description=version.description,
        status=version.status,
        pinecone_namespace=version.pinecone_namespace,
        is_active=version.is_active,
        document_count=len(docs),
        indexed_count=indexed_count,
        created_at=version.created_at,
        activated_at=version.activated_at,
    )


@router.get("/versions", response_model=list[KBVersionOut])
async def list_kb_versions(
    _: Annotated[User, Depends(require_permission("kb:manage"))],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[KBVersionOut]:
    """List all Knowledge Base versions newest-first with document counts."""
    versions = (
        await db.scalars(
            select(KnowledgeBaseVersion).order_by(desc(KnowledgeBaseVersion.created_at))
        )
    ).all()
    all_docs = (await db.scalars(select(KnowledgeDocument))).all()

    counts: dict[UUID, tuple[int, int]] = {}
    for doc in all_docs:
        total, indexed = counts.get(doc.version_id, (0, 0))
        counts[doc.version_id] = (
            total + 1,
            indexed + (1 if doc.status == "indexed" else 0),
        )

    result: list[KBVersionOut] = []
    for v in versions:
        total, indexed = counts.get(v.id, (0, 0))
        result.append(
            KBVersionOut(
                id=v.id,
                version_label=v.version_label,
                description=v.description,
                status=v.status,
                pinecone_namespace=v.pinecone_namespace,
                is_active=v.is_active,
                document_count=total,
                indexed_count=indexed,
                created_at=v.created_at,
                activated_at=v.activated_at,
            )
        )
    return result


@router.post(
    "/versions",
    response_model=KBVersionOut,
    status_code=status.HTTP_201_CREATED,
)
async def create_kb_version(
    body: KBVersionCreate,
    current_user: Annotated[User, Depends(require_permission("kb:manage"))],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> KBVersionOut:
    """Create a new draft Knowledge Base version with an isolated Pinecone namespace."""
    version = KnowledgeBaseVersion(
        version_label=body.version_label.strip(),
        description=body.description.strip() if body.description else None,
        status="draft",
        pinecone_namespace=f"kb-{uuid4().hex[:12]}",
        is_active=False,
        created_by=current_user.id,
    )
    db.add(version)
    await db.commit()
    await db.refresh(version)
    return await _version_to_out(db, version)


@router.post("/versions/{version_id}/activate", response_model=KBVersionOut)
async def activate_kb_version(
    version_id: UUID,
    _: Annotated[User, Depends(require_permission("kb:manage"))],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> KBVersionOut:
    """Switch the live RAG chatbot to use this Knowledge Base version."""
    target = await db.scalar(
        select(KnowledgeBaseVersion).where(KnowledgeBaseVersion.id == version_id)
    )
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="KB version not found"
        )

    if not await _has_indexed_document(db, version_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Upload and index at least one document before activating this KB version.",
        )

    await db.execute(
        update(KnowledgeBaseVersion)
        .where(KnowledgeBaseVersion.is_active.is_(True))
        .values(is_active=False, status="archived")
    )

    target.is_active = True
    target.status = "active"
    target.activated_at = datetime.now(UTC)
    await db.commit()
    await db.refresh(target)
    return await _version_to_out(db, target)


@router.delete("/versions/{version_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_kb_version(
    version_id: UUID,
    _: Annotated[User, Depends(require_permission("kb:manage"))],
    db: Annotated[AsyncSession, Depends(get_db)],
    vector_store: Annotated[VectorStoreProtocol, Depends(get_kb_vector_store)],
) -> Response:
    """Delete an inactive KB version, its Pinecone namespace, and its local files."""
    target = await db.scalar(
        select(KnowledgeBaseVersion).where(KnowledgeBaseVersion.id == version_id)
    )
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="KB version not found"
        )
    if target.is_active and await _has_indexed_document(db, version_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Activate another KB version before deleting an active version with documents.",
        )

    await vector_store.delete_namespace(namespace=target.pinecone_namespace)
    await db.execute(
        delete(KnowledgeDocument).where(KnowledgeDocument.version_id == target.id)
    )
    await db.delete(target)
    await db.commit()

    version_dir = Path(settings.KB_UPLOAD_DIR) / str(version_id)
    if version_dir.exists():
        shutil.rmtree(version_dir, ignore_errors=True)

    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/versions/{version_id}/documents", response_model=list[KBDocumentOut])
async def list_version_documents(
    version_id: UUID,
    _: Annotated[User, Depends(require_permission("kb:manage"))],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[KBDocumentOut]:
    """List uploaded medical documents and indexing status for a KB version."""
    version = await db.scalar(
        select(KnowledgeBaseVersion).where(KnowledgeBaseVersion.id == version_id)
    )
    if version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="KB version not found"
        )

    docs = (
        await db.scalars(
            select(KnowledgeDocument)
            .where(KnowledgeDocument.version_id == version_id)
            .order_by(desc(KnowledgeDocument.created_at))
        )
    ).all()
    return [KBDocumentOut.model_validate(d) for d in docs]


@router.post(
    "/versions/{version_id}/documents",
    response_model=KBDocumentOut,
    status_code=status.HTTP_201_CREATED,
)
async def upload_kb_document(
    version_id: UUID,
    background_tasks: BackgroundTasks,
    current_user: Annotated[User, Depends(require_permission("kb:manage"))],
    db: Annotated[AsyncSession, Depends(get_db)],
    indexer: Annotated[Callable[[UUID], Awaitable[None]], Depends(get_kb_indexer)],
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str, Form(...)],
    source_name: Annotated[str, Form()] = "Medical Guideline",
    category: Annotated[str, Form()] = "Clinical Guidelines",
) -> KBDocumentOut:
    """Save a PDF/TXT/MD guideline locally and queue Hugging Face + Pinecone indexing."""
    version = await db.scalar(
        select(KnowledgeBaseVersion).where(KnowledgeBaseVersion.id == version_id)
    )
    if version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="KB version not found"
        )

    safe_name = _sanitize_filename(file.filename or "document.pdf")
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .pdf, .txt, and .md files are supported.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File exceeds the 15 MB upload limit.",
        )

    doc_id = uuid4()
    dest_dir = Path(settings.KB_UPLOAD_DIR) / str(version_id)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{doc_id}_{safe_name}"
    dest_path.write_bytes(content)

    doc = KnowledgeDocument(
        id=doc_id,
        version_id=version_id,
        title=title.strip()[:200] or safe_name,
        source_name=source_name.strip()[:160] or "Medical Guideline",
        category=category.strip()[:80] or "Clinical Guidelines",
        filename=safe_name,
        file_path=str(dest_path),
        file_size_bytes=len(content),
        status="pending",
        uploaded_by=current_user.id,
    )
    db.add(doc)
    await db.commit()
    await db.refresh(doc)

    background_tasks.add_task(indexer, doc.id)
    return KBDocumentOut.model_validate(doc)


@router.post("/documents/{document_id}/reindex", response_model=KBDocumentOut)
async def reindex_kb_document(
    document_id: UUID,
    background_tasks: BackgroundTasks,
    _: Annotated[User, Depends(require_permission("kb:manage"))],
    db: Annotated[AsyncSession, Depends(get_db)],
    indexer: Annotated[Callable[[UUID], Awaitable[None]], Depends(get_kb_indexer)],
) -> KBDocumentOut:
    """Re-run background text extraction, embedding, and Pinecone upsert for a document."""
    doc = await db.scalar(
        select(KnowledgeDocument).where(KnowledgeDocument.id == document_id)
    )
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )

    doc.status = "pending"
    doc.error_message = None
    await db.commit()
    await db.refresh(doc)

    background_tasks.add_task(indexer, doc.id)
    return KBDocumentOut.model_validate(doc)


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_kb_document(
    document_id: UUID,
    _: Annotated[User, Depends(require_permission("kb:manage"))],
    db: Annotated[AsyncSession, Depends(get_db)],
    vector_store: Annotated[VectorStoreProtocol, Depends(get_kb_vector_store)],
) -> Response:
    """Delete a document from Pinecone, local storage, and PostgreSQL."""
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
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )

    doc, version = row
    await vector_store.delete_document_vectors(
        namespace=version.pinecone_namespace,
        document_id=str(doc.id),
    )

    file_path = Path(doc.file_path)
    if file_path.exists():
        file_path.unlink(missing_ok=True)

    await db.delete(doc)
    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/query-preview", response_model=KBQueryPreviewResponse)
async def preview_rag_query(
    body: KBQueryPreviewRequest,
    _: Annotated[User, Depends(require_permission("kb:manage"))],
    db: Annotated[AsyncSession, Depends(get_db)],
    embedder: Annotated[EmbedderProtocol, Depends(get_kb_embedder)],
    vector_store: Annotated[VectorStoreProtocol, Depends(get_kb_vector_store)],
) -> KBQueryPreviewResponse:
    """Test vector retrieval and similarity scores against a KB version."""
    if not vector_store.is_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PINECONE_API_KEY is not configured in backend/.env yet.",
        )

    version, citations = await retrieve_medical_context(
        db=db,
        query=body.query,
        version_id=body.version_id,
        top_k=body.top_k,
        min_score=0.0,  # show all top-K matches in admin preview
        embedder=embedder,
        vector_store=vector_store,
    )
    return KBQueryPreviewResponse(
        version_id=version.id if version else None,
        version_label=version.version_label if version else None,
        namespace=version.pinecone_namespace if version else None,
        matches=[KBQueryPreviewChunk(**item) for item in citations],
    )
