from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class KBVersionCreate(BaseModel):
    version_label: str = Field(..., min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=500)


class KBVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    version_label: str
    description: str | None = None
    status: str
    pinecone_namespace: str
    is_active: bool
    document_count: int = 0
    indexed_count: int = 0
    created_at: datetime
    activated_at: datetime | None = None


class KBDocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    version_id: UUID
    title: str
    source_name: str
    category: str
    filename: str
    file_size_bytes: int
    status: str
    chunk_count: int
    error_message: str | None = None
    created_at: datetime
    indexed_at: datetime | None = None


class KBQueryPreviewRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    version_id: UUID | None = None
    top_k: int = Field(default=4, ge=1, le=10)


class KBQueryPreviewChunk(BaseModel):
    index: int
    document_id: str | None = None
    document_title: str
    source_name: str
    category: str | None = None
    page: int | None = None
    score: float
    snippet: str


class KBQueryPreviewResponse(BaseModel):
    version_id: UUID | None = None
    version_label: str | None = None
    namespace: str | None = None
    matches: list[KBQueryPreviewChunk]
