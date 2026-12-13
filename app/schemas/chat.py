from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ConversationCreate(BaseModel):
    title: str | None = Field(default=None, max_length=160)


class ConversationRename(BaseModel):
    title: str = Field(..., min_length=1, max_length=160)


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime


class ChatSendRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=4000)


class CitationOut(BaseModel):
    index: int
    document_id: str | None = None
    document_title: str
    source_name: str
    category: str | None = None
    page: int | None = None
    score: float
    snippet: str


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    conversation_id: UUID
    role: str
    content: str
    emergency_alert: bool
    follow_ups: list[str]
    citations: list[CitationOut] = Field(default_factory=list)
    model_used: str | None = None
    created_at: datetime
