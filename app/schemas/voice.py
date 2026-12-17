from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.chat import CitationOut


class VoiceLanguageOut(BaseModel):
    code: str
    label: str
    native_name: str
    tts_voice: str


class VoiceSessionCreate(BaseModel):
    title: str | None = Field(default=None, max_length=160)
    preferred_language: str = Field(default="auto", max_length=20)


class VoiceSessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    preferred_language: str
    turn_count: int = 0
    created_at: datetime
    updated_at: datetime


class VoiceTurnOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    session_id: UUID
    detected_language: str
    transcript: str
    assistant_text: str
    user_audio_url: str | None = None
    assistant_audio_url: str | None = None
    assistant_audio_b64: str | None = None
    storage_backend: str
    citations: list[CitationOut] = Field(default_factory=list)
    emergency_alert: bool
    should_end_session: bool = False
    model_used: str | None = None
    tts_voice: str | None = None
    created_at: datetime
