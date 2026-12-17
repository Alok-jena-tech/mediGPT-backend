import uuid
from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Index, String, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class VoiceSession(Base):
    """Represents a multilingual voice consultation thread for a patient."""

    __tablename__ = "voice_sessions"
    __table_args__ = (Index("idx_voice_sessions_user_updated", "user_id", "updated_at"),)

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    title: Mapped[str] = mapped_column(
        String(160), nullable=False, default="New Voice Consultation"
    )
    preferred_language: Mapped[str] = mapped_column(
        String(20), nullable=False, default="auto"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class VoiceTurn(Base):
    """Stores one patient audio turn (STT transcript + audio key) and AI voice reply (TTS + text)."""

    __tablename__ = "voice_turns"
    __table_args__ = (Index("idx_voice_turns_session_created", "session_id", "created_at"),)

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("voice_sessions.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    detected_language: Mapped[str] = mapped_column(
        String(20), nullable=False, default="en"
    )
    transcript: Mapped[str] = mapped_column(Text, nullable=False)
    assistant_text: Mapped[str] = mapped_column(Text, nullable=False)
    user_audio_key: Mapped[str | None] = mapped_column(String(500), nullable=True)
    user_audio_mime: Mapped[str | None] = mapped_column(String(80), nullable=True)
    assistant_audio_key: Mapped[str | None] = mapped_column(String(500), nullable=True)
    assistant_audio_mime: Mapped[str | None] = mapped_column(String(80), nullable=True)
    storage_backend: Mapped[str] = mapped_column(
        String(20), nullable=False, default="local"
    )
    citations: Mapped[list[dict]] = mapped_column(JSON, nullable=False, default=list)
    emergency_alert: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    model_used: Mapped[str | None] = mapped_column(String(100), nullable=True)
    tts_voice: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
