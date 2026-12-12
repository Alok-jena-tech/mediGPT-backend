import uuid
from datetime import date, datetime

from sqlalchemy import JSON, Boolean, Date, DateTime, Float, ForeignKey, String, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class PatientProfile(Base):
    """Stores a patient's demographics, medical history, and AI memory preference."""

    __tablename__ = "patient_profiles"

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    date_of_birth: Mapped[date | None] = mapped_column(Date, nullable=True)
    biological_sex: Mapped[str | None] = mapped_column(String(30), nullable=True)
    blood_group: Mapped[str | None] = mapped_column(String(10), nullable=True)
    height_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    weight_kg: Mapped[float | None] = mapped_column(Float, nullable=True)

    allergies: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    chronic_conditions: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list
    )
    current_medications: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list
    )
    medical_history_notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    preferred_language: Mapped[str] = mapped_column(
        String(20), nullable=False, default="en"
    )
    memory_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
