import uuid
from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, String, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class User(Base):
    """Represents both Customers (patients) and Admins in PostgreSQL."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)

    # "patient" (public signup) or "admin" (created manually via seed_admin.py)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="patient")

    # Manual permissions map for admins, e.g. {"kb:manage": True, "users:read": False}
    permissions: Mapped[dict[str, bool]] = mapped_column(
        JSON, nullable=False, default=dict
    )

    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
