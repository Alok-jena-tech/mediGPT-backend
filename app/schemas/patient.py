from datetime import date, datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, EmailStr, Field

BiologicalSex = Literal["male", "female", "other", "prefer_not_to_say"]


class PatientProfileUpdate(BaseModel):
    date_of_birth: date | None = None
    biological_sex: BiologicalSex | None = None
    blood_group: str | None = Field(default=None, max_length=10)
    height_cm: float | None = Field(default=None, ge=30, le=300)
    weight_kg: float | None = Field(default=None, ge=1, le=500)
    allergies: list[str] = Field(default_factory=list, max_length=50)
    chronic_conditions: list[str] = Field(default_factory=list, max_length=50)
    current_medications: list[str] = Field(default_factory=list, max_length=50)
    medical_history_notes: str | None = Field(default=None, max_length=4000)
    preferred_language: str = Field(default="en", min_length=2, max_length=20)
    memory_enabled: bool = True


class MemoryToggleRequest(BaseModel):
    memory_enabled: bool


class PatientProfileResponse(BaseModel):
    user_id: UUID
    full_name: str
    email: EmailStr
    age_years: int | None = None
    date_of_birth: date | None = None
    biological_sex: str | None = None
    blood_group: str | None = None
    height_cm: float | None = None
    weight_kg: float | None = None
    allergies: list[str]
    chronic_conditions: list[str]
    current_medications: list[str]
    medical_history_notes: str | None = None
    preferred_language: str
    memory_enabled: bool
    updated_at: datetime | None = None
