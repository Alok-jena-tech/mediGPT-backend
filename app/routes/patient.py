from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.patient import PatientProfile
from app.models.user import User
from app.routes.auth import get_current_user
from app.schemas.patient import (
    MemoryToggleRequest,
    PatientProfileResponse,
    PatientProfileUpdate,
)

router = APIRouter(prefix="/patient", tags=["Patient Profile"])


def _clean_tags(items: list[str]) -> list[str]:
    """Trim whitespace and remove empty or duplicate entries (preserving order)."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in items:
        text = item.strip()
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            cleaned.append(text)
    return cleaned


def _calculate_age(dob: date | None) -> int | None:
    if dob is None:
        return None
    today = date.today()
    years = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
    return max(0, years)


def _build_response(user: User, profile: PatientProfile) -> PatientProfileResponse:
    return PatientProfileResponse(
        user_id=user.id,
        full_name=user.full_name,
        email=user.email,
        age_years=_calculate_age(profile.date_of_birth),
        date_of_birth=profile.date_of_birth,
        biological_sex=profile.biological_sex,
        blood_group=profile.blood_group,
        height_cm=profile.height_cm,
        weight_kg=profile.weight_kg,
        allergies=profile.allergies or [],
        chronic_conditions=profile.chronic_conditions or [],
        current_medications=profile.current_medications or [],
        medical_history_notes=profile.medical_history_notes,
        preferred_language=profile.preferred_language,
        memory_enabled=profile.memory_enabled,
        updated_at=profile.updated_at,
    )


async def _get_or_create_profile(
    db: AsyncSession, user: User
) -> PatientProfile:
    profile = await db.scalar(
        select(PatientProfile).where(PatientProfile.user_id == user.id)
    )
    if profile is None:
        profile = PatientProfile(user_id=user.id)
        db.add(profile)
        await db.commit()
        await db.refresh(profile)
    return profile


@router.get("/profile", response_model=PatientProfileResponse)
async def get_my_profile(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> PatientProfileResponse:
    """Return the logged-in patient's medical profile (auto-creates on first visit)."""
    profile = await _get_or_create_profile(db, current_user)
    return _build_response(current_user, profile)


@router.put("/profile", response_model=PatientProfileResponse)
async def update_my_profile(
    body: PatientProfileUpdate,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> PatientProfileResponse:
    """Update demographics, allergies, conditions, medications, and preferences."""
    if body.date_of_birth and body.date_of_birth > date.today():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Date of birth cannot be in the future",
        )

    profile = await _get_or_create_profile(db, current_user)
    profile.date_of_birth = body.date_of_birth
    profile.biological_sex = body.biological_sex
    profile.blood_group = body.blood_group.strip().upper() if body.blood_group else None
    profile.height_cm = body.height_cm
    profile.weight_kg = body.weight_kg
    profile.allergies = _clean_tags(body.allergies)
    profile.chronic_conditions = _clean_tags(body.chronic_conditions)
    profile.current_medications = _clean_tags(body.current_medications)
    profile.medical_history_notes = (
        body.medical_history_notes.strip() if body.medical_history_notes else None
    )
    profile.preferred_language = body.preferred_language.strip().lower()
    profile.memory_enabled = body.memory_enabled

    await db.commit()
    await db.refresh(profile)
    return _build_response(current_user, profile)


@router.patch("/memory-preference", response_model=PatientProfileResponse)
async def toggle_memory_preference(
    body: MemoryToggleRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> PatientProfileResponse:
    """Enable or disable AI medical memory for the logged-in user."""
    profile = await _get_or_create_profile(db, current_user)
    profile.memory_enabled = body.memory_enabled
    await db.commit()
    await db.refresh(profile)
    return _build_response(current_user, profile)
