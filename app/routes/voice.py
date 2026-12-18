import asyncio
import base64
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Response,
    UploadFile,
    status,
)
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.llm_factory import get_voice_chat_model, get_voice_chat_model_name
from app.ai.usage_tracker import estimate_tokens_from_text, record_ai_usage
from app.ai.voice_assistant import (
    LANGUAGE_CATALOG,
    generate_voice_medical_reply,
    get_whisper_model_name,
    normalize_language_code,
    synthesize_speech,
    transcribe_audio_with_whisper,
    validate_audio_upload,
)
from app.config import settings
from app.database import get_db
from app.models.patient import PatientProfile
from app.models.user import User
from app.models.voice import VoiceSession, VoiceTurn
from app.rag.embeddings import EmbedderProtocol
from app.rag.vector_store import VectorStoreProtocol
from app.routes.auth import get_current_user
from app.routes.kb import _sanitize_filename, get_kb_embedder, get_kb_vector_store
from app.schemas.voice import (
    VoiceLanguageOut,
    VoiceSessionCreate,
    VoiceSessionOut,
    VoiceTurnOut,
)
from app.storage.audio_storage import AudioStorageProtocol, get_audio_storage

router = APIRouter(prefix="/voice", tags=["Multilingual Voice Assistant"])

SttCallable = Callable[..., Awaitable[tuple[str, str]]]
TtsCallable = Callable[..., Awaitable[tuple[bytes | None, str | None, str | None, str | None]]]


def get_voice_llm_factory() -> Callable[[], BaseChatModel]:
    """Return fast voice chat LLM builder (overridable in Pytest)."""
    return get_voice_chat_model


def get_voice_stt_fn() -> SttCallable:
    """Return Whisper STT coroutine (overridable in Pytest)."""
    return transcribe_audio_with_whisper


def get_voice_tts_fn() -> TtsCallable:
    """Return multilingual TTS coroutine (overridable in Pytest)."""
    return synthesize_speech


def _make_voice_title(transcript: str) -> str:
    cleaned = " ".join(transcript.strip().split())
    return cleaned[:60] + ("..." if len(cleaned) > 60 else "")


async def _get_owned_session(
    db: AsyncSession, session_id: UUID, user_id: UUID
) -> VoiceSession:
    session = await db.scalar(
        select(VoiceSession).where(
            VoiceSession.id == session_id,
            VoiceSession.user_id == user_id,
        )
    )
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Voice session not found",
        )
    return session


def _turn_to_out(
    turn: VoiceTurn,
    assistant_audio_b64: str | None = None,
    should_end_session: bool = False,
) -> VoiceTurnOut:
    user_audio_url = (
        f"/voice/turns/{turn.id}/audio/user" if turn.user_audio_key else None
    )
    assistant_audio_url = (
        f"/voice/turns/{turn.id}/audio/assistant"
        if turn.assistant_audio_key
        else None
    )

    return VoiceTurnOut(
        id=turn.id,
        session_id=turn.session_id,
        detected_language=turn.detected_language,
        transcript=turn.transcript,
        assistant_text=turn.assistant_text,
        user_audio_url=user_audio_url,
        assistant_audio_url=assistant_audio_url,
        assistant_audio_b64=assistant_audio_b64,
        storage_backend=turn.storage_backend,
        citations=turn.citations or [],
        emergency_alert=turn.emergency_alert,
        should_end_session=should_end_session,
        model_used=turn.model_used,
        tts_voice=turn.tts_voice,
        created_at=turn.created_at,
    )


@router.get("/languages", response_model=list[VoiceLanguageOut])
async def list_voice_languages() -> list[VoiceLanguageOut]:
    """Return supported multilingual STT/TTS languages."""
    return [VoiceLanguageOut(**item) for item in LANGUAGE_CATALOG]


@router.get("/sessions", response_model=list[VoiceSessionOut])
async def list_voice_sessions(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[VoiceSessionOut]:
    """List the logged-in patient's voice consultation sessions newest-first."""
    stmt = (
        select(VoiceSession, func.count(VoiceTurn.id).label("turn_count"))
        .outerjoin(VoiceTurn, VoiceTurn.session_id == VoiceSession.id)
        .where(VoiceSession.user_id == current_user.id)
        .group_by(VoiceSession.id)
        .order_by(desc(VoiceSession.updated_at))
    )
    rows = (await db.execute(stmt)).all()
    return [
        VoiceSessionOut(
            id=sess.id,
            title=sess.title,
            preferred_language=sess.preferred_language,
            turn_count=int(count or 0),
            created_at=sess.created_at,
            updated_at=sess.updated_at,
        )
        for sess, count in rows
    ]


@router.post(
    "/sessions",
    response_model=VoiceSessionOut,
    status_code=status.HTTP_201_CREATED,
)
async def create_voice_session(
    body: VoiceSessionCreate,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> VoiceSessionOut:
    """Create a new multilingual voice consultation session."""
    title = (
        body.title.strip()
        if body.title and body.title.strip()
        else "New Voice Consultation"
    )
    lang = (
        "auto"
        if body.preferred_language.strip().lower() == "auto"
        else normalize_language_code(body.preferred_language)
    )
    sess = VoiceSession(
        user_id=current_user.id,
        title=title,
        preferred_language=lang,
    )
    db.add(sess)
    await db.commit()
    await db.refresh(sess)
    return VoiceSessionOut(
        id=sess.id,
        title=sess.title,
        preferred_language=sess.preferred_language,
        turn_count=0,
        created_at=sess.created_at,
        updated_at=sess.updated_at,
    )


@router.get("/sessions/{session_id}/turns", response_model=list[VoiceTurnOut])
async def get_voice_session_turns(
    session_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[VoiceTurnOut]:
    """Return ordered voice turns (transcript, AI reply, audio URLs) for one session."""
    await _get_owned_session(db, session_id, current_user.id)
    turns = (
        await db.scalars(
            select(VoiceTurn)
            .where(
                VoiceTurn.session_id == session_id,
                VoiceTurn.user_id == current_user.id,
            )
            .order_by(VoiceTurn.created_at.asc())
        )
    ).all()
    return [_turn_to_out(t) for t in turns]


@router.post(
    "/sessions/{session_id}/turns",
    response_model=VoiceTurnOut,
    status_code=status.HTTP_201_CREATED,
)
async def submit_voice_turn(
    session_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    voice_llm_factory: Annotated[
        Callable[[], BaseChatModel], Depends(get_voice_llm_factory)
    ],
    embedder: Annotated[EmbedderProtocol, Depends(get_kb_embedder)],
    vector_store: Annotated[VectorStoreProtocol, Depends(get_kb_vector_store)],
    storage: Annotated[AudioStorageProtocol, Depends(get_audio_storage)],
    stt_fn: Annotated[SttCallable, Depends(get_voice_stt_fn)],
    tts_fn: Annotated[TtsCallable, Depends(get_voice_tts_fn)],
    audio: Annotated[UploadFile, File(...)],
    language: Annotated[str, Form()] = "auto",
) -> VoiceTurnOut:
    """Capture voice audio -> Whisper STT -> Medical AI + RAG -> TTS -> local storage."""
    sess = await _get_owned_session(db, session_id, current_user.id)

    safe_name = _sanitize_filename(audio.filename or "recording.webm")
    raw_bytes = await audio.read()
    user_ext, user_mime = validate_audio_upload(
        safe_name, raw_bytes, audio.content_type
    )

    requested_lang = (
        "auto"
        if not language or language.strip().lower() == "auto"
        else normalize_language_code(language)
    )
    turn_id = uuid4()
    user_key = f"{current_user.id}/{turn_id}_user{user_ext}"

    # Run Whisper STT and user audio save concurrently to minimize turnaround latency
    stt_started_at = time.perf_counter()
    (transcript, detected_lang), storage_backend = await asyncio.gather(
        stt_fn(
            audio_bytes=raw_bytes,
            filename=f"{Path(safe_name).stem}{user_ext}",
            language=requested_lang,
        ),
        storage.put_audio(
            key=user_key,
            data=raw_bytes,
            content_type=user_mime,
        ),
    )
    stt_latency_ms = int((time.perf_counter() - stt_started_at) * 1000)

    # Load up to 4 recent turns (trimmed) to stay safely within free-tier TPM limits
    recent_turns = (
        await db.scalars(
            select(VoiceTurn)
            .where(VoiceTurn.session_id == sess.id)
            .order_by(desc(VoiceTurn.created_at))
            .limit(4)
        )
    ).all()
    history_pairs: list[tuple[str, str]] = []
    for past in reversed(recent_turns):
        history_pairs.append(("user", past.transcript[:400]))
        history_pairs.append(("assistant", past.assistant_text[:600]))

    profile = await db.scalar(
        select(PatientProfile).where(PatientProfile.user_id == current_user.id)
    )
    model = voice_llm_factory()
    voice_model_name = get_voice_chat_model_name()

    target_lang = (
        detected_lang if requested_lang == "auto" else requested_lang
    )
    llm_started_at = time.perf_counter()
    reply_text, citations, is_emergency, should_end_session = (
        await generate_voice_medical_reply(
            db=db,
            model=model,
            embedder=embedder,
            vector_store=vector_store,
            profile=profile,
            history_pairs=history_pairs,
            transcript=transcript,
            target_language=target_lang,
        )
    )
    llm_latency_ms = int((time.perf_counter() - llm_started_at) * 1000)

    tts_started_at = time.perf_counter()
    tts_bytes, tts_mime, tts_ext, tts_voice = await tts_fn(
        text=reply_text,
        language_code=target_lang,
    )
    tts_latency_ms = int((time.perf_counter() - tts_started_at) * 1000)

    assistant_key: str | None = None
    assistant_audio_b64: str | None = None
    if tts_bytes and tts_mime and tts_ext:
        candidate_key = f"{current_user.id}/{turn_id}_reply.{tts_ext}"
        reply_backend = await storage.put_audio(
            key=candidate_key,
            data=tts_bytes,
            content_type=tts_mime,
        )
        assistant_key = candidate_key
        storage_backend = reply_backend
        assistant_audio_b64 = (
            f"data:{tts_mime};base64,{base64.b64encode(tts_bytes).decode('ascii')}"
        )

    turn = VoiceTurn(
        id=turn_id,
        session_id=sess.id,
        user_id=current_user.id,
        detected_language=target_lang,
        transcript=transcript,
        assistant_text=reply_text,
        user_audio_key=user_key,
        user_audio_mime=user_mime,
        assistant_audio_key=assistant_key,
        assistant_audio_mime=tts_mime,
        storage_backend=storage_backend,
        citations=citations,
        emergency_alert=is_emergency,
        model_used=f"{settings.LLM_PROVIDER}:{voice_model_name}",
        tts_voice=tts_voice,
    )
    db.add(turn)

    await record_ai_usage(
        db=db,
        user_id=current_user.id,
        feature="voice_stt",
        provider=settings.LLM_PROVIDER,
        model_name=get_whisper_model_name(),
        input_tokens=max(1, len(raw_bytes) // 320),
        output_tokens=estimate_tokens_from_text(transcript),
        latency_ms=stt_latency_ms,
        status="success",
    )
    await record_ai_usage(
        db=db,
        user_id=current_user.id,
        feature="voice_llm",
        provider=settings.LLM_PROVIDER,
        model_name=voice_model_name,
        input_tokens=estimate_tokens_from_text(transcript) + 350,
        output_tokens=estimate_tokens_from_text(reply_text),
        latency_ms=llm_latency_ms,
        status="success",
    )
    await record_ai_usage(
        db=db,
        user_id=current_user.id,
        feature="voice_tts",
        provider=settings.TTS_PROVIDER,
        model_name=tts_voice or settings.TTS_PROVIDER,
        input_tokens=estimate_tokens_from_text(reply_text),
        output_tokens=0,
        latency_ms=tts_latency_ms,
        status="success",
    )

    if sess.title == "New Voice Consultation":
        sess.title = _make_voice_title(transcript)
    if requested_lang != "auto":
        sess.preferred_language = requested_lang
    sess.updated_at = datetime.now(UTC)

    await db.commit()
    await db.refresh(turn)
    return _turn_to_out(
        turn,
        assistant_audio_b64=assistant_audio_b64,
        should_end_session=should_end_session,
    )


@router.get("/turns/{turn_id}/audio/{role}")
async def get_voice_turn_audio(
    turn_id: UUID,
    role: Literal["user", "assistant"],
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    storage: Annotated[AudioStorageProtocol, Depends(get_audio_storage)],
) -> Response:
    """Serve stored patient or AI audio from local storage (owner-only)."""
    turn = await db.scalar(
        select(VoiceTurn).where(
            VoiceTurn.id == turn_id,
            VoiceTurn.user_id == current_user.id,
        )
    )
    if turn is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Voice recording not found",
        )

    key = turn.user_audio_key if role == "user" else turn.assistant_audio_key
    mime = turn.user_audio_mime if role == "user" else turn.assistant_audio_mime
    if not key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audio track is unavailable for this turn",
        )

    audio_bytes = await storage.get_audio(key=key, backend=turn.storage_backend)
    if audio_bytes is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored audio file could not be loaded",
        )

    return Response(
        content=audio_bytes,
        media_type=mime or "audio/mpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_voice_session(
    session_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    storage: Annotated[AudioStorageProtocol, Depends(get_audio_storage)],
) -> Response:
    """Delete a voice consultation session, its turns, and stored local audio."""
    sess = await _get_owned_session(db, session_id, current_user.id)
    turns = (
        await db.scalars(
            select(VoiceTurn).where(
                VoiceTurn.session_id == sess.id,
                VoiceTurn.user_id == current_user.id,
            )
        )
    ).all()

    for turn in turns:
        if turn.user_audio_key:
            await storage.delete_audio(
                key=turn.user_audio_key, backend=turn.storage_backend
            )
        if turn.assistant_audio_key:
            await storage.delete_audio(
                key=turn.assistant_audio_key, backend=turn.storage_backend
            )
        await db.delete(turn)

    await db.delete(sess)
    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
