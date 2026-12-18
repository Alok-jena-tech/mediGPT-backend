import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy import delete, desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.image_observer import extract_image_rag_query, validate_and_encode_image
from app.ai.llm_factory import (
    build_langchain_messages,
    generate_dynamic_follow_ups,
    get_chat_model,
    get_vision_model,
    get_vision_model_name,
    stream_chat_tokens,
)
from app.ai.report_analyzer import extract_lab_report_text
from app.ai.safety import (
    build_medical_image_system_prompt,
    build_medical_system_prompt,
    detect_emergency_symptoms,
)
from app.ai.usage_tracker import estimate_tokens_from_text, record_ai_usage
from app.config import settings
from app.database import get_db
from app.models.chat import Conversation, Message
from app.models.patient import PatientProfile
from app.models.user import User
from app.rag.embeddings import EmbedderProtocol
from app.rag.retriever import format_rag_context_block, retrieve_medical_context
from app.rag.vector_store import VectorStoreProtocol
from app.routes.auth import get_current_user
from app.routes.kb import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_BYTES,
    _sanitize_filename,
    get_kb_embedder,
    get_kb_vector_store,
)
from app.schemas.chat import (
    ChatSendRequest,
    ConversationCreate,
    ConversationOut,
    ConversationRename,
    MessageOut,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["AI Medical Chat"])


def get_llm_factory() -> Callable[[], BaseChatModel]:
    """Return LLM builder function (easily overridable in Pytest)."""
    return get_chat_model


def get_vision_llm_factory() -> Callable[[], BaseChatModel]:
    """Return vision LLM builder function (easily overridable in Pytest)."""
    return get_vision_model


async def _prepare_rag_context(
    *,
    db: AsyncSession,
    query: str,
    embedder: EmbedderProtocol,
    vector_store: VectorStoreProtocol,
) -> tuple[str, list[dict]]:
    _, citations = await retrieve_medical_context(
        db=db,
        query=query,
        embedder=embedder,
        vector_store=vector_store,
    )
    return format_rag_context_block(citations), citations


def _sse_event(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


def _make_title(first_message: str) -> str:
    cleaned = " ".join(first_message.strip().split())
    return cleaned[:60] + ("..." if len(cleaned) > 60 else "")


async def _get_owned_conversation(
    db: AsyncSession, conversation_id: UUID, user_id: UUID
) -> Conversation:
    conv = await db.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
    )
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    return conv


@router.get("/conversations", response_model=list[ConversationOut])
async def list_conversations(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[ConversationOut]:
    """List the logged-in patient's conversations newest-first."""
    rows = (
        await db.scalars(
            select(Conversation)
            .where(Conversation.user_id == current_user.id)
            .order_by(desc(Conversation.updated_at))
        )
    ).all()
    return [ConversationOut.model_validate(row) for row in rows]


@router.post(
    "/conversations",
    response_model=ConversationOut,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation(
    body: ConversationCreate,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ConversationOut:
    """Create a new conversation thread."""
    title = body.title.strip() if body.title and body.title.strip() else "New Medical Chat"
    conv = Conversation(user_id=current_user.id, title=title)
    db.add(conv)
    await db.commit()
    await db.refresh(conv)
    return ConversationOut.model_validate(conv)


@router.patch("/conversations/{conversation_id}", response_model=ConversationOut)
async def rename_conversation(
    conversation_id: UUID,
    body: ConversationRename,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ConversationOut:
    """Rename a conversation owned by the logged-in user."""
    conv = await _get_owned_conversation(db, conversation_id, current_user.id)
    conv.title = body.title.strip()
    conv.updated_at = datetime.now(UTC)
    await db.commit()
    await db.refresh(conv)
    return ConversationOut.model_validate(conv)


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> Response:
    """Delete a conversation and all of its messages."""
    conv = await _get_owned_conversation(db, conversation_id, current_user.id)
    await db.execute(delete(Message).where(Message.conversation_id == conv.id))
    await db.delete(conv)
    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/conversations/{conversation_id}/messages", response_model=list[MessageOut])
async def get_conversation_messages(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[MessageOut]:
    """Return ordered messages inside a conversation."""
    await _get_owned_conversation(db, conversation_id, current_user.id)
    rows = (
        await db.scalars(
            select(Message)
            .join(Conversation, Message.conversation_id == Conversation.id)
            .where(
                Conversation.id == conversation_id,
                Conversation.user_id == current_user.id,
            )
            .order_by(Message.created_at.asc())
        )
    ).all()
    return [MessageOut.model_validate(row) for row in rows]


async def _stream_chat_response(
    *,
    conv: Conversation,
    current_user: User,
    db: AsyncSession,
    model: BaseChatModel,
    embedder: EmbedderProtocol,
    vector_store: VectorStoreProtocol,
    display_user_text: str,
    llm_user_text: str,
    rag_query: str,
    title_seed: str,
    image_data_url: str | None = None,
    system_prompt_builder: Callable[..., str] = build_medical_system_prompt,
    model_name_override: str | None = None,
    usage_feature: str = "chat",
) -> StreamingResponse:
    """Shared SSE streaming flow for plain chat prompts, PDF/text reports, and medical images."""
    is_emergency, emergency_msg = detect_emergency_symptoms(llm_user_text[:3000])

    # Load last 10 messages for context BEFORE appending the new prompt
    recent_rows = (
        await db.scalars(
            select(Message)
            .where(Message.conversation_id == conv.id)
            .order_by(desc(Message.created_at))
            .limit(10)
        )
    ).all()
    history_pairs = [(m.role, m.content) for m in reversed(recent_rows)]

    profile = await db.scalar(
        select(PatientProfile).where(PatientProfile.user_id == current_user.id)
    )
    rag_block, citations = await _prepare_rag_context(
        db=db,
        query=rag_query[:1000],
        embedder=embedder,
        vector_store=vector_store,
    )
    system_prompt = system_prompt_builder(
        profile=profile,
        is_emergency=is_emergency,
        rag_context=rag_block,
    )
    lc_messages = build_langchain_messages(
        system_prompt=system_prompt,
        history_rows=history_pairs,
        user_message=llm_user_text,
        image_data_url=image_data_url,
    )

    user_msg = Message(
        conversation_id=conv.id,
        user_id=current_user.id,
        role="user",
        content=display_user_text,
        emergency_alert=is_emergency,
        follow_ups=[],
    )
    db.add(user_msg)
    if conv.title == "New Medical Chat":
        conv.title = _make_title(title_seed)
    conv.updated_at = datetime.now(UTC)
    await db.commit()
    await db.refresh(user_msg)

    active_provider = settings.LLM_PROVIDER
    active_model_name = model_name_override or settings.LLM_MODEL
    est_prompt_tokens = estimate_tokens_from_text(
        f"{system_prompt}\n{llm_user_text}"
    ) + sum(estimate_tokens_from_text(text) for _, text in history_pairs) + (500 if image_data_url else 0)

    async def event_stream():
        yield _sse_event(
            "meta",
            {
                "emergency_alert": is_emergency,
                "emergency_message": emergency_msg,
                "user_message": MessageOut.model_validate(user_msg).model_dump(mode="json"),
                "conversation_title": conv.title,
                "citations": citations,
            },
        )

        started_at = time.perf_counter()
        token_usage: dict[str, int] = {}
        collected_chunks: list[str] = []
        try:
            async for token in stream_chat_tokens(
                model=model,
                messages=lc_messages,
                usage_out=token_usage,
            ):
                collected_chunks.append(token)
                yield _sse_event("token", {"token": token})
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM streaming failed (%s): %s", type(exc).__name__, exc)
            await record_ai_usage(
                db=db,
                user_id=current_user.id,
                feature=usage_feature,
                provider=active_provider,
                model_name=active_model_name,
                input_tokens=est_prompt_tokens,
                output_tokens=0,
                latency_ms=int((time.perf_counter() - started_at) * 1000),
                status="error",
            )
            await db.commit()
            yield _sse_event(
                "error",
                {"message": "Unable to generate AI response right now. Check your LLM API key."},
            )
            return

        full_reply = "".join(collected_chunks).strip()
        if not full_reply:
            full_reply = (
                "I could not generate a complete answer. Please try asking again or "
                "consult a qualified healthcare professional."
            )

        follow_ups = await generate_dynamic_follow_ups(
            model=model,
            user_message=display_user_text,
            assistant_reply=full_reply,
            is_emergency=is_emergency,
        )
        ai_msg = Message(
            conversation_id=conv.id,
            user_id=current_user.id,
            role="assistant",
            content=full_reply,
            emergency_alert=is_emergency,
            follow_ups=follow_ups,
            citations=citations,
            model_used=f"{active_provider}:{active_model_name}",
        )
        db.add(ai_msg)
        await record_ai_usage(
            db=db,
            user_id=current_user.id,
            feature=usage_feature,
            provider=active_provider,
            model_name=active_model_name,
            input_tokens=token_usage.get("input_tokens") or est_prompt_tokens,
            output_tokens=token_usage.get("output_tokens") or estimate_tokens_from_text(full_reply),
            latency_ms=int((time.perf_counter() - started_at) * 1000),
            status="success",
        )
        conv.updated_at = datetime.now(UTC)
        await db.commit()
        await db.refresh(ai_msg)

        yield _sse_event(
            "done",
            {
                "message": MessageOut.model_validate(ai_msg).model_dump(mode="json"),
                "conversation_title": conv.title,
            },
        )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/conversations/{conversation_id}/stream")
async def stream_chat_message(
    conversation_id: UUID,
    body: ChatSendRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    llm_factory: Annotated[Callable[[], BaseChatModel], Depends(get_llm_factory)],
    embedder: Annotated[EmbedderProtocol, Depends(get_kb_embedder)],
    vector_store: Annotated[VectorStoreProtocol, Depends(get_kb_vector_store)],
) -> StreamingResponse:
    """Save user prompt, check clinical safety, inject patient memory, and stream AI reply."""
    conv = await _get_owned_conversation(db, conversation_id, current_user.id)
    model = llm_factory()
    user_text = body.content.strip()

    return await _stream_chat_response(
        conv=conv,
        current_user=current_user,
        db=db,
        model=model,
        embedder=embedder,
        vector_store=vector_store,
        display_user_text=user_text,
        llm_user_text=user_text,
        rag_query=user_text,
        title_seed=user_text,
    )


@router.post("/conversations/{conversation_id}/stream-file")
async def stream_chat_with_file(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    llm_factory: Annotated[Callable[[], BaseChatModel], Depends(get_llm_factory)],
    embedder: Annotated[EmbedderProtocol, Depends(get_kb_embedder)],
    vector_store: Annotated[VectorStoreProtocol, Depends(get_kb_vector_store)],
    file: Annotated[UploadFile, File(...)],
    content: Annotated[str, Form()] = "",
) -> StreamingResponse:
    """Attach a PDF/TXT/MD medical report directly in chat and stream an explanation."""
    conv = await _get_owned_conversation(db, conversation_id, current_user.id)

    safe_name = _sanitize_filename(file.filename or "report.pdf")
    if Path(safe_name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .pdf, .txt, and .md files can be attached in chat.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Attached file is empty.",
        )
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Attached file exceeds the 15 MB upload limit.",
        )

    model = llm_factory()

    tmp_dir = Path(settings.REPORT_UPLOAD_DIR) / "chat_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"{uuid4()}_{safe_name}"
    tmp_path.write_bytes(raw_bytes)
    try:
        _, extracted_text = await extract_lab_report_text(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    user_prompt = content.strip() or "Please explain this attached medical document clearly."
    display_text = f"Attached file: {safe_name}\n\n{user_prompt}"
    llm_prompt = (
        f"{user_prompt}\n\n"
        f"[ATTACHED DOCUMENT: {safe_name}]\n"
        f"{extracted_text[:8000]}"
    )

    return await _stream_chat_response(
        conv=conv,
        current_user=current_user,
        db=db,
        model=model,
        embedder=embedder,
        vector_store=vector_store,
        display_user_text=display_text,
        llm_user_text=llm_prompt,
        rag_query=f"{user_prompt} {extracted_text[:600]}",
        title_seed=content.strip() or Path(safe_name).stem.replace("_", " "),
        usage_feature="chat_file",
    )


@router.post("/conversations/{conversation_id}/stream-image")
async def stream_chat_with_image(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    vision_llm_factory: Annotated[
        Callable[[], BaseChatModel], Depends(get_vision_llm_factory)
    ],
    embedder: Annotated[EmbedderProtocol, Depends(get_kb_embedder)],
    vector_store: Annotated[VectorStoreProtocol, Depends(get_kb_vector_store)],
    file: Annotated[UploadFile, File(...)],
    content: Annotated[str, Form()] = "",
) -> StreamingResponse:
    """Attach a medical image (.png, .jpg, .jpeg, .webp) and stream safe non-diagnostic observations."""
    conv = await _get_owned_conversation(db, conversation_id, current_user.id)

    safe_name = _sanitize_filename(file.filename or "medical_image.png")
    raw_bytes = await file.read()
    _, data_url = validate_and_encode_image(safe_name, raw_bytes)

    model = vision_llm_factory()
    vision_model_name = get_vision_model_name()
    user_prompt = (
        content.strip()
        or "Please share safe, non-diagnostic observations about this medical image and what questions I should ask a doctor."
    )
    visual_keywords = ""
    if vector_store.is_configured:
        kw_started_at = time.perf_counter()
        visual_keywords = await extract_image_rag_query(
            model=model,
            image_data_url=data_url,
            user_prompt=user_prompt,
        )
        await record_ai_usage(
            db=db,
            user_id=current_user.id,
            feature="image",
            provider=settings.LLM_PROVIDER,
            model_name=vision_model_name,
            input_tokens=estimate_tokens_from_text(user_prompt) + 500,
            output_tokens=estimate_tokens_from_text(visual_keywords),
            latency_ms=int((time.perf_counter() - kw_started_at) * 1000),
            status="success",
        )
    rag_search_query = (
        f"{user_prompt} {visual_keywords}".strip()
        if visual_keywords
        else user_prompt
    )
    display_text = f"Attached image: {safe_name}\n\n{user_prompt}"

    return await _stream_chat_response(
        conv=conv,
        current_user=current_user,
        db=db,
        model=model,
        embedder=embedder,
        vector_store=vector_store,
        display_user_text=display_text,
        llm_user_text=user_prompt,
        rag_query=rag_search_query,
        title_seed=content.strip() or Path(safe_name).stem.replace("_", " "),
        image_data_url=data_url,
        system_prompt_builder=build_medical_image_system_prompt,
        model_name_override=vision_model_name,
        usage_feature="image",
    )


@router.post("/messages/{message_id}/regenerate")
async def regenerate_assistant_message(
    message_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    llm_factory: Annotated[Callable[[], BaseChatModel], Depends(get_llm_factory)],
    embedder: Annotated[EmbedderProtocol, Depends(get_kb_embedder)],
    vector_store: Annotated[VectorStoreProtocol, Depends(get_kb_vector_store)],
) -> StreamingResponse:
    """Regenerate an assistant message or new answer using the preceding user prompt."""
    row = (
        await db.execute(
            select(Message, Conversation)
            .join(Conversation, Message.conversation_id == Conversation.id)
            .where(
                Message.id == message_id,
                Conversation.user_id == current_user.id,
            )
        )
    ).first()
    if row is None or row[0].role != "assistant":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Assistant message not found",
        )

    target_msg, conv = row
    model = llm_factory()

    # Load messages up to target_msg to find the preceding user prompt + prior history
    prior_msgs = (
        await db.scalars(
            select(Message)
            .where(
                Message.conversation_id == conv.id,
                Message.created_at <= target_msg.created_at,
                Message.id != target_msg.id,
            )
            .order_by(Message.created_at.asc())
        )
    ).all()

    last_user_msg = next(
        (m for m in reversed(prior_msgs) if m.role == "user"),
        None,
    )
    if last_user_msg is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No user prompt found to regenerate",
        )

    history_pairs = [
        (m.role, m.content)
        for m in prior_msgs[:-1][-10:]
    ]
    is_emergency, emergency_msg = detect_emergency_symptoms(last_user_msg.content)

    profile = await db.scalar(
        select(PatientProfile).where(PatientProfile.user_id == current_user.id)
    )
    rag_block, citations = await _prepare_rag_context(
        db=db,
        query=last_user_msg.content,
        embedder=embedder,
        vector_store=vector_store,
    )
    system_prompt = build_medical_system_prompt(
        profile=profile,
        is_emergency=is_emergency,
        rag_context=rag_block,
    )
    lc_messages = build_langchain_messages(
        system_prompt=system_prompt,
        history_rows=history_pairs,
        user_message=last_user_msg.content,
    )

    est_prompt_tokens = estimate_tokens_from_text(
        f"{system_prompt}\n{last_user_msg.content}"
    ) + sum(estimate_tokens_from_text(text) for _, text in history_pairs)

    async def event_stream():
        yield _sse_event(
            "meta",
            {
                "emergency_alert": is_emergency,
                "emergency_message": emergency_msg,
                "replaced_message_id": str(target_msg.id),
                "conversation_title": conv.title,
                "citations": citations,
            },
        )

        started_at = time.perf_counter()
        token_usage: dict[str, int] = {}
        collected: list[str] = []
        try:
            async for token in stream_chat_tokens(
                model=model,
                messages=lc_messages,
                usage_out=token_usage,
            ):
                collected.append(token)
                yield _sse_event("token", {"token": token})
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM regenerate failed (%s): %s", type(exc).__name__, exc)
            await record_ai_usage(
                db=db,
                user_id=current_user.id,
                feature="chat",
                provider=settings.LLM_PROVIDER,
                model_name=settings.LLM_MODEL,
                input_tokens=est_prompt_tokens,
                output_tokens=0,
                latency_ms=int((time.perf_counter() - started_at) * 1000),
                status="error",
            )
            await db.commit()
            yield _sse_event(
                "error",
                {"message": "Unable to regenerate response right now."},
            )
            return

        new_content = "".join(collected).strip() or target_msg.content
        target_msg.content = new_content
        target_msg.emergency_alert = is_emergency
        target_msg.follow_ups = await generate_dynamic_follow_ups(
            model=model,
            user_message=last_user_msg.content,
            assistant_reply=new_content,
            is_emergency=is_emergency,
        )
        target_msg.citations = citations
        target_msg.model_used = f"{settings.LLM_PROVIDER}:{settings.LLM_MODEL}"
        await record_ai_usage(
            db=db,
            user_id=current_user.id,
            feature="chat",
            provider=settings.LLM_PROVIDER,
            model_name=settings.LLM_MODEL,
            input_tokens=token_usage.get("input_tokens") or est_prompt_tokens,
            output_tokens=token_usage.get("output_tokens") or estimate_tokens_from_text(new_content),
            latency_ms=int((time.perf_counter() - started_at) * 1000),
            status="success",
        )
        conv.updated_at = datetime.now(UTC)
        await db.commit()
        await db.refresh(target_msg)

        yield _sse_event(
            "done",
            {
                "message": MessageOut.model_validate(target_msg).model_dump(mode="json"),
                "conversation_title": conv.title,
            },
        )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
