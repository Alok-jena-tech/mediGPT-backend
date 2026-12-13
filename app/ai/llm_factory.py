import json
import logging
from collections.abc import AsyncIterator

from fastapi import HTTPException, status
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from app.ai.safety import suggest_follow_up_questions
from app.config import settings

logger = logging.getLogger(__name__)


def get_chat_model() -> BaseChatModel:
    """Return a configured LangChain chat model (Groq by default, OpenAI optional)."""
    provider = settings.LLM_PROVIDER.strip().lower()

    if provider == "groq":
        if not settings.GROQ_API_KEY:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="GROQ_API_KEY is not configured in backend/.env yet.",
            )
        return ChatGroq(
            api_key=settings.GROQ_API_KEY,
            model=settings.LLM_MODEL,
            temperature=0.2,
            streaming=True,
        )

    if provider == "openai":
        if not settings.OPENAI_API_KEY:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OPENAI_API_KEY is not configured in backend/.env yet.",
            )
        return ChatOpenAI(
            api_key=settings.OPENAI_API_KEY,
            model=settings.LLM_MODEL,
            temperature=0.2,
            streaming=True,
        )

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Unsupported LLM_PROVIDER: {settings.LLM_PROVIDER}",
    )


def build_langchain_messages(
    *,
    system_prompt: str,
    history_rows: list[tuple[str, str]],
    user_message: str,
) -> list[BaseMessage]:
    """Convert conversation history into LangChain message objects."""
    lc_messages: list[BaseMessage] = [SystemMessage(content=system_prompt)]
    for role, content in history_rows:
        if role == "user":
            lc_messages.append(HumanMessage(content=content))
        elif role == "assistant":
            lc_messages.append(AIMessage(content=content))
    lc_messages.append(HumanMessage(content=user_message))
    return lc_messages


async def stream_chat_tokens(
    *,
    model: BaseChatModel,
    messages: list[BaseMessage],
) -> AsyncIterator[str]:
    """Stream text chunks from any LangChain chat model asynchronously."""
    async for chunk in model.astream(messages):
        text = chunk.content if isinstance(chunk.content, str) else ""
        if text:
            yield text


def _parse_follow_up_json(raw_text: str) -> list[str]:
    """Extract up to 3 clean follow-up questions from a JSON array string."""
    cleaned = raw_text.strip()
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []

    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return []

    if not isinstance(parsed, list):
        return []

    questions: list[str] = []
    for item in parsed:
        if isinstance(item, str):
            q = " ".join(item.strip().split())
            if q:
                questions.append(q[:140])
        if len(questions) == 3:
            break
    return questions


async def generate_dynamic_follow_ups(
    *,
    model: BaseChatModel,
    user_message: str,
    assistant_reply: str,
    is_emergency: bool,
) -> list[str]:
    """Generate 3 topic-specific follow-up questions using the LLM with static fallback."""
    if is_emergency or not hasattr(model, "ainvoke"):
        return suggest_follow_up_questions(user_message, is_emergency)

    prompt_messages: list[BaseMessage] = [
        SystemMessage(
            content=(
                "Generate exactly 3 short, practical follow-up questions a patient might ask next "
                "based on the conversation below. Do not diagnose or prescribe. "
                'Return ONLY a valid JSON array of 3 strings, like ["Question 1?", "Question 2?", "Question 3?"].'
            )
        ),
        HumanMessage(
            content=(
                f"Patient question: {user_message[:600]}\n\n"
                f"Assistant answer summary: {assistant_reply[:1200]}"
            )
        ),
    ]

    try:
        response = await model.ainvoke(prompt_messages)
        raw = response.content if isinstance(response.content, str) else ""
        dynamic_questions = _parse_follow_up_json(raw)
        if dynamic_questions:
            return dynamic_questions
    except Exception as exc:  # noqa: BLE001
        logger.debug("Dynamic follow-ups fallback triggered (%s)", type(exc).__name__)

    return suggest_follow_up_questions(user_message, is_emergency)
