import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.observability import AiUsageLog

logger = logging.getLogger(__name__)

# Approximate USD per 1M tokens (input, output) for cost analytics estimation
MODEL_TOKEN_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.75),
    "openai/gpt-oss-20b": (0.10, 0.50),
    "qwen/qwen3.8-27b": (0.20, 0.60),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
}

# Approximate USD per request for Whisper STT & TTS
AUDIO_FLAT_COST_USD: dict[str, float] = {
    "whisper-large-v3-turbo": 0.0004,
    "whisper-large-v3": 0.0008,
    "whisper-1": 0.0015,
    "openai:alloy": 0.0030,
}


def estimate_tokens_from_text(text: str) -> int:
    """Fast 4-chars-per-token heuristic when a provider/mock omits usage metadata."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    return max(1, len(cleaned) // 4)


def estimate_ai_cost_usd(
    *,
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    feature: str,
) -> float:
    """Estimate USD cost for an LLM, Vision, Whisper STT, or TTS call."""
    normalized = model_name.strip()
    if feature in ("voice_stt", "voice_tts"):
        if normalized in AUDIO_FLAT_COST_USD:
            return AUDIO_FLAT_COST_USD[normalized]
        # Edge TTS is free; Groq Orpheus is negligible per short clip
        return 0.0002 if "orpheus" in normalized.lower() else 0.0

    in_rate, out_rate = MODEL_TOKEN_PRICING_PER_1M.get(normalized, (0.20, 0.60))
    cost = (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate
    return round(cost, 6)


async def record_ai_usage(
    db: AsyncSession,
    *,
    user_id: UUID | None,
    feature: str,
    provider: str,
    model_name: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    latency_ms: int = 0,
    status: str = "success",
) -> None:
    """Persist an AiUsageLog row safely without breaking the user request on log errors."""
    try:
        cost = estimate_ai_cost_usd(
            model_name=model_name,
            input_tokens=max(0, input_tokens),
            output_tokens=max(0, output_tokens),
            feature=feature,
        )
        entry = AiUsageLog(
            user_id=user_id,
            feature=feature,
            provider=provider,
            model_name=model_name,
            input_tokens=max(0, input_tokens),
            output_tokens=max(0, output_tokens),
            latency_ms=max(0, latency_ms),
            estimated_cost_usd=cost,
            status=status,
        )
        db.add(entry)
        await db.commit()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not persist ai_usage_logs entry: %s", exc)
