import logging
import re
from pathlib import Path

import edge_tts
from fastapi import HTTPException, status
from groq import APIStatusError as GroqAPIStatusError
from groq import AsyncGroq
from langchain_core.language_models.chat_models import BaseChatModel
from openai import APIStatusError as OpenAIAPIStatusError
from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.llm_factory import build_langchain_messages
from app.ai.safety import build_medical_system_prompt, detect_emergency_symptoms
from app.config import settings
from app.models.patient import PatientProfile
from app.rag.embeddings import EmbedderProtocol
from app.rag.retriever import format_rag_context_block, retrieve_medical_context
from app.rag.vector_store import VectorStoreProtocol

logger = logging.getLogger(__name__)

MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB audio upload cap

AUDIO_EXT_TO_MIME: dict[str, str] = {
    ".webm": "audio/webm",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".mpeg": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
}

LANGUAGE_CATALOG: list[dict[str, str]] = [
    {"code": "auto", "label": "Auto-detect", "native_name": "Auto", "tts_voice": "en-US-AvaNeural"},
    {"code": "en", "label": "English", "native_name": "English", "tts_voice": "en-US-AvaNeural"},
    {"code": "hi", "label": "Hindi", "native_name": "हिन्दी", "tts_voice": "hi-IN-SwaraNeural"},
    {"code": "es", "label": "Spanish", "native_name": "Español", "tts_voice": "es-ES-ElviraNeural"},
    {"code": "fr", "label": "French", "native_name": "Français", "tts_voice": "fr-FR-DeniseNeural"},
    {"code": "ar", "label": "Arabic", "native_name": "العربية", "tts_voice": "ar-SA-ZariyahNeural"},
    {"code": "de", "label": "German", "native_name": "Deutsch", "tts_voice": "de-DE-KatjaNeural"},
    {"code": "pt", "label": "Portuguese", "native_name": "Português", "tts_voice": "pt-BR-FranciscaNeural"},
    {"code": "ta", "label": "Tamil", "native_name": "தமிழ்", "tts_voice": "ta-IN-PallaviNeural"},
    {"code": "bn", "label": "Bengali", "native_name": "বাংলা", "tts_voice": "bn-IN-TanishaaNeural"},
    {"code": "mr", "label": "Marathi", "native_name": "मराठी", "tts_voice": "mr-IN-AarohiNeural"},
    {"code": "te", "label": "Telugu", "native_name": "తెలుగు", "tts_voice": "te-IN-ShrutiNeural"},
    {"code": "gu", "label": "Gujarati", "native_name": "ગુજરાતી", "tts_voice": "gu-IN-DhwaniNeural"},
    {"code": "pa", "label": "Punjabi", "native_name": "ਪੰਜਾਬੀ", "tts_voice": "pa-IN-OjasNeural"},
    {"code": "ur", "label": "Urdu", "native_name": "اردو", "tts_voice": "ur-IN-GulNeural"},
    {"code": "kn", "label": "Kannada", "native_name": "ಕನ್ನಡ", "tts_voice": "kn-IN-SapnaNeural"},
    {"code": "ml", "label": "Malayalam", "native_name": "മലയാളം", "tts_voice": "ml-IN-SobhanaNeural"},
    {"code": "zh", "label": "Chinese", "native_name": "中文", "tts_voice": "zh-CN-XiaoxiaoNeural"},
    {"code": "ja", "label": "Japanese", "native_name": "日本語", "tts_voice": "ja-JP-NanamiNeural"},
    {"code": "ko", "label": "Korean", "native_name": "한국어", "tts_voice": "ko-KR-SunHiNeural"},
    {"code": "it", "label": "Italian", "native_name": "Italiano", "tts_voice": "it-IT-ElsaNeural"},
    {"code": "ru", "label": "Russian", "native_name": "Русский", "tts_voice": "ru-RU-SvetlanaNeural"},
]

_LANGUAGE_BY_CODE = {item["code"]: item for item in LANGUAGE_CATALOG}
_LANGUAGE_NAME_TO_CODE = {item["label"].lower(): item["code"] for item in LANGUAGE_CATALOG}

END_CONVERSATION_TAG = "[END_CONVERSATION]"

STOP_CONVERSATION_PHRASES: tuple[str, ...] = (
    # English
    "stop conversation",
    "stop the conversation",
    "stop our conversation",
    "let's stop",
    "lets stop",
    "end conversation",
    "end the conversation",
    "end our conversation",
    "stop listening",
    "stop talking",
    "close voice",
    "goodbye",
    "bye bye",
    "that's all for now",
    "thats all for now",
    # Hindi & Hinglish
    "बातचीत बंद",
    "बात बंद",
    "बंद करो",
    "बंद करते हैं",
    "रुक जाओ",
    "बस इतना ही",
    "अलविदा",
    "baat band",
    "baatchit band",
    "band karo",
    "band karte hain",
    "ruk jao",
    "bas itna hi",
    # Gujarati / Marathi / Tamil / Spanish / French / Arabic
    "બંધ કરો",
    "વાત બંધ",
    "संभाषण थांबवा",
    "बंद करा",
    "நிறுத்து",
    "detener la conversación",
    "terminar la conversación",
    "parar la conversación",
    "arrêter la conversation",
    "terminer la conversation",
    "أوقف المحادثة",
    "أنهي المحادثة",
    "توقف عن الاستماع",
)


def detect_stop_intent(transcript: str) -> bool:
    """Detect explicit multilingual phrases asking to end the voice conversation."""
    lowered = " ".join(transcript.lower().strip().split())
    cleaned = re.sub(r"[.!?,।]+$", "", lowered).strip()
    if cleaned in {"stop", "bye", "exit", "quit", "बंद", "अलविदा", "रुकिए", "adiós", "au revoir"}:
        return True
    return any(phrase in cleaned for phrase in STOP_CONVERSATION_PHRASES)


def detect_language_from_script(text: str) -> str | None:
    """Detect language code from non-Latin Unicode script ranges as a reliable fallback."""
    for ch in text:
        code = ord(ch)
        if 0x0900 <= code <= 0x097F:
            return "hi"
        if 0x0A80 <= code <= 0x0AFF:
            return "gu"
        if 0x0A00 <= code <= 0x0A7F:
            return "pa"
        if 0x0980 <= code <= 0x09FF:
            return "bn"
        if 0x0B80 <= code <= 0x0BFF:
            return "ta"
        if 0x0C00 <= code <= 0x0C7F:
            return "te"
        if 0x0C80 <= code <= 0x0CFF:
            return "kn"
        if 0x0D00 <= code <= 0x0D7F:
            return "ml"
        if 0x0600 <= code <= 0x06FF:
            return "ar"
        if 0x4E00 <= code <= 0x9FFF:
            return "zh"
        if 0x3040 <= code <= 0x30FF:
            return "ja"
        if 0xAC00 <= code <= 0xD7AF:
            return "ko"
        if 0x0400 <= code <= 0x04FF:
            return "ru"
    return None


def normalize_language_code(raw_language: str | None) -> str:
    """Normalize Whisper language names or ISO codes (e.g. 'hindi' -> 'hi', 'en-US' -> 'en')."""
    if not raw_language:
        return "en"
    cleaned = raw_language.strip().lower()
    if cleaned in _LANGUAGE_BY_CODE and cleaned != "auto":
        return cleaned
    if cleaned in _LANGUAGE_NAME_TO_CODE:
        return _LANGUAGE_NAME_TO_CODE[cleaned]
    prefix = cleaned.split("-")[0].split("_")[0]
    if prefix in _LANGUAGE_BY_CODE and prefix != "auto":
        return prefix
    return "en"


def validate_audio_upload(
    filename: str, raw_bytes: bytes, content_type: str | None = None
) -> tuple[str, str]:
    """Validate uploaded browser or file audio bytes and return (ext, mime_type)."""
    ext = Path(filename or "recording.webm").suffix.lower()
    if ext not in AUDIO_EXT_TO_MIME:
        if content_type:
            base_ct = content_type.split(";")[0].strip().lower()
            matched_ext = next(
                (k for k, v in AUDIO_EXT_TO_MIME.items() if v == base_ct),
                None,
            )
            if matched_ext:
                ext = matched_ext
        if ext not in AUDIO_EXT_TO_MIME:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Supported audio formats: .webm, .wav, .mp3, .m4a, .ogg, .flac.",
            )

    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Recorded audio is empty. Please speak and try again.",
        )

    if len(raw_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Audio exceeds the 15 MB upload limit.",
        )

    mime_type = (
        content_type.split(";")[0].strip().lower()
        if content_type and content_type.startswith("audio/")
        else AUDIO_EXT_TO_MIME[ext]
    )
    return ext, mime_type


def get_whisper_model_name() -> str:
    configured = settings.WHISPER_MODEL.strip()
    if configured:
        return configured
    provider = settings.LLM_PROVIDER.strip().lower()
    return "whisper-1" if provider == "openai" else "whisper-large-v3-turbo"


async def transcribe_audio_with_whisper(
    *,
    audio_bytes: bytes,
    filename: str,
    language: str = "auto",
) -> tuple[str, str]:
    """Transcribe multilingual speech audio via Groq or OpenAI Whisper STT."""
    provider = settings.LLM_PROVIDER.strip().lower()
    model_name = get_whisper_model_name()
    lang_hint = None if not language or language == "auto" else normalize_language_code(language)

    file_tuple = (filename, audio_bytes)

    try:
        if provider == "openai" or (not settings.GROQ_API_KEY and settings.OPENAI_API_KEY):
            if not settings.OPENAI_API_KEY:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="OPENAI_API_KEY is required for Whisper speech-to-text.",
                )
            client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
            res = await client.audio.transcriptions.create(
                file=file_tuple,
                model=model_name if provider == "openai" else "whisper-1",
                response_format="verbose_json",
                **(({"language": lang_hint}) if lang_hint else {}),
            )
        else:
            if not settings.GROQ_API_KEY:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="GROQ_API_KEY is required for Whisper speech-to-text.",
                )
            client = AsyncGroq(api_key=settings.GROQ_API_KEY)
            res = await client.audio.transcriptions.create(
                file=file_tuple,
                model=model_name,
                response_format="verbose_json",
                **(({"language": lang_hint}) if lang_hint else {}),
            )
    except (GroqAPIStatusError, OpenAIAPIStatusError) as exc:
        logger.warning("Whisper STT failed (%s): %s", exc.status_code, exc)
        if exc.status_code in (413, 429):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Voice transcription rate limit reached. Please wait a few seconds and try again.",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not transcribe audio right now. Please try speaking again.",
        ) from exc

    transcript = str(getattr(res, "text", "") or "").strip()
    if not transcript:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not detect any speech in the audio. Please speak clearly and try again.",
        )

    raw_detected = getattr(res, "language", None)
    if lang_hint:
        detected_code = lang_hint
    else:
        script_lang = detect_language_from_script(transcript)
        whisper_code = normalize_language_code(str(raw_detected) if raw_detected else "en")
        detected_code = script_lang or whisper_code
    return transcript, detected_code


def clean_text_for_speech(markdown_text: str) -> str:
    """Strip Markdown punctuation so TTS reads the medical reply naturally."""
    text = re.sub(r"```[\s\S]*?```", " ", markdown_text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_~>#|]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:3000]


async def generate_voice_medical_reply(
    *,
    db: AsyncSession,
    model: BaseChatModel,
    embedder: EmbedderProtocol,
    vector_store: VectorStoreProtocol,
    profile: PatientProfile | None,
    history_pairs: list[tuple[str, str]],
    transcript: str,
    target_language: str,
) -> tuple[str, list[dict], bool, bool]:
    """Run safety checks, RAG retrieval, and multilingual LLM reply for voice consultation."""
    explicit_stop = detect_stop_intent(transcript)
    is_emergency, _ = detect_emergency_symptoms(transcript[:3000])
    citations: list[dict] = []
    if not explicit_stop:
        _, citations = await retrieve_medical_context(
            db=db,
            query=transcript[:1000],
            embedder=embedder,
            vector_store=vector_store,
        )
    rag_block = format_rag_context_block(citations)
    base_prompt = build_medical_system_prompt(
        profile=profile,
        is_emergency=is_emergency,
        rag_context=rag_block,
    )
    lang_info = _LANGUAGE_BY_CODE.get(target_language, _LANGUAGE_BY_CODE["en"])
    voice_prompt = (
        f"{base_prompt}\n"
        f"VOICE ASSISTANT INSTRUCTIONS:\n"
        f"- Reply strictly in {lang_info['label']} ({lang_info['native_name']}) for THIS turn, even if earlier turns in the conversation were in another language. Never claim you can only speak one language.\n"
        f"- Keep the spoken reply natural, warm, and concise (around 60-110 words, 3-5 short sentences) so it loads fast and sounds like a real conversation, while still including safety guidance or 1 doctor question.\n"
        f"- If the patient is clearly asking to stop, end, or say goodbye to this voice conversation (in ANY language), reply with a brief warm farewell in their language and append the exact tag {END_CONVERSATION_TAG} at the very end. Do NOT append {END_CONVERSATION_TAG} for medical questions like 'Should I stop taking a medicine?'."
    )

    lc_messages = build_langchain_messages(
        system_prompt=voice_prompt,
        history_rows=history_pairs,
        user_message=transcript,
    )
    try:
        response = await model.ainvoke(lc_messages)
    except (GroqAPIStatusError, OpenAIAPIStatusError) as exc:
        logger.warning("Voice LLM failed (%s): %s", exc.status_code, exc)
        if exc.status_code in (413, 429):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="AI voice rate limit reached. Please wait a few seconds and try again.",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to reach the AI model right now. Please try again.",
        ) from exc
    raw_reply = (
        response.content.strip()
        if isinstance(response.content, str) and response.content.strip()
        else "I could not generate a response right now. Please try again or consult a doctor."
    )
    llm_marked_stop = END_CONVERSATION_TAG in raw_reply
    reply_text = raw_reply.replace(END_CONVERSATION_TAG, "").strip()
    if not reply_text:
        reply_text = "Okay, ending our voice conversation now. Take care!"
    should_end_session = explicit_stop or llm_marked_stop
    return reply_text, citations, is_emergency, should_end_session


# (
#     b"audio_binary_data",
#     "audio/mpeg",
#     "mp3",
#     "openai:alloy"
# )return this format
async def synthesize_speech(
    *,
    text: str,
    language_code: str,
) -> tuple[bytes | None, str | None, str | None, str | None]:
    """Generate multilingual TTS audio bytes; returns (bytes, mime_type, ext, voice_name)."""
    speech_text = clean_text_for_speech(text)
    if not speech_text:
        return None, None, None, None

    lang_entry = _LANGUAGE_BY_CODE.get(
        normalize_language_code(language_code), _LANGUAGE_BY_CODE["en"]
    )
    tts_provider = settings.TTS_PROVIDER.strip().lower()

    if tts_provider == "openai" and settings.OPENAI_API_KEY:
        try:
            client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
            speech = await client.audio.speech.create(
                model="tts-1",
                voice="alloy",
                input=speech_text,
                response_format="mp3",
            )
            return speech.content, "audio/mpeg", "mp3", "openai:alloy"
        except Exception as exc:  # noqa: BLE001
            logger.warning("OpenAI TTS failed, trying Edge TTS fallback: %s", exc)

    if tts_provider == "groq" and settings.GROQ_API_KEY:
        groq_voice = (
            ("canopylabs/orpheus-arabic-saudi", "fahad")
            if lang_entry["code"] == "ar"
            else ("canopylabs/orpheus-v1-english", "troy")
            if lang_entry["code"] == "en"
            else None
        )
        if groq_voice is not None:
            try:
                client = AsyncGroq(api_key=settings.GROQ_API_KEY)
                speech = await client.audio.speech.create(
                    model=groq_voice[0],
                    voice=groq_voice[1],
                    input=speech_text[:1000],
                    response_format="wav",
                )
                return speech.content, "audio/wav", "wav", f"{groq_voice[0]}:{groq_voice[1]}"
            except Exception as exc:  # noqa: BLE001
                logger.warning("Groq Orpheus TTS failed, trying Edge TTS fallback: %s", exc)

    # Default multilingual TTS via Edge neural voices (supports Hindi, English, Spanish, Arabic, etc.)
    voice_name = lang_entry["tts_voice"]
    try:
        communicate = edge_tts.Communicate(speech_text, voice_name)
        audio_chunks: list[bytes] = []
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                audio_chunks.append(chunk["data"])
        if audio_chunks:
            return b"".join(audio_chunks), "audio/mpeg", "mp3", voice_name
    except Exception as exc:  # noqa: BLE001
        logger.warning("Edge TTS failed (text reply still preserved): %s", exc)

    return None, None, None, None
