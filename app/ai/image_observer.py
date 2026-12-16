import base64
import logging
from pathlib import Path

from fastapi import HTTPException, status
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB limit for multimodal base64 payloads

_EXT_TO_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def detect_image_mime(raw_bytes: bytes) -> str | None:
    """Verify actual image magic bytes and return the canonical MIME type."""
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    return None


def validate_and_encode_image(filename: str, raw_bytes: bytes) -> tuple[str, str]:
    """Validate uploaded medical image bytes and return (mime_type, data_url)."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .jpg, .jpeg, .png, and .webp medical images are supported.",
        )

    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image is empty.",
        )

    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Image exceeds the 5 MB upload limit.",
        )

    detected_mime = detect_image_mime(raw_bytes)
    if detected_mime is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupted image file. Please upload a valid PNG, JPEG, or WEBP image.",
        )

    mime_type = detected_mime or _EXT_TO_MIME[ext]
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return mime_type, f"data:{mime_type};base64,{encoded}"


async def extract_image_rag_query(
    *,
    model: BaseChatModel,
    image_data_url: str,
    user_prompt: str,
) -> str:
    """Run a fast vision pass to extract search keywords/OCR text for Medical RAG lookup."""
    if not hasattr(model, "ainvoke"):
        return ""

    messages = [
        SystemMessage(
            content=(
                "Extract ONLY concise medical search keywords, visible medication/lab names, "
                "or objective visual descriptors from the image to search a clinical guideline "
                "database. Return a single plain-text line (max 20 words), no diagnosis, no punctuation lists."
            )
        ),
        HumanMessage(
            content=[
                {"type": "text", "text": f"User prompt: {user_prompt[:300]}"},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ]
        ),
    ]

    try:
        response = await model.ainvoke(messages)
        raw = response.content if isinstance(response.content, str) else ""
        cleaned = " ".join(raw.strip().split())
        return cleaned[:250]
    except Exception as exc:  # noqa: BLE001
        logger.debug("Image RAG keyword extraction skipped (%s)", type(exc).__name__)
        return ""
