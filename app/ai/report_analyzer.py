import asyncio
from pathlib import Path

from fastapi import HTTPException, status
from pypdf import PdfReader


def _extract_report_text_sync(file_path: Path) -> tuple[int, str]:
    """Extract (page_count, combined_text) from a PDF, TXT, or Markdown lab report."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        page_texts: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                page_texts.append(f"--- Page {idx} ---\n{text}")
        return len(reader.pages), "\n\n".join(page_texts)

    raw_text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    return 1, raw_text


async def extract_lab_report_text(file_path: Path) -> tuple[int, str]:
    """Async wrapper around PDF/text lab extraction."""
    page_count, text = await asyncio.to_thread(_extract_report_text_sync, file_path)
    if not text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "No readable text was found in this PDF (it may be a scanned image). "
                "Please upload a text-based lab report PDF."
            ),
        )
    return page_count, text
