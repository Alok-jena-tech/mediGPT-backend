import asyncio
import os
from functools import lru_cache
from typing import Protocol

from app.config import settings

# Prevent symlink warning on Windows without Developer Mode
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class EmbedderProtocol(Protocol):
    """Interface for text embedders (real Hugging Face local model or test fake)."""

    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


@lru_cache(maxsize=1)
def _load_fastembed_model(model_name: str):
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=model_name)


class LocalHuggingFaceEmbedder:
    """Runs Hugging Face sentence-transformer embeddings locally via FastEmbed ONNX."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.HF_EMBEDDING_MODEL

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = _load_fastembed_model(self.model_name)
        return [vec.tolist() for vec in model.embed(texts)]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed_sync, texts)

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed_texts([text])
        return vectors[0] if vectors else []


def get_embedder() -> EmbedderProtocol:
    """FastAPI/RAG dependency returning the configured Hugging Face embedder."""
    return LocalHuggingFaceEmbedder()
