import asyncio
from pathlib import Path
from typing import Protocol

from app.config import settings


class AudioStorageProtocol(Protocol):
    """Interface for storing and reading voice audio objects."""

    async def put_audio(self, *, key: str, data: bytes, content_type: str) -> str: ...

    async def get_audio(self, *, key: str, backend: str) -> bytes | None: ...

    async def delete_audio(self, *, key: str, backend: str) -> None: ...


class LocalAudioStorage:
    """Stores voice consultation recordings and TTS replies on local disk."""

    def _local_path(self, key: str) -> Path:
        base_dir = Path(settings.VOICE_UPLOAD_DIR).resolve()
        clean_rel = key.lstrip("/").replace("..", "")
        target = (base_dir / clean_rel).resolve()
        if not str(target).startswith(str(base_dir)):
            raise ValueError("Invalid audio storage key")
        return target

    async def put_audio(self, *, key: str, data: bytes, content_type: str) -> str:
        """Write audio bytes to local disk and return storage backend label."""
        _ = content_type
        local_file = self._local_path(key)
        local_file.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(local_file.write_bytes, data)
        return "local"

    async def get_audio(self, *, key: str, backend: str) -> bytes | None:
        """Read audio bytes from local disk."""
        _ = backend
        local_file = self._local_path(key)
        if not local_file.exists():
            return None
        return await asyncio.to_thread(local_file.read_bytes)

    async def delete_audio(self, *, key: str, backend: str) -> None:
        """Delete an audio file from local disk if present."""
        _ = backend
        local_file = self._local_path(key)
        if local_file.exists():
            local_file.unlink(missing_ok=True)


_storage_singleton: LocalAudioStorage | None = None


def get_audio_storage() -> AudioStorageProtocol:
    """FastAPI dependency returning the local audio storage backend."""
    global _storage_singleton
    if _storage_singleton is None:
        _storage_singleton = LocalAudioStorage()
    return _storage_singleton
