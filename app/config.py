from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


class Settings(BaseSettings):
    """Loads all configuration values directly from backend/.env."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str
    APP_ENV: str
    DATABASE_URL: str
    JWT_SECRET_KEY: str
    JWT_ALGORITHM: str
    ACCESS_TOKEN_EXPIRE_MINUTES: int
    CORS_ORIGINS: list[str]

    # Configurable GenAI / LLM settings
    LLM_PROVIDER: str = "groq"
    LLM_MODEL: str = "openai/gpt-oss-120b"
    VISION_MODEL: str = ""
    GROQ_API_KEY: str = ""
    OPENAI_API_KEY: str = ""

    # Medical RAG & Knowledge Base settings
    KB_UPLOAD_DIR: str = "uploads/kb"
    REPORT_UPLOAD_DIR: str = "uploads/reports"
    HUGGINGFACEHUB_API_TOKEN: str = ""
    HF_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    PINECONE_API_KEY: str = ""
    PINECONE_INDEX_NAME: str = "medigpt-kb"
    PINECONE_CLOUD: str = "aws"
    PINECONE_REGION: str = "us-east-1"
    RAG_TOP_K: int = 4
    RAG_MIN_SCORE: float = 0.25

    # Multilingual Voice Assistant (Whisper STT + TTS + Local Audio Storage)
    WHISPER_MODEL: str = ""
    VOICE_LLM_MODEL: str = ""
    TTS_PROVIDER: str = "edge"  # "edge" | "openai" | "groq"
    VOICE_UPLOAD_DIR: str = "uploads/voice"


settings = Settings()
