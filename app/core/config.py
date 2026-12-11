from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    APP_NAME: str = "MediGPT API"
    APP_ENV: Literal["development", "staging", "production", "test"] = "development"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"
    LOG_LEVEL: str = "INFO"

    CORS_ORIGINS: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5555"]
    )

    JWT_SECRET_KEY: str = Field(..., min_length=32)
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 15
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    DATABASE_URL: str
    DB_POOL_MIN_SIZE: int = Field(default=5, ge=1, le=100)
    DB_POOL_MAX_SIZE: int = Field(default=20, ge=1, le=200)
    DB_COMMAND_TIMEOUT: int = Field(default=30, ge=5, le=300)

    REDIS_URL: str = "redis://localhost:6379/0"

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        """Support comma-separated strings or JSON arrays for CORS_ORIGINS."""
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("DB_POOL_MAX_SIZE")
    @classmethod
    def validate_pool_sizes(cls, max_size: int, info) -> int:
        """Ensure max_size is not smaller than min_size."""
        min_size = info.data.get("DB_POOL_MIN_SIZE", 1)
        if max_size < min_size:
            raise ValueError("DB_POOL_MAX_SIZE must be >= DB_POOL_MIN_SIZE")
        return max_size


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance so env parsing runs once per process."""
    return Settings()
