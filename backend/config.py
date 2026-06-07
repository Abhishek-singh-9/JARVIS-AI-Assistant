"""
JARVIS Configuration System
============================
Loads all settings from the .env file using Pydantic Settings.
This gives us:
  - Type validation on every setting
  - Clear error messages if a required key is missing
  - A single source of truth for all configuration
"""

import os
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    """
    Central configuration class for JARVIS.
    All fields map directly to keys in the .env file.
    Pydantic automatically reads, validates, and type-casts them.
    """

    # ── Application ──────────────────────────────────────────
    app_name: str = Field(default="JARVIS AI Assistant")
    app_version: str = Field(default="1.0.0")
    app_env: str = Field(default="development")
    debug: bool = Field(default=True)
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000)

    # ── Security ──────────────────────────────────────────────
    secret_key: str = Field(default="change-this-in-production-please")
    jwt_algorithm: str = Field(default="HS256")
    jwt_expire_minutes: int = Field(default=1440)

    # ── Google Gemini AI ──────────────────────────────────────
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-1.5-flash")
    gemini_max_tokens: int = Field(default=2048)
    gemini_temperature: float = Field(default=0.7)

    # ── Database ──────────────────────────────────────────────
    database_url: str = Field(default="sqlite:///./jarvis.db")

    # ── ChromaDB ──────────────────────────────────────────────
    chroma_persist_dir: str = Field(default="./memory/chromadb")
    chroma_collection_conversations: str = Field(default="jarvis_conversations")
    chroma_collection_preferences: str = Field(default="jarvis_preferences")

    # ── Voice: Speech-to-Text ─────────────────────────────────
    whisper_model_size: str = Field(default="base")
    whisper_device: str = Field(default="cpu")
    whisper_compute_type: str = Field(default="int8")

    # ── Voice: Text-to-Speech ─────────────────────────────────
    tts_voice: str = Field(default="en-GB-RyanNeural")
    tts_rate: str = Field(default="+0%")
    tts_pitch: str = Field(default="+0Hz")
    audio_output_dir: str = Field(default="./audio_cache")

    # ── Wake Word ─────────────────────────────────────────────
    wake_word: str = Field(default="hey jarvis")
    wake_word_sensitivity: float = Field(default=0.5)

    # ── CORS ──────────────────────────────────────────────────
    allowed_origins: str = Field(
        default="http://localhost:8000,http://127.0.0.1:8000"
    )

    # ── Logging ───────────────────────────────────────────────
    log_level: str = Field(default="INFO")
    log_file: str = Field(default="./logs/jarvis.log")

    # ── System Control ────────────────────────────────────────
    enable_system_control: bool = Field(default=True)
    enable_file_management: bool = Field(default=True)
    max_command_timeout: int = Field(default=30)

    # ── Pydantic Model Config ─────────────────────────────────
    model_config = SettingsConfigDict(
        env_file=".env",           # Read from .env file
        env_file_encoding="utf-8",
        case_sensitive=False,      # GEMINI_API_KEY == gemini_api_key
        extra="ignore",            # Ignore unknown .env keys
    )

    @property
    def allowed_origins_list(self) -> list[str]:
        """Parse the comma-separated ALLOWED_ORIGINS string into a list."""
        return [origin.strip() for origin in self.allowed_origins.split(",")]

    @property
    def is_development(self) -> bool:
        """True when running in development mode."""
        return self.app_env.lower() == "development"

    @property
    def is_production(self) -> bool:
        """True when running in production mode."""
        return self.app_env.lower() == "production"


@lru_cache()
def get_settings() -> Settings:
    """
    Returns a cached singleton Settings instance.
    Using @lru_cache means we only read the .env file ONCE,
    no matter how many times this function is called.
    This is the standard FastAPI pattern for dependency injection.

    Usage in any module:
        from backend.config import get_settings
        settings = get_settings()
        print(settings.gemini_api_key)
    """
    return Settings()


# Create a module-level shortcut for convenience
settings = get_settings()
