import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, field_validator


# Load environment variables from the backend .env file
load_dotenv(Path(__file__).resolve().parents[2] / ".env")


class Settings(BaseModel):
    """Application configuration loaded from environment variables."""

    APP_NAME: str = os.getenv(
        "APP_NAME", "AI Interview Preparation Assistant API"
    )
    APP_VERSION: str = os.getenv("APP_VERSION", "0.1.0")
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")

    # Debug mode is disabled by default
    DEBUG: bool = os.getenv("DEBUG", "False").lower() in (
        "true",
        "1",
        "yes",
    )

    DATABASE_URL: str = os.getenv("DATABASE_URL", "")

    CORS_ORIGINS: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS", "http://localhost:5173"
        ).split(",")
        if origin.strip()
    ]

    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "")
    JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256")

    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(
        os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30")
    )

    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-3.8-flash")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

    RESUME_UPLOAD_DIR: str = os.getenv(
        "RESUME_UPLOAD_DIR", "uploads/resumes"
    )
    MAX_RESUME_SIZE_MB: int = int(
        os.getenv("MAX_RESUME_SIZE_MB", "5")
    )

    AUDIO_UPLOAD_DIR: str = os.getenv(
        "AUDIO_UPLOAD_DIR", "uploads/audio"
    )
    MAX_AUDIO_SIZE_MB: int = int(
        os.getenv("MAX_AUDIO_SIZE_MB", "15")
    )

    WHISPER_MODEL_SIZE: str = os.getenv(
        "WHISPER_MODEL_SIZE", "base"
    )
    WHISPER_DEVICE: str = os.getenv("WHISPER_DEVICE", "cpu")
    WHISPER_COMPUTE_TYPE: str = os.getenv(
        "WHISPER_COMPUTE_TYPE", "int8"
    )

    TTS_AUDIO_DIR: str = os.getenv(
        "TTS_AUDIO_DIR", "uploads/tts"
    )
    PIPER_MODEL_DIR: str = os.getenv(
        "PIPER_MODEL_DIR", "models/piper"
    )
    PIPER_VOICE_MODEL: str = os.getenv(
        "PIPER_VOICE_MODEL", "en_US-lessac-medium"
    )

    @field_validator("JWT_SECRET_KEY")
    @classmethod
    def validate_jwt_secret(cls, value: str) -> str:
        """Ensure the JWT secret is configured securely."""

        if not value or not value.strip():
            raise ValueError(
                "JWT_SECRET_KEY is missing. Set it in your backend .env file."
            )

        if len(value) < 32:
            raise ValueError(
                "JWT_SECRET_KEY must contain at least 32 characters."
            )

        return value


settings = Settings()
