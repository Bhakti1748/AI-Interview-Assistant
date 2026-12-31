from collections.abc import Generator
import logging
from typing import Any
from urllib.parse import urlparse

from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import NullPool

from app.core.config import settings

logger = logging.getLogger(__name__)

_PLACEHOLDER_MARKERS = ("[YOUR-PROJECT-REF]", "[YOUR-DB-PASSWORD]", "[REGION]")


def _build_database_url() -> str:
    """Validate and normalize the PostgreSQL URL to use the psycopg driver."""
    database_url = settings.DATABASE_URL.strip()
    if not database_url or any(
        marker in database_url for marker in _PLACEHOLDER_MARKERS
    ):
        raise RuntimeError(
            "DATABASE_URL is not configured. Set your Supabase PostgreSQL "
            "connection string in backend/.env."
        )

    if database_url.startswith("postgres://"):
        return "postgresql+psycopg://" + database_url[len("postgres://") :]
    if database_url.startswith("postgresql://"):
        return "postgresql+psycopg://" + database_url[len("postgresql://") :]
    if database_url.startswith("postgresql+psycopg2://"):
        return (
            "postgresql+psycopg://"
            + database_url[len("postgresql+psycopg2://") :]
        )

    if not database_url.startswith("postgresql+psycopg://"):
        raise RuntimeError(
            "Unsupported DATABASE_URL scheme. Expected a PostgreSQL "
            "connection string."
        )

    return database_url


def _build_engine_options(database_url: str) -> dict[str, Any]:
    """Configure SSL and pooling options compatible with Supabase PostgreSQL."""
    parsed = urlparse(database_url)
    host = (parsed.hostname or "").lower()
    has_sslmode = "sslmode=" in (parsed.query or "").lower()

    connect_args: dict[str, Any] = {}
    if host not in ("", "localhost", "127.0.0.1") and not has_sslmode:
        connect_args["sslmode"] = "require"

    # Supabase Transaction Pooler (port 6543) does not support prepared statements
    # and handles connection pooling externally.
    if parsed.port == 6543:
        connect_args["prepare_threshold"] = None
        return {
            "connect_args": connect_args,
            "poolclass": NullPool,
        }

    return {
        "connect_args": connect_args,
        "pool_pre_ping": True,
        "pool_recycle": 300,
        "pool_size": 5,
        "max_overflow": 10,
    }


database_url = _build_database_url()
engine = create_engine(database_url, **_build_engine_options(database_url))

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def check_db_connection() -> None:
    """Verify database connectivity without exposing credentials."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        logger.error("Database connection check failed (%s).", type(exc).__name__)
        raise RuntimeError(
            "Unable to connect to the Supabase PostgreSQL database. "
            "Verify DATABASE_URL, SSL settings, and network access."
        ) from exc


def _ensure_schema_columns() -> None:
    """Add incremental columns to existing tables if missing."""
    statements = (
        "ALTER TABLE audio_recordings ADD COLUMN IF NOT EXISTS transcribed_text TEXT",
        "ALTER TABLE audio_recordings ADD COLUMN IF NOT EXISTS detected_language VARCHAR(20)",
        "ALTER TABLE audio_recordings ADD COLUMN IF NOT EXISTS transcription_status VARCHAR(20) NOT NULL DEFAULT 'pending'",
        "ALTER TABLE audio_recordings ADD COLUMN IF NOT EXISTS transcribed_at TIMESTAMPTZ",
        "ALTER TABLE answers ADD COLUMN IF NOT EXISTS audio_id INTEGER REFERENCES audio_recordings(id) ON DELETE SET NULL",
        "CREATE UNIQUE INDEX IF NOT EXISTS ix_answers_audio_id ON answers (audio_id)",
        "ALTER TABLE questions ADD COLUMN IF NOT EXISTS expected_topics_json TEXT",
        "ALTER TABLE questions ADD COLUMN IF NOT EXISTS resume_context TEXT",
    )
    with engine.begin() as connection:
        for stmt in statements:
            connection.execute(text(stmt))


def init_db() -> None:
    """Import all ORM models and create database tables if they do not exist."""
    import app.models  # noqa: F401

    try:
        check_db_connection()
        Base.metadata.create_all(bind=engine)
        _ensure_schema_columns()
    except SQLAlchemyError as exc:
        logger.error("Database table initialization failed (%s).", type(exc).__name__)
        raise RuntimeError(
            "Failed to initialize database tables in Supabase PostgreSQL."
        ) from exc


def get_db() -> Generator[Session, None, None]:
    """Yield a database session per request, rolling back on database errors."""
    db = SessionLocal()
    try:
        yield db
    except SQLAlchemyError:
        db.rollback()
        raise
    finally:
        db.close()
