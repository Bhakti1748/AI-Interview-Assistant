from collections.abc import Generator
from urllib.parse import urlparse

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings

_PLACEHOLDER_MARKERS = ("[YOUR-PROJECT-REF]", "[YOUR-DB-PASSWORD]", "[REGION]")


def _build_database_url() -> str:
    """Validate and normalize the PostgreSQL connection string from settings."""
    database_url = settings.DATABASE_URL.strip()
    if not database_url or any(
        marker in database_url for marker in _PLACEHOLDER_MARKERS
    ):
        raise RuntimeError(
            "DATABASE_URL is not configured. Set your Supabase PostgreSQL "
            "connection string in the .env file."
        )

    # SQLAlchemy 2.x requires the 'postgresql://' scheme instead of 'postgres://'
    if database_url.startswith("postgres://"):
        database_url = "postgresql://" + database_url[len("postgres://") :]

    return database_url


def _get_connect_args(database_url: str) -> dict[str, str]:
    """Enforce SSL for remote PostgreSQL hosts when sslmode is not specified."""
    parsed = urlparse(database_url)
    host = (parsed.hostname or "").lower()
    has_sslmode = "sslmode=" in (parsed.query or "").lower()

    if host not in ("", "localhost", "127.0.0.1") and not has_sslmode:
        return {"sslmode": "require"}
    return {}


database_url = _build_database_url()

engine = create_engine(
    database_url,
    connect_args=_get_connect_args(database_url),
    pool_pre_ping=True,
    pool_recycle=300,
    pool_size=5,
    max_overflow=10,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def init_db() -> None:
    """Import all ORM models and create database tables if they do not exist."""
    import app.models  # noqa: F401

    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """Yield a database session per request and close it afterward."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
