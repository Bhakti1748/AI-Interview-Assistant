import logging
from pathlib import Path
import re
import shutil
import tempfile
import uuid

from fastapi import HTTPException, UploadFile, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.resume import Resume
from app.models.user import User
from app.schemas.resume import (
    ResumeListResponse,
    ResumeMetadataResponse,
    ResumeTextResponse,
    ResumeUploadResponse,
)
from app.services.resume_extraction_service import extract_resume_text

logger = logging.getLogger(__name__)

_BACKEND_ROOT = Path(__file__).resolve().parents[2]
_ALLOWED_MIME_BY_EXT: dict[str, set[str]] = {
    ".pdf": {"application/pdf"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    },
}
_MAGIC_PREFIX_BY_EXT: dict[str, bytes] = {
    ".pdf": b"%PDF-",
    ".docx": b"PK",
}
_CHUNK_SIZE = 1024 * 1024  # 1 MB


def _get_storage_root() -> Path:
    """Resolve and create the private local directory for resume storage."""
    configured = Path(settings.RESUME_UPLOAD_DIR)
    root = configured if configured.is_absolute() else _BACKEND_ROOT / configured
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _get_max_size_bytes() -> int:
    """Return the maximum permitted resume file size in bytes."""
    return settings.MAX_RESUME_SIZE_MB * 1024 * 1024


def _sanitize_filename(original_filename: str | None) -> tuple[str, str]:
    """Validate and sanitize an uploaded filename, returning (name, extension)."""
    raw_name = Path(original_filename or "").name.strip()
    if not raw_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A valid filename is required.",
        )

    extension = Path(raw_name).suffix.lower()
    if extension not in _ALLOWED_MIME_BY_EXT:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file extension. Only .pdf and .docx files are allowed.",
        )

    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)[:200]
    return safe_name, extension


def _validate_mime_type(content_type: str | None, extension: str) -> None:
    """Validate that the uploaded MIME type matches the allowed format."""
    normalized_mime = (content_type or "").split(";")[0].strip().lower()
    allowed_mimes = _ALLOWED_MIME_BY_EXT[extension]
    if normalized_mime not in allowed_mimes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Invalid MIME type '{normalized_mime or 'unknown'}' for "
                f"'{extension}' file."
            ),
        )


def _validate_file_signature(file_path: Path, extension: str) -> None:
    """Verify file header magic bytes match the expected PDF or DOCX format."""
    expected_prefix = _MAGIC_PREFIX_BY_EXT[extension]
    with file_path.open("rb") as handle:
        header = handle.read(len(expected_prefix))
    if not header.startswith(expected_prefix):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File content does not match a valid {extension.upper()} file.",
        )


async def _write_upload_to_temp_file(
    upload_file: UploadFile,
    extension: str,
) -> Path:
    """Stream an uploaded file to a temporary file while enforcing size limits."""
    max_bytes = _get_max_size_bytes()
    total_bytes = 0
    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=extension
        ) as temp_handle:
            temp_path = Path(temp_handle.name)
            while True:
                chunk = await upload_file.read(_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            f"File exceeds the maximum allowed size of "
                            f"{settings.MAX_RESUME_SIZE_MB} MB."
                        ),
                    )
                temp_handle.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded resume file is empty.",
            )

        return temp_path
    except Exception:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise


def _persist_private_file(
    temp_path: Path,
    user_id: int,
    extension: str,
) -> str:
    """Move a validated resume from temp storage into private user storage."""
    storage_root = _get_storage_root()
    user_dir = (storage_root / str(user_id)).resolve()
    user_dir.mkdir(parents=True, exist_ok=True)

    stored_name = f"{uuid.uuid4().hex}{extension}"
    destination = (user_dir / stored_name).resolve()
    shutil.move(str(temp_path), str(destination))

    try:
        return str(destination.relative_to(_BACKEND_ROOT))
    except ValueError:
        return str(destination)


def _resolve_stored_file_path(stored_path: str) -> Path:
    """Safely resolve a stored resume path within the private storage root."""
    storage_root = _get_storage_root()
    candidate = Path(stored_path)
    resolved = (
        candidate.resolve()
        if candidate.is_absolute()
        else (_BACKEND_ROOT / candidate).resolve()
    )

    try:
        resolved.relative_to(storage_root)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Invalid stored resume path.",
        ) from exc

    if not resolved.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored resume file could not be found.",
        )
    return resolved


def get_owned_resume(
    db: Session,
    resume_id: int,
    user_id: int,
) -> Resume:
    """Fetch a resume record and verify it belongs to the authenticated user."""
    resume = db.query(Resume).filter(Resume.id == resume_id).first()
    if resume is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Resume not found.",
        )
    if resume.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this resume.",
        )
    return resume


async def upload_and_extract_resume(
    db: Session,
    current_user: User,
    upload_file: UploadFile,
) -> ResumeUploadResponse:
    """Validate, extract text from, privately store, and record an uploaded resume."""
    safe_filename, extension = _sanitize_filename(upload_file.filename)
    _validate_mime_type(upload_file.content_type, extension)

    temp_path: Path | None = None
    stored_rel_path: str | None = None

    try:
        temp_path = await _write_upload_to_temp_file(upload_file, extension)
        _validate_file_signature(temp_path, extension)
        extracted_text = extract_resume_text(temp_path, extension)

        stored_rel_path = _persist_private_file(
            temp_path, current_user.id, extension
        )
        temp_path = None  # Moved into private storage

        resume_record = Resume(
            user_id=current_user.id,
            filename=safe_filename,
            file_path=stored_rel_path,
        )
        db.add(resume_record)
        db.commit()
        db.refresh(resume_record)
    except SQLAlchemyError as exc:
        db.rollback()
        if stored_rel_path is not None:
            saved_path = _BACKEND_ROOT / stored_rel_path
            if saved_path.exists():
                saved_path.unlink(missing_ok=True)
        logger.error("Failed to save resume metadata (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to save resume metadata to the database.",
        ) from exc
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)
        await upload_file.close()

    return ResumeUploadResponse(
        id=resume_record.id,
        filename=resume_record.filename,
        uploaded_at=resume_record.uploaded_at,
        character_count=len(extracted_text),
        extracted_text=extracted_text,
    )


def list_user_resumes(db: Session, current_user: User) -> ResumeListResponse:
    """Return metadata for all resumes uploaded by the authenticated user."""
    resumes = (
        db.query(Resume)
        .filter(Resume.user_id == current_user.id)
        .order_by(Resume.uploaded_at.desc(), Resume.id.desc())
        .all()
    )
    return ResumeListResponse(
        total_resumes=len(resumes),
        resumes=[ResumeMetadataResponse.model_validate(r) for r in resumes],
    )


def get_resume_extracted_text(
    db: Session,
    current_user: User,
    resume_id: int,
) -> ResumeTextResponse:
    """Extract and return text for an owned uploaded resume."""
    resume = get_owned_resume(db, resume_id, current_user.id)
    file_path = _resolve_stored_file_path(resume.file_path)
    extension = file_path.suffix.lower() or Path(resume.filename).suffix.lower()
    extracted_text = extract_resume_text(file_path, extension)

    return ResumeTextResponse(
        id=resume.id,
        filename=resume.filename,
        uploaded_at=resume.uploaded_at,
        character_count=len(extracted_text),
        extracted_text=extracted_text,
    )
