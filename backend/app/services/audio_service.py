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
from app.models.audio import AudioRecording
from app.models.question import Question
from app.models.user import User
from app.schemas.audio import (
    AudioRecordingDetailResponse,
    AudioUploadResponse,
    InterviewAudioListResponse,
)
from app.services.interview_service import get_owned_interview

logger = logging.getLogger(__name__)

_BACKEND_ROOT = Path(__file__).resolve().parents[2]
_CHUNK_SIZE = 1024 * 1024  # 1 MB

_ALLOWED_MIME_BY_EXT: dict[str, set[str]] = {
    ".wav": {"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"},
    ".mp3": {"audio/mpeg", "audio/mp3"},
    ".webm": {"audio/webm", "video/webm"},
    ".ogg": {"audio/ogg", "application/ogg"},
    ".m4a": {"audio/mp4", "audio/x-m4a", "audio/m4a"},
}


def _get_storage_root() -> Path:
    """Resolve and create the private local directory for audio storage."""
    configured = Path(settings.AUDIO_UPLOAD_DIR)
    root = configured if configured.is_absolute() else _BACKEND_ROOT / configured
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _get_max_size_bytes() -> int:
    """Return the maximum permitted audio file size in bytes."""
    return settings.MAX_AUDIO_SIZE_MB * 1024 * 1024


def _sanitize_filename(original_filename: str | None) -> tuple[str, str]:
    """Validate and sanitize an uploaded audio filename, returning (name, ext)."""
    raw_name = Path(original_filename or "").name.strip()
    if not raw_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A valid filename is required.",
        )

    extension = Path(raw_name).suffix.lower()
    if extension not in _ALLOWED_MIME_BY_EXT:
        supported = ", ".join(sorted(_ALLOWED_MIME_BY_EXT))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported audio format. Allowed extensions: {supported}.",
        )

    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)[:200]
    return safe_name, extension


def _validate_mime_type(content_type: str | None, extension: str) -> None:
    """Validate that the uploaded MIME type matches the audio extension."""
    normalized_mime = (content_type or "").split(";")[0].strip().lower()
    allowed_mimes = _ALLOWED_MIME_BY_EXT[extension]
    if normalized_mime not in allowed_mimes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Invalid MIME type '{normalized_mime or 'unknown'}' for "
                f"'{extension}' audio file."
            ),
        )


def _validate_audio_signature(file_path: Path, extension: str) -> None:
    """Verify audio header magic bytes match the expected container/codec."""
    with file_path.open("rb") as handle:
        header = handle.read(16)

    is_valid = False
    if extension == ".wav":
        is_valid = (
            len(header) >= 12
            and header[:4] == b"RIFF"
            and header[8:12] == b"WAVE"
        )
    elif extension == ".mp3":
        is_valid = header[:3] == b"ID3" or (
            len(header) >= 2
            and header[0] == 0xFF
            and (header[1] & 0xE0) == 0xE0
        )
    elif extension == ".webm":
        is_valid = header[:4] == b"\x1a\x45\xdf\xa3"
    elif extension == ".ogg":
        is_valid = header[:4] == b"OggS"
    elif extension == ".m4a":
        is_valid = len(header) >= 8 and header[4:8] == b"ftyp"

    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File content does not match a valid {extension.upper()} audio file.",
        )


def _get_question_for_interview(
    db: Session,
    question_id: int,
    interview_id: int,
) -> Question:
    """Verify the question exists and belongs to the specified interview."""
    question = db.query(Question).filter(Question.id == question_id).first()
    if question is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Question not found.",
        )
    if question.interview_id != interview_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question does not belong to the specified interview.",
        )
    return question


async def _write_audio_to_temp_file(
    upload_file: UploadFile,
    extension: str,
) -> tuple[Path, int]:
    """Stream an uploaded audio file to a temp file while enforcing size limits."""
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
                            f"Audio file exceeds the maximum allowed size of "
                            f"{settings.MAX_AUDIO_SIZE_MB} MB."
                        ),
                    )
                temp_handle.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded audio file is empty.",
            )

        return temp_path, total_bytes
    except Exception:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise


def _persist_private_audio_file(
    temp_path: Path,
    user_id: int,
    extension: str,
) -> str:
    """Move a validated audio file from temp storage into private user storage."""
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


async def upload_audio_recording(
    db: Session,
    current_user: User,
    interview_id: int,
    question_id: int,
    upload_file: UploadFile,
) -> AudioUploadResponse:
    """Validate, privately store, and record an uploaded audio answer."""
    interview = get_owned_interview(db, interview_id, current_user.id)
    question = _get_question_for_interview(db, question_id, interview.id)

    safe_filename, extension = _sanitize_filename(upload_file.filename)
    _validate_mime_type(upload_file.content_type, extension)

    temp_path: Path | None = None
    stored_rel_path: str | None = None

    try:
        temp_path, file_size = await _write_audio_to_temp_file(
            upload_file, extension
        )
        _validate_audio_signature(temp_path, extension)

        stored_rel_path = _persist_private_audio_file(
            temp_path, current_user.id, extension
        )
        temp_path = None  # Moved into private storage

        audio_record = AudioRecording(
            user_id=current_user.id,
            interview_id=interview.id,
            question_id=question.id,
            filename=safe_filename,
            audio_format=extension.lstrip("."),
            file_size_bytes=file_size,
            file_path=stored_rel_path,
        )
        db.add(audio_record)
        db.commit()
        db.refresh(audio_record)
    except SQLAlchemyError as exc:
        db.rollback()
        if stored_rel_path is not None:
            saved_path = _BACKEND_ROOT / stored_rel_path
            if saved_path.exists():
                saved_path.unlink(missing_ok=True)
        logger.error("Failed to save audio metadata (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to save audio recording metadata to the database.",
        ) from exc
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)
        await upload_file.close()

    return AudioUploadResponse.model_validate(audio_record)


def get_owned_audio_recording(
    db: Session,
    audio_id: int,
    user_id: int,
) -> AudioRecording:
    """Fetch an audio recording and verify it belongs to the authenticated user."""
    recording = (
        db.query(AudioRecording).filter(AudioRecording.id == audio_id).first()
    )
    if recording is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audio recording not found.",
        )
    if recording.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this audio recording.",
        )
    return recording


def list_interview_audio_recordings(
    db: Session,
    current_user: User,
    interview_id: int,
) -> InterviewAudioListResponse:
    """Return all audio recordings belonging to an owned interview."""
    interview = get_owned_interview(db, interview_id, current_user.id)
    recordings = (
        db.query(AudioRecording)
        .filter(
            AudioRecording.interview_id == interview.id,
            AudioRecording.user_id == current_user.id,
        )
        .order_by(AudioRecording.uploaded_at.asc(), AudioRecording.id.asc())
        .all()
    )
    items = [
        AudioRecordingDetailResponse.model_validate(recording)
        for recording in recordings
    ]
    return InterviewAudioListResponse(
        interview_id=interview.id,
        total_recordings=len(items),
        recordings=items,
    )


def get_audio_recording_detail(
    db: Session,
    current_user: User,
    audio_id: int,
) -> AudioRecordingDetailResponse:
    """Return metadata for a single owned audio recording without file_path."""
    recording = get_owned_audio_recording(db, audio_id, current_user.id)
    return AudioRecordingDetailResponse.model_validate(recording)
