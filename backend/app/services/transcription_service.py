from datetime import datetime, timezone
import logging
from pathlib import Path
import threading

from fastapi import HTTPException, status
from faster_whisper import WhisperModel
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.audio import AudioRecording
from app.models.user import User
from app.schemas.audio import AudioTranscriptionResponse, TranscriptionStatus
from app.services.audio_service import (
    _ALLOWED_MIME_BY_EXT,
    _get_storage_root,
    get_owned_audio_recording,
)

logger = logging.getLogger(__name__)

_BACKEND_ROOT = Path(__file__).resolve().parents[2]
_SUPPORTED_FORMATS = {ext.lstrip(".") for ext in _ALLOWED_MIME_BY_EXT}

_model_lock = threading.Lock()
_whisper_model: WhisperModel | None = None


def _get_whisper_model() -> WhisperModel:
    """Lazily load and cache the local faster-whisper model."""
    global _whisper_model
    if _whisper_model is None:
        with _model_lock:
            if _whisper_model is None:
                _whisper_model = WhisperModel(
                    settings.WHISPER_MODEL_SIZE,
                    device=settings.WHISPER_DEVICE,
                    compute_type=settings.WHISPER_COMPUTE_TYPE,
                )
    return _whisper_model


def _resolve_audio_file_path(stored_path: str) -> Path:
    """Safely resolve a stored audio path within the private audio storage root."""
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
            detail="Invalid stored audio path.",
        ) from exc

    if not resolved.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored audio file could not be found.",
        )
    if resolved.stat().st_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Stored audio file is empty.",
        )
    return resolved


def _run_whisper_transcription(file_path: Path) -> tuple[str, str | None]:
    """Transcribe an audio file using local faster-whisper."""
    model = _get_whisper_model()
    segments, info = model.transcribe(str(file_path), vad_filter=True)
    text_parts = [
        segment.text.strip() for segment in segments if segment.text.strip()
    ]
    transcribed_text = " ".join(text_parts).strip()
    detected_language = getattr(info, "language", None)
    return transcribed_text, detected_language


def _mark_transcription_failed(db: Session, recording: AudioRecording) -> None:
    """Best-effort update of transcription_status to failed without masking errors."""
    try:
        recording.transcription_status = TranscriptionStatus.FAILED.value
        db.commit()
    except SQLAlchemyError:
        db.rollback()


def transcribe_audio_recording(
    db: Session,
    current_user: User,
    audio_id: int,
) -> AudioTranscriptionResponse:
    """Transcribe an owned audio recording or reuse a completed transcription."""
    recording = get_owned_audio_recording(db, audio_id, current_user.id)

    if (
        recording.transcription_status == TranscriptionStatus.COMPLETED.value
        and recording.transcribed_text
    ):
        return AudioTranscriptionResponse(
            audio_id=recording.id,
            interview_id=recording.interview_id,
            question_id=recording.question_id,
            filename=recording.filename,
            format=recording.audio_format,
            transcribed_text=recording.transcribed_text,
            detected_language=recording.detected_language,
            transcription_status=TranscriptionStatus.COMPLETED,
            transcribed_at=recording.transcribed_at,
            cached=True,
        )

    audio_format = recording.audio_format.strip().lower()
    if audio_format not in _SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported audio format '{audio_format}' for transcription.",
        )

    file_path = _resolve_audio_file_path(recording.file_path)

    try:
        transcribed_text, detected_language = _run_whisper_transcription(
            file_path
        )
    except HTTPException:
        _mark_transcription_failed(db, recording)
        raise
    except Exception as exc:
        _mark_transcription_failed(db, recording)
        logger.error("Whisper transcription failed (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to transcribe the audio recording.",
        ) from exc

    if not transcribed_text:
        _mark_transcription_failed(db, recording)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="No intelligible speech was detected in the audio recording.",
        )

    recording.transcribed_text = transcribed_text
    recording.detected_language = detected_language
    recording.transcription_status = TranscriptionStatus.COMPLETED.value
    recording.transcribed_at = datetime.now(timezone.utc)

    try:
        db.commit()
        db.refresh(recording)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Failed to save transcription result (%s).", type(exc).__name__
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to save transcription result to the database.",
        ) from exc

    return AudioTranscriptionResponse(
        audio_id=recording.id,
        interview_id=recording.interview_id,
        question_id=recording.question_id,
        filename=recording.filename,
        format=recording.audio_format,
        transcribed_text=recording.transcribed_text,
        detected_language=recording.detected_language,
        transcription_status=TranscriptionStatus.COMPLETED,
        transcribed_at=recording.transcribed_at,
        cached=False,
    )
