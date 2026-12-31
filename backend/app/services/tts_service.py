import hashlib
import logging
from pathlib import Path
import re
import shutil
import tempfile
import threading
import wave

from fastapi import HTTPException, status
from piper_tts import PiperVoice
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.question import Question
from app.models.user import User
from app.schemas.tts import QuestionTTSResponse
from app.services.interview_service import get_owned_interview

logger = logging.getLogger(__name__)

_BACKEND_ROOT = Path(__file__).resolve().parents[2]
_voice_lock = threading.Lock()
_cached_voices: dict[str, PiperVoice] = {}


def _get_tts_storage_root() -> Path:
    """Resolve and create the private local directory for TTS audio files."""
    configured = Path(settings.TTS_AUDIO_DIR)
    root = configured if configured.is_absolute() else _BACKEND_ROOT / configured
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _get_piper_model_paths() -> tuple[Path, Path, str]:
    """Resolve the configured Piper ONNX model and JSON config paths."""
    configured_model = settings.PIPER_VOICE_MODEL.strip()
    if not configured_model:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PIPER_VOICE_MODEL is not configured.",
        )

    model_candidate = Path(configured_model)
    if model_candidate.suffix.lower() == ".onnx" or model_candidate.is_absolute():
        model_path = (
            model_candidate
            if model_candidate.is_absolute()
            else (_BACKEND_ROOT / model_candidate)
        ).resolve()
        voice_name = model_path.stem
    else:
        model_dir_cfg = Path(settings.PIPER_MODEL_DIR)
        model_dir = (
            model_dir_cfg
            if model_dir_cfg.is_absolute()
            else (_BACKEND_ROOT / model_dir_cfg)
        ).resolve()
        model_path = (model_dir / f"{configured_model}.onnx").resolve()
        voice_name = configured_model

    config_path = Path(f"{model_path}.json")
    if not model_path.is_file() or not config_path.is_file():
        logger.warning("Piper voice model not found at expected model directory.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"Piper voice model '{voice_name}' is not installed. "
                "Download the .onnx and .onnx.json files into PIPER_MODEL_DIR."
            ),
        )

    return model_path, config_path, voice_name


def _get_piper_voice() -> tuple[PiperVoice, str]:
    """Lazily load and cache the PiperVoice instance in memory."""
    model_path, config_path, voice_name = _get_piper_model_paths()
    cache_key = str(model_path)

    if cache_key not in _cached_voices:
        with _voice_lock:
            if cache_key not in _cached_voices:
                try:
                    _cached_voices[cache_key] = PiperVoice.load(
                        model_path=model_path,
                        config_path=config_path,
                        use_cuda=False,
                    )
                except Exception as exc:
                    logger.error(
                        "Failed to load Piper voice model (%s).",
                        type(exc).__name__,
                    )
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail="Failed to load local Piper TTS voice model.",
                    ) from exc

    return _cached_voices[cache_key], voice_name


def _synthesize_wav_file(text: str, destination: Path) -> None:
    """Synthesize speech to a WAV file atomically via a temporary file."""
    voice, _ = _get_piper_voice()
    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=".wav"
        ) as temp_handle:
            temp_path = Path(temp_handle.name)

        with wave.open(str(temp_path), "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)

        if not temp_path.is_file() or temp_path.stat().st_size <= 44:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="TTS engine produced an empty audio file.",
            )

        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(temp_path), str(destination))
        temp_path = None
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Piper TTS synthesis failed (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to synthesize speech for the interview question.",
        ) from exc
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)


def _get_owned_question(
    db: Session,
    question_id: int,
    user_id: int,
) -> Question:
    """Fetch a question and verify its parent interview belongs to the user."""
    question = db.query(Question).filter(Question.id == question_id).first()
    if question is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Question not found.",
        )
    get_owned_interview(db, question.interview_id, user_id)
    return question


def _build_question_audio_path(
    *,
    user_id: int,
    question_id: int,
    voice_name: str,
    question_text: str,
) -> Path:
    """Build a deterministic private cache path for a question's TTS audio."""
    storage_root = _get_tts_storage_root()
    safe_voice = re.sub(r"[^A-Za-z0-9._-]", "_", voice_name)[:64]
    text_hash = hashlib.sha256(question_text.encode("utf-8")).hexdigest()[:12]
    user_dir = (storage_root / str(user_id)).resolve()
    return (user_dir / f"q_{question_id}_{safe_voice}_{text_hash}.wav").resolve()


def get_or_generate_question_tts(
    db: Session,
    current_user: User,
    question_id: int,
) -> tuple[QuestionTTSResponse, Path]:
    """Generate or reuse cached WAV audio for an owned interview question."""
    question = _get_owned_question(db, question_id, current_user.id)
    cleaned_text = (question.question_text or "").strip()
    if not cleaned_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question text is empty and cannot be converted to speech.",
        )

    voice_name = (
        Path(settings.PIPER_VOICE_MODEL.strip()).stem
        if settings.PIPER_VOICE_MODEL.strip()
        else "unknown"
    )
    audio_path = _build_question_audio_path(
        user_id=current_user.id,
        question_id=question.id,
        voice_name=voice_name,
        question_text=cleaned_text,
    )

    cached = audio_path.is_file() and audio_path.stat().st_size > 44
    if not cached:
        _synthesize_wav_file(cleaned_text, audio_path)

    metadata = QuestionTTSResponse(
        question_id=question.id,
        interview_id=question.interview_id,
        audio_format="wav",
        file_size=audio_path.stat().st_size,
        voice=voice_name,
        cached=cached,
        audio_url=f"/api/questions/{question.id}/audio",
    )
    return metadata, audio_path
