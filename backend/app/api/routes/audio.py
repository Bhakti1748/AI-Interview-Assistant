from fastapi import APIRouter, Depends, File, Form, Path, UploadFile, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.db.database import get_db
from app.models.user import User
from app.schemas.answer import VoiceAnswerEvaluationResponse
from app.schemas.audio import (
    AudioRecordingDetailResponse,
    AudioTranscriptionResponse,
    AudioUploadResponse,
    InterviewAudioListResponse,
)
from app.services.answer_service import evaluate_transcribed_audio_answer
from app.services.audio_service import (
    get_audio_recording_detail,
    list_interview_audio_recordings,
    upload_audio_recording,
)
from app.services.transcription_service import transcribe_audio_recording

router = APIRouter(prefix="/api/audio", tags=["Audio"])


@router.post(
    "/upload",
    response_model=AudioUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_audio(
    interview_id: int = Form(..., gt=0, description="ID of the interview session."),
    question_id: int = Form(..., gt=0, description="ID of the interview question."),
    file: UploadFile = File(
        ...,
        description="Recorded audio answer (.wav, .mp3, .webm, .ogg, .m4a; max 15 MB).",
    ),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AudioUploadResponse:
    """Upload a recorded audio answer for an owned interview question."""
    return await upload_audio_recording(
        db=db,
        current_user=current_user,
        interview_id=interview_id,
        question_id=question_id,
        upload_file=file,
    )


@router.get(
    "/interview/{interview_id}",
    response_model=InterviewAudioListResponse,
    status_code=status.HTTP_200_OK,
)
def get_interview_audio_recordings(
    interview_id: int = Path(..., gt=0, description="ID of the interview session."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InterviewAudioListResponse:
    """Retrieve all audio recordings for an owned interview."""
    return list_interview_audio_recordings(
        db=db,
        current_user=current_user,
        interview_id=interview_id,
    )


@router.get(
    "/{audio_id}",
    response_model=AudioRecordingDetailResponse,
    status_code=status.HTTP_200_OK,
)
def get_audio_recording(
    audio_id: int = Path(..., gt=0, description="ID of the audio recording."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AudioRecordingDetailResponse:
    """Retrieve metadata for a single owned audio recording."""
    return get_audio_recording_detail(
        db=db,
        current_user=current_user,
        audio_id=audio_id,
    )


@router.post(
    "/{audio_id}/transcribe",
    response_model=AudioTranscriptionResponse,
    status_code=status.HTTP_200_OK,
)
def transcribe_audio(
    audio_id: int = Path(..., gt=0, description="ID of the uploaded audio recording."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AudioTranscriptionResponse:
    """Transcribe an uploaded audio recording using local Whisper."""
    return transcribe_audio_recording(
        db=db,
        current_user=current_user,
        audio_id=audio_id,
    )


@router.post(
    "/{audio_id}/evaluate",
    response_model=VoiceAnswerEvaluationResponse,
    status_code=status.HTTP_200_OK,
)
def evaluate_audio_answer(
    audio_id: int = Path(..., gt=0, description="ID of the transcribed audio recording."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> VoiceAnswerEvaluationResponse:
    """Evaluate a transcribed voice answer using Gemini AI and save the evaluation."""
    return evaluate_transcribed_audio_answer(
        db=db,
        current_user=current_user,
        audio_id=audio_id,
    )
