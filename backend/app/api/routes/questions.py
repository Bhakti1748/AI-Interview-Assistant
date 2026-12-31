from fastapi import APIRouter, Depends, Path, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.db.database import get_db
from app.models.user import User
from app.schemas.question import (
    PersonalizedQuestionGenerateAPIResponse,
    PersonalizedQuestionGenerateRequest,
    QuestionGenerateAPIResponse,
    QuestionGenerateRequest,
)
from app.schemas.tts import QuestionTTSResponse
from app.services.question_service import (
    generate_and_save_personalized_questions,
    generate_and_save_questions,
)
from app.services.tts_service import get_or_generate_question_tts

router = APIRouter(prefix="/api/questions", tags=["Questions"])


@router.post(
    "/generate",
    response_model=QuestionGenerateAPIResponse,
    status_code=status.HTTP_201_CREATED,
)
def generate_questions(
    payload: QuestionGenerateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> QuestionGenerateAPIResponse:
    """Generate tailored interview questions via Gemini and save them for the user."""
    return generate_and_save_questions(
        db=db,
        current_user=current_user,
        payload=payload,
    )


@router.post(
    "/generate-from-resume",
    response_model=PersonalizedQuestionGenerateAPIResponse,
    status_code=status.HTTP_201_CREATED,
)
def generate_personalized_questions(
    payload: PersonalizedQuestionGenerateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PersonalizedQuestionGenerateAPIResponse:
    """Generate personalized interview questions from a resume and save them."""
    return generate_and_save_personalized_questions(
        db=db,
        current_user=current_user,
        payload=payload,
    )


@router.post(
    "/{question_id}/tts",
    response_model=QuestionTTSResponse,
    status_code=status.HTTP_200_OK,
)
def generate_question_tts(
    question_id: int = Path(..., gt=0, description="ID of the interview question."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> QuestionTTSResponse:
    """Generate or retrieve cached WAV speech metadata for an owned question."""
    metadata, _ = get_or_generate_question_tts(
        db=db,
        current_user=current_user,
        question_id=question_id,
    )
    return metadata


@router.get(
    "/{question_id}/audio",
    status_code=status.HTTP_200_OK,
)
def stream_question_tts_audio(
    question_id: int = Path(..., gt=0, description="ID of the interview question."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FileResponse:
    """Generate or retrieve cached WAV audio for an owned interview question."""
    _, audio_path = get_or_generate_question_tts(
        db=db,
        current_user=current_user,
        question_id=question_id,
    )
    return FileResponse(
        path=audio_path,
        media_type="audio/wav",
        filename=f"question_{question_id}.wav",
    )
