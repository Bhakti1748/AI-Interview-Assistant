from fastapi import APIRouter, status

from app.schemas.question import (
    QuestionGenerateRequest,
    QuestionGenerateResponse,
)
from app.services.llm_service import generate_interview_questions

router = APIRouter(prefix="/api/questions", tags=["Questions"])


@router.post(
    "/generate",
    response_model=QuestionGenerateResponse,
    status_code=status.HTTP_200_OK,
)
def generate_questions(
    payload: QuestionGenerateRequest,
) -> QuestionGenerateResponse:
    """Generate tailored interview questions using the configured LLM."""
    questions = generate_interview_questions(payload)
    return QuestionGenerateResponse(questions=questions)
