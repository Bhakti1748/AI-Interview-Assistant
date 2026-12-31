from fastapi import HTTPException, status

from app.core.config import settings
from app.schemas.question import GeneratedQuestionItem, QuestionGenerateRequest
from app.services.gemini_service import generate_questions_with_gemini


def generate_interview_questions(
    request: QuestionGenerateRequest,
) -> list[GeneratedQuestionItem]:
    """Generate interview questions using the configured LLM provider."""
    provider = settings.LLM_PROVIDER.strip().lower()

    if provider == "gemini":
        return generate_questions_with_gemini(request).questions

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Unsupported LLM provider configured: '{settings.LLM_PROVIDER}'.",
    )
