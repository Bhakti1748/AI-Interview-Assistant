from fastapi import HTTPException, status
from google import genai
from google.genai import errors as genai_errors
from pydantic import ValidationError

from app.core.config import settings
from app.schemas.question import (
    GeneratedQuestionItem,
    QuestionGenerateRequest,
    QuestionGenerateResponse,
)

_PLACEHOLDER_KEYS = {"", "your-gemini-api-key-here"}

SYSTEM_INSTRUCTION = (
    "You are an expert technical and behavioral interviewer. "
    "Generate clear, relevant, non-repetitive interview questions tailored to "
    "the candidate's job role, experience level, interview type, skills, and "
    "requested difficulty. Respond strictly with valid JSON matching the "
    "requested schema."
)


def _build_question_prompt(request: QuestionGenerateRequest) -> str:
    """Build a structured prompt from the validated request parameters."""
    skills_text = ", ".join(request.skills)
    return (
        f"Generate exactly {request.number_of_questions} unique, non-repetitive "
        f"interview questions with the following requirements:\n"
        f"- Job Role: {request.job_role}\n"
        f"- Experience Level: {request.experience_level.value}\n"
        f"- Interview Type: {request.interview_type.value}\n"
        f"- Skills to Cover: {skills_text}\n"
        f"- Difficulty: {request.difficulty.value}\n\n"
        "Guidelines:\n"
        "1. Every question must be distinct and directly relevant to the role and skills.\n"
        "2. Set 'difficulty' to the requested difficulty level.\n"
        "3. Set 'category' to the primary skill or topic tested by the question.\n"
        "4. Include 2 to 5 concise 'expected_topics' per question describing key concepts "
        "a strong candidate should mention."
    )


def _deduplicate_questions(
    items: list[GeneratedQuestionItem],
    limit: int,
) -> list[GeneratedQuestionItem]:
    """Remove duplicate questions while preserving order up to the requested limit."""
    unique_items: list[GeneratedQuestionItem] = []
    seen_questions: set[str] = set()
    for item in items:
        key = item.question.strip().lower()
        if key and key not in seen_questions:
            seen_questions.add(key)
            unique_items.append(item)
        if len(unique_items) == limit:
            break
    return unique_items


def _generate_with_gemini(
    request: QuestionGenerateRequest,
) -> list[GeneratedQuestionItem]:
    """Call Google Gemini via the google-genai SDK to generate questions."""
    api_key = settings.GEMINI_API_KEY.strip()
    if api_key in _PLACEHOLDER_KEYS:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Gemini API key is not configured. Set GEMINI_API_KEY in your .env file."
            ),
        )

    client = genai.Client(api_key=api_key)
    prompt = _build_question_prompt(request)

    try:
        interaction = client.interactions.create(
            model=settings.LLM_MODEL,
            system_instruction=SYSTEM_INSTRUCTION,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": QuestionGenerateResponse.model_json_schema(),
            },
            store=False,
        )
    except genai_errors.APIError as exc:
        if getattr(exc, "code", None) == 429:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="LLM rate limit exceeded. Please try again shortly.",
            ) from exc
        if getattr(exc, "code", None) in (401, 403):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="LLM authentication failed. Please verify your API key configuration.",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to generate interview questions from the LLM provider.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to reach the LLM provider. Please try again later.",
        ) from exc

    raw_output = getattr(interaction, "output_text", None)
    if not raw_output or not raw_output.strip():
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM returned an empty response.",
        )

    try:
        parsed = QuestionGenerateResponse.model_validate_json(raw_output)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM returned an invalid JSON structure.",
        ) from exc

    questions = _deduplicate_questions(
        parsed.questions, limit=request.number_of_questions
    )
    if not questions:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM did not generate any valid interview questions.",
        )

    return questions


def generate_interview_questions(
    request: QuestionGenerateRequest,
) -> list[GeneratedQuestionItem]:
    """Generate interview questions using the configured LLM provider."""
    provider = settings.LLM_PROVIDER.strip().lower()

    if provider == "gemini":
        return _generate_with_gemini(request)

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Unsupported LLM provider configured: '{settings.LLM_PROVIDER}'.",
    )
