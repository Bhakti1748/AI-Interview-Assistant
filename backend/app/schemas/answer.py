from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class AnswerSubmitRequest(BaseModel):
    """Request payload for submitting an answer to an interview question."""

    interview_id: int = Field(..., gt=0)
    question_id: int = Field(..., gt=0)
    answer_text: str = Field(..., min_length=1, max_length=10000)

    @field_validator("answer_text")
    @classmethod
    def validate_answer_text(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank answers."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("answer_text cannot be empty or whitespace only.")
        return cleaned


class AnswerEvaluationFeedback(BaseModel):
    """Structured AI evaluation feedback for an interview answer."""

    strengths: list[str] = Field(
        default_factory=list,
        description="Strong points demonstrated in the candidate's answer.",
    )
    weaknesses: list[str] = Field(
        default_factory=list,
        description="Areas where the answer was unclear, inaccurate, or weak.",
    )
    missing_key_points: list[str] = Field(
        default_factory=list,
        description="Important concepts omitted from the answer.",
    )
    suggested_improved_answer: str = Field(
        ...,
        min_length=5,
        description="A concise, high-quality model answer for reference.",
    )
    overall_feedback: str = Field(
        ...,
        min_length=5,
        description="Summary evaluation covering correctness, relevance, completeness, and clarity.",
    )


class AnswerEvaluationResult(BaseModel):
    """Structured AI evaluation output containing a 0-10 score and feedback."""

    score: float = Field(..., ge=0.0, le=10.0)
    feedback: AnswerEvaluationFeedback


class AnswerResponse(BaseModel):
    """Response payload representing a submitted answer and its AI evaluation."""

    id: int
    interview_id: int
    question_id: int
    audio_id: int | None = None
    question_text: str
    answer_text: str
    score: float | None = None
    feedback: AnswerEvaluationFeedback | None = None
    created_at: datetime


class VoiceAnswerEvaluationResponse(AnswerResponse):
    """Response payload for AI evaluation of a transcribed voice answer."""

    cached: bool = False


class InterviewAnswersResponse(BaseModel):
    """Response payload containing all submitted answers for an interview."""

    interview_id: int
    total_answers: int
    answers: list[AnswerResponse]
