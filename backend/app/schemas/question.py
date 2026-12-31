from enum import Enum
import re
from typing import Literal

from pydantic import BaseModel, Field, computed_field, field_validator


class ExperienceLevel(str, Enum):
    """Supported candidate experience levels."""

    BEGINNER = "Beginner"
    INTERMEDIATE = "Intermediate"
    ADVANCED = "Advanced"


class InterviewType(str, Enum):
    """Supported interview categories."""

    TECHNICAL = "Technical"
    HR = "HR"
    DSA = "DSA"


class DifficultyLevel(str, Enum):
    """Supported question difficulty levels."""

    EASY = "Easy"
    MEDIUM = "Medium"
    HARD = "Hard"


class QuestionGenerateRequest(BaseModel):
    """Request payload for AI interview question generation."""

    job_role: str = Field(
        ...,
        min_length=2,
        max_length=100,
        examples=["Backend Python Developer"],
    )
    experience_level: ExperienceLevel
    interview_type: InterviewType
    skills: list[str] = Field(
        ...,
        min_length=1,
        examples=[["Python", "FastAPI", "SQL"]],
    )
    difficulty: DifficultyLevel
    number_of_questions: int = Field(default=5, ge=1, le=20)
    interview_id: int | None = Field(
        default=None,
        gt=0,
        description="Optional existing interview ID to attach generated questions to.",
    )

    @field_validator("job_role")
    @classmethod
    def validate_job_role(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank job roles."""
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("job_role must contain at least 2 characters.")
        return cleaned

    @field_validator("skills")
    @classmethod
    def validate_skills(cls, values: list[str]) -> list[str]:
        """Trim skills, remove blanks, and deduplicate while preserving order."""
        cleaned_skills: list[str] = []
        seen: set[str] = set()
        for item in values:
            cleaned = item.strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                cleaned_skills.append(cleaned)

        if not cleaned_skills:
            raise ValueError("At least one non-empty skill is required.")
        return cleaned_skills


class GeneratedQuestionItem(BaseModel):
    """Single generated interview question with metadata."""

    question: str = Field(
        ...,
        min_length=5,
        description="Clear, well-structured interview question.",
    )
    category: str = Field(
        ...,
        min_length=2,
        description="Topic or skill area the question evaluates.",
    )
    difficulty: Literal["Easy", "Medium", "Hard"] = Field(
        ...,
        description="Difficulty level of the question.",
    )
    expected_topics: list[str] = Field(
        ...,
        min_length=1,
        description="Key concepts or points expected in a strong answer.",
    )


class QuestionGenerateResponse(BaseModel):
    """Response payload containing generated interview questions from Gemini."""

    questions: list[GeneratedQuestionItem]


class SavedQuestionItem(GeneratedQuestionItem):
    """Generated interview question persisted in the database."""

    id: int

    @computed_field
    @property
    def question_text(self) -> str:
        """Backward-compatible alias matching GET /api/interviews/{id}/questions."""
        return self.question


class QuestionGenerateAPIResponse(BaseModel):
    """API response payload containing the interview ID and saved questions."""

    interview_id: int
    questions: list[SavedQuestionItem]


class PersonalizedQuestionGenerateRequest(BaseModel):
    """Request payload for generating resume-based personalized interview questions."""

    resume_id: int = Field(..., gt=0)
    target_role: str = Field(
        ...,
        min_length=2,
        max_length=100,
        examples=["Backend Python Developer"],
    )
    interview_type: InterviewType
    difficulty: DifficultyLevel
    number_of_questions: int = Field(default=5, ge=1, le=20)
    experience_level: ExperienceLevel | None = Field(
        default=None,
        description="Optional override; inferred from resume when omitted.",
    )
    interview_id: int | None = Field(
        default=None,
        gt=0,
        description="Optional existing interview ID to attach generated questions to.",
    )

    @field_validator("target_role")
    @classmethod
    def validate_target_role(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank or non-letter roles."""
        cleaned = value.strip()
        if len(cleaned) < 2 or not re.search(r"[A-Za-z]", cleaned):
            raise ValueError(
                "target_role must contain at least 2 characters with letters."
            )
        return cleaned


class PersonalizedQuestionItem(GeneratedQuestionItem):
    """Single personalized interview question with its motivating resume context."""

    resume_context: str = Field(
        ...,
        min_length=5,
        description=(
            "Specific resume skill, project, experience, education, or skill gap "
            "that motivated this question."
        ),
    )


class PersonalizedQuestionGenerateResponse(BaseModel):
    """Structured Gemini output for resume-based personalized questions."""

    inferred_experience_level: ExperienceLevel = ExperienceLevel.INTERMEDIATE
    questions: list[PersonalizedQuestionItem]


class SavedPersonalizedQuestionItem(PersonalizedQuestionItem):
    """Persisted personalized interview question returned by the API."""

    id: int

    @computed_field
    @property
    def question_text(self) -> str:
        """Backward-compatible alias matching GET /api/interviews/{id}/questions."""
        return self.question


class PersonalizedQuestionGenerateAPIResponse(BaseModel):
    """API response payload for resume-based personalized interview questions."""

    interview_id: int
    resume_id: int
    target_role: str
    questions: list[SavedPersonalizedQuestionItem]
