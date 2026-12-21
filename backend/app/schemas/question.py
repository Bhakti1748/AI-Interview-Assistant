from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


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
    """Response payload containing generated interview questions."""

    questions: list[GeneratedQuestionItem]
