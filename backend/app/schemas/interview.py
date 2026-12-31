from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

from app.schemas.question import ExperienceLevel, InterviewType


class InterviewStatus(str, Enum):
    """Supported statuses for an interview session."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class InterviewStartRequest(BaseModel):
    """Request payload for starting a new interview session."""

    interview_type: InterviewType
    job_role: str = Field(
        ...,
        min_length=2,
        max_length=100,
        examples=["Backend Python Developer"],
    )
    experience_level: ExperienceLevel

    @field_validator("job_role")
    @classmethod
    def validate_job_role(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank job roles."""
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("job_role must contain at least 2 characters.")
        return cleaned


class InterviewStatusUpdateRequest(BaseModel):
    """Request payload for updating an interview session's status."""

    status: InterviewStatus


class InterviewResponse(BaseModel):
    """Response payload representing an interview session."""

    interview_id: int = Field(validation_alias="id")
    interview_type: str
    job_role: str
    experience_level: str
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    @computed_field
    @property
    def id(self) -> int:
        """Standardized resource ID matching other API responses."""
        return self.interview_id


class InterviewListResponse(BaseModel):
    """Paginated response payload for a user's interview history."""

    items: list[InterviewResponse]
    total: int
    page: int
    page_size: int
    total_pages: int


class InterviewQuestionItem(BaseModel):
    """Question details belonging to a specific interview session."""

    id: int
    interview_id: int
    question_text: str
    category: str
    difficulty: str
    expected_topics: list[str] = Field(default_factory=list)
    resume_context: str | None = None

    model_config = ConfigDict(from_attributes=True)


class InterviewQuestionsResponse(BaseModel):
    """Response payload containing all questions for an interview session."""

    interview_id: int
    total_questions: int
    questions: list[InterviewQuestionItem]
