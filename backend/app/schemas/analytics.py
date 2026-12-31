from datetime import datetime

from pydantic import BaseModel


class QuestionScoreItem(BaseModel):
    """Per-question evaluation score for chart and breakdown views."""

    question_id: int
    question_text: str
    category: str
    difficulty: str
    answered: bool
    score: float | None = None


class CategoryPerformanceItem(BaseModel):
    """Average performance grouped by question category."""

    category: str
    total_questions: int
    answered_questions: int
    average_score: float | None = None


class InterviewAnalyticsResponse(BaseModel):
    """Detailed analytics for a single interview session."""

    interview_id: int
    interview_type: str
    job_role: str
    experience_level: str
    status: str
    created_at: datetime
    total_questions: int
    total_answered_questions: int
    completion_rate: float
    average_score: float | None = None
    highest_score: float | None = None
    lowest_score: float | None = None
    question_scores: list[QuestionScoreItem]
    category_performance: list[CategoryPerformanceItem]
    strengths: list[str]
    weaknesses: list[str]
    missing_key_points: list[str]


class InterviewScoreSummaryItem(BaseModel):
    """Interview-wise performance summary for trend charts."""

    interview_id: int
    interview_type: str
    job_role: str
    experience_level: str
    status: str
    created_at: datetime
    total_questions: int
    total_answered_questions: int
    average_score: float | None = None


class InterviewTypePerformanceItem(BaseModel):
    """Performance breakdown grouped by interview type (Technical, HR, DSA)."""

    interview_type: str
    interview_count: int
    completed_count: int
    average_score: float | None = None


class OverallAnalyticsResponse(BaseModel):
    """Overall user performance analytics across all interview sessions."""

    total_interviews: int
    total_completed_interviews: int
    total_questions: int
    total_answered_questions: int
    overall_average_score: float | None = None
    highest_score: float | None = None
    lowest_score: float | None = None
    interview_wise_scores: list[InterviewScoreSummaryItem]
    interview_type_breakdown: list[InterviewTypePerformanceItem]
    top_strengths: list[str]
    top_weaknesses: list[str]
