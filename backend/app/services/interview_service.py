import json
import logging
import math

from fastapi import HTTPException, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.interview import Interview
from app.models.question import Question
from app.models.user import User
from app.schemas.interview import (
    InterviewListResponse,
    InterviewQuestionItem,
    InterviewQuestionsResponse,
    InterviewResponse,
    InterviewStartRequest,
    InterviewStatus,
)

logger = logging.getLogger(__name__)


def get_owned_interview(
    db: Session,
    interview_id: int,
    user_id: int,
) -> Interview:
    """Fetch an interview and ensure it belongs to the authenticated user."""
    interview = db.query(Interview).filter(Interview.id == interview_id).first()
    if interview is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Interview not found.",
        )
    if interview.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this interview.",
        )
    return interview


def start_interview_session(
    db: Session,
    current_user: User,
    payload: InterviewStartRequest,
) -> Interview:
    """Create and persist a new interview session for the authenticated user."""
    interview = Interview(
        user_id=current_user.id,
        interview_type=payload.interview_type.value,
        job_role=payload.job_role,
        experience_level=payload.experience_level.value,
        status=InterviewStatus.PENDING.value,
    )

    try:
        db.add(interview)
        db.commit()
        db.refresh(interview)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to start interview session (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to create interview session in the database.",
        ) from exc

    return interview


def list_user_interviews(
    db: Session,
    current_user: User,
    page: int,
    page_size: int,
    status_filter: InterviewStatus | None = None,
) -> InterviewListResponse:
    """Return paginated interview history for the authenticated user."""
    query = db.query(Interview).filter(Interview.user_id == current_user.id)
    if status_filter is not None:
        query = query.filter(Interview.status == status_filter.value)

    total = query.count()
    total_pages = math.ceil(total / page_size) if total > 0 else 0
    offset = (page - 1) * page_size

    interviews = (
        query.order_by(Interview.created_at.desc(), Interview.id.desc())
        .offset(offset)
        .limit(page_size)
        .all()
    )

    return InterviewListResponse(
        items=[InterviewResponse.model_validate(item) for item in interviews],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


def _parse_expected_topics(raw_json: str | None) -> list[str]:
    """Safely parse persisted expected_topics_json into a list of strings."""
    if not raw_json:
        return []
    try:
        parsed = json.loads(raw_json)
    except (ValueError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item).strip() for item in parsed if str(item).strip()]


def get_interview_questions(
    db: Session,
    current_user: User,
    interview_id: int,
) -> InterviewQuestionsResponse:
    """Return all questions belonging to an owned interview session."""
    interview = get_owned_interview(db, interview_id, current_user.id)
    questions = (
        db.query(Question)
        .filter(Question.interview_id == interview.id)
        .order_by(Question.id.asc())
        .all()
    )

    items = [
        InterviewQuestionItem(
            id=q.id,
            interview_id=q.interview_id,
            question_text=q.question_text,
            category=q.category,
            difficulty=q.difficulty,
            expected_topics=_parse_expected_topics(q.expected_topics_json),
            resume_context=q.resume_context,
        )
        for q in questions
    ]

    return InterviewQuestionsResponse(
        interview_id=interview.id,
        total_questions=len(items),
        questions=items,
    )


def update_interview_status(
    db: Session,
    current_user: User,
    interview_id: int,
    new_status: InterviewStatus,
) -> Interview:
    """Update the status of an owned interview session."""
    interview = get_owned_interview(db, interview_id, current_user.id)
    interview.status = new_status.value

    try:
        db.commit()
        db.refresh(interview)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to update interview status (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to update interview status in the database.",
        ) from exc

    return interview
