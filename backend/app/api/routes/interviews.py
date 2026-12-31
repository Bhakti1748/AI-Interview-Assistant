from fastapi import APIRouter, Depends, Path, Query, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.db.database import get_db
from app.models.user import User
from app.schemas.interview import (
    InterviewListResponse,
    InterviewQuestionsResponse,
    InterviewResponse,
    InterviewStartRequest,
    InterviewStatus,
    InterviewStatusUpdateRequest,
)
from app.services.interview_service import (
    get_interview_questions,
    get_owned_interview,
    list_user_interviews,
    start_interview_session,
    update_interview_status,
)

router = APIRouter(prefix="/api/interviews", tags=["Interviews"])


@router.post(
    "/start",
    response_model=InterviewResponse,
    status_code=status.HTTP_201_CREATED,
)
def start_interview(
    payload: InterviewStartRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InterviewResponse:
    """Start a new interview session for the authenticated user."""
    interview = start_interview_session(
        db=db,
        current_user=current_user,
        payload=payload,
    )
    return InterviewResponse.model_validate(interview)


@router.get(
    "",
    response_model=InterviewListResponse,
    status_code=status.HTTP_200_OK,
)
def get_interview_history(
    page: int = Query(default=1, ge=1, description="Page number (1-indexed)."),
    page_size: int = Query(
        default=10, ge=1, le=50, description="Number of interviews per page."
    ),
    status_filter: InterviewStatus | None = Query(
        default=None,
        alias="status",
        description="Optional filter by interview status.",
    ),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InterviewListResponse:
    """Retrieve the authenticated user's paginated interview history."""
    return list_user_interviews(
        db=db,
        current_user=current_user,
        page=page,
        page_size=page_size,
        status_filter=status_filter,
    )


@router.get(
    "/{interview_id}",
    response_model=InterviewResponse,
    status_code=status.HTTP_200_OK,
)
def get_interview_details(
    interview_id: int = Path(..., gt=0, description="ID of the interview session."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InterviewResponse:
    """Retrieve details for an interview owned by the authenticated user."""
    interview = get_owned_interview(
        db=db,
        interview_id=interview_id,
        user_id=current_user.id,
    )
    return InterviewResponse.model_validate(interview)


@router.get(
    "/{interview_id}/questions",
    response_model=InterviewQuestionsResponse,
    status_code=status.HTTP_200_OK,
)
def list_interview_questions(
    interview_id: int = Path(..., gt=0, description="ID of the interview session."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InterviewQuestionsResponse:
    """Retrieve all questions belonging to a specific owned interview."""
    return get_interview_questions(
        db=db,
        current_user=current_user,
        interview_id=interview_id,
    )


@router.patch(
    "/{interview_id}/status",
    response_model=InterviewResponse,
    status_code=status.HTTP_200_OK,
)
def change_interview_status(
    payload: InterviewStatusUpdateRequest,
    interview_id: int = Path(..., gt=0, description="ID of the interview session."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InterviewResponse:
    """Update the status (pending, in_progress, completed) of an owned interview."""
    interview = update_interview_status(
        db=db,
        current_user=current_user,
        interview_id=interview_id,
        new_status=payload.status,
    )
    return InterviewResponse.model_validate(interview)
