from fastapi import APIRouter, Depends, Path, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.db.database import get_db
from app.models.user import User
from app.schemas.analytics import (
    InterviewAnalyticsResponse,
    OverallAnalyticsResponse,
)
from app.services.analytics_service import (
    get_interview_analytics,
    get_overall_user_analytics,
)

router = APIRouter(prefix="/api/analytics", tags=["Analytics"])


@router.get(
    "/overview",
    response_model=OverallAnalyticsResponse,
    status_code=status.HTTP_200_OK,
)
def get_overall_analytics(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> OverallAnalyticsResponse:
    """Retrieve overall performance analytics across all user interviews."""
    return get_overall_user_analytics(db=db, current_user=current_user)


@router.get(
    "/interview/{interview_id}",
    response_model=InterviewAnalyticsResponse,
    status_code=status.HTTP_200_OK,
)
def get_single_interview_analytics(
    interview_id: int = Path(..., gt=0, description="ID of the interview session."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InterviewAnalyticsResponse:
    """Retrieve detailed performance analytics for a specific owned interview."""
    return get_interview_analytics(
        db=db,
        current_user=current_user,
        interview_id=interview_id,
    )
