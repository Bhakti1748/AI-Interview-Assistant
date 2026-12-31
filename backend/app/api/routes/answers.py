from fastapi import APIRouter, Depends, Path, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.db.database import get_db
from app.models.user import User
from app.schemas.answer import (
    AnswerResponse,
    AnswerSubmitRequest,
    InterviewAnswersResponse,
)
from app.services.answer_service import (
    get_answer_by_id,
    get_answers_for_interview,
    submit_and_evaluate_answer,
)

router = APIRouter(prefix="/api/answers", tags=["Answers"])


@router.post(
    "/submit",
    response_model=AnswerResponse,
    status_code=status.HTTP_201_CREATED,
)
def submit_answer(
    payload: AnswerSubmitRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnswerResponse:
    """Submit an answer to an interview question and return AI evaluation."""
    return submit_and_evaluate_answer(
        db=db,
        current_user=current_user,
        payload=payload,
    )


@router.get(
    "/interview/{interview_id}",
    response_model=InterviewAnswersResponse,
    status_code=status.HTTP_200_OK,
)
def list_interview_answers(
    interview_id: int = Path(..., gt=0, description="ID of the interview session."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InterviewAnswersResponse:
    """Retrieve all submitted answers and evaluations for an owned interview."""
    return get_answers_for_interview(
        db=db,
        current_user=current_user,
        interview_id=interview_id,
    )


@router.get(
    "/{answer_id}",
    response_model=AnswerResponse,
    status_code=status.HTTP_200_OK,
)
def get_single_answer(
    answer_id: int = Path(..., gt=0, description="ID of the submitted answer."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnswerResponse:
    """Retrieve an individual submitted answer with its AI evaluation."""
    return get_answer_by_id(
        db=db,
        current_user=current_user,
        answer_id=answer_id,
    )
