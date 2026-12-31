import logging

from fastapi import HTTPException, status
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, joinedload

from app.models.answer import Answer
from app.models.question import Question
from app.models.user import User
from app.schemas.answer import (
    AnswerEvaluationFeedback,
    AnswerResponse,
    AnswerSubmitRequest,
    InterviewAnswersResponse,
    VoiceAnswerEvaluationResponse,
)
from app.schemas.audio import TranscriptionStatus
from app.schemas.interview import InterviewStatus
from app.services.evaluation_service import evaluate_interview_answer
from app.services.interview_service import get_owned_interview
from app.services.transcription_service import get_owned_audio_recording

logger = logging.getLogger(__name__)


def parse_stored_feedback(
    raw_feedback: str | None,
) -> AnswerEvaluationFeedback | None:
    """Deserialize stored JSON feedback, falling back safely for plain-text rows."""
    if not raw_feedback:
        return None
    try:
        return AnswerEvaluationFeedback.model_validate_json(raw_feedback)
    except (ValidationError, ValueError):
        return AnswerEvaluationFeedback(
            strengths=[],
            weaknesses=[],
            missing_key_points=[],
            suggested_improved_answer="Not available.",
            overall_feedback=raw_feedback,
        )


def _to_answer_response(answer: Answer, question: Question) -> AnswerResponse:
    """Map an Answer ORM record and its Question into an AnswerResponse schema."""
    return AnswerResponse(
        id=answer.id,
        interview_id=question.interview_id,
        question_id=answer.question_id,
        audio_id=answer.audio_id,
        question_text=question.question_text,
        answer_text=answer.answer_text,
        score=answer.score,
        feedback=parse_stored_feedback(answer.feedback),
        created_at=answer.created_at,
    )


def _get_question_for_interview(
    db: Session,
    question_id: int,
    interview_id: int,
) -> Question:
    """Verify the question exists and belongs to the specified interview."""
    question = db.query(Question).filter(Question.id == question_id).first()
    if question is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Question not found.",
        )
    if question.interview_id != interview_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question does not belong to the specified interview.",
        )
    return question


def submit_and_evaluate_answer(
    db: Session,
    current_user: User,
    payload: AnswerSubmitRequest,
) -> AnswerResponse:
    """Validate ownership, evaluate answer with AI, and save to the database."""
    interview = get_owned_interview(db, payload.interview_id, current_user.id)
    question = _get_question_for_interview(
        db, payload.question_id, interview.id
    )

    evaluation = evaluate_interview_answer(
        interview=interview,
        question=question,
        answer_text=payload.answer_text,
    )

    answer_record = Answer(
        question_id=question.id,
        user_id=current_user.id,
        answer_text=payload.answer_text,
        score=evaluation.score,
        feedback=evaluation.feedback.model_dump_json(),
    )

    try:
        if interview.status == InterviewStatus.PENDING.value:
            interview.status = InterviewStatus.IN_PROGRESS.value
        db.add(answer_record)
        db.commit()
        db.refresh(answer_record)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to save evaluated answer (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to save answer evaluation to the database.",
        ) from exc

    return _to_answer_response(answer_record, question)


def get_answers_for_interview(
    db: Session,
    current_user: User,
    interview_id: int,
) -> InterviewAnswersResponse:
    """Return all submitted answers by the user for an owned interview."""
    interview = get_owned_interview(db, interview_id, current_user.id)

    answers = (
        db.query(Answer)
        .join(Question, Answer.question_id == Question.id)
        .options(joinedload(Answer.question))
        .filter(
            Question.interview_id == interview.id,
            Answer.user_id == current_user.id,
        )
        .order_by(Answer.created_at.asc(), Answer.id.asc())
        .all()
    )

    return InterviewAnswersResponse(
        interview_id=interview.id,
        total_answers=len(answers),
        answers=[_to_answer_response(ans, ans.question) for ans in answers],
    )


def get_answer_by_id(
    db: Session,
    current_user: User,
    answer_id: int,
) -> AnswerResponse:
    """Return a single evaluated answer owned by the authenticated user."""
    answer = (
        db.query(Answer)
        .options(joinedload(Answer.question))
        .filter(Answer.id == answer_id)
        .first()
    )
    if answer is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Answer not found.",
        )
    if answer.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this answer.",
        )

    return _to_answer_response(answer, answer.question)


def _to_voice_evaluation_response(
    answer: Answer,
    question: Question,
    *,
    cached: bool,
) -> VoiceAnswerEvaluationResponse:
    """Map an Answer ORM record into a VoiceAnswerEvaluationResponse."""
    base = _to_answer_response(answer, question)
    return VoiceAnswerEvaluationResponse(
        **base.model_dump(),
        cached=cached,
    )


def evaluate_transcribed_audio_answer(
    db: Session,
    current_user: User,
    audio_id: int,
) -> VoiceAnswerEvaluationResponse:
    """Evaluate a transcribed voice recording using Gemini and persist as an Answer."""
    recording = get_owned_audio_recording(db, audio_id, current_user.id)
    interview = get_owned_interview(db, recording.interview_id, current_user.id)
    question = _get_question_for_interview(
        db, recording.question_id, interview.id
    )

    existing_answer = (
        db.query(Answer).filter(Answer.audio_id == recording.id).first()
    )
    if existing_answer is not None:
        return _to_voice_evaluation_response(
            existing_answer, question, cached=True
        )

    if recording.transcription_status == TranscriptionStatus.FAILED.value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Audio transcription failed. Please re-transcribe the audio "
                "before evaluating."
            ),
        )

    transcribed_text = (recording.transcribed_text or "").strip()
    if (
        recording.transcription_status != TranscriptionStatus.COMPLETED.value
        or not transcribed_text
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Audio has not been transcribed yet or contains empty text. "
                "Transcribe the audio before evaluating."
            ),
        )

    evaluation = evaluate_interview_answer(
        interview=interview,
        question=question,
        answer_text=transcribed_text,
    )

    answer_record = Answer(
        question_id=question.id,
        user_id=current_user.id,
        audio_id=recording.id,
        answer_text=transcribed_text,
        score=evaluation.score,
        feedback=evaluation.feedback.model_dump_json(),
    )

    try:
        if interview.status == InterviewStatus.PENDING.value:
            interview.status = InterviewStatus.IN_PROGRESS.value
        db.add(answer_record)
        db.commit()
        db.refresh(answer_record)
    except IntegrityError:
        db.rollback()
        existing_answer = (
            db.query(Answer).filter(Answer.audio_id == recording.id).first()
        )
        if existing_answer is not None:
            return _to_voice_evaluation_response(
                existing_answer, question, cached=True
            )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An evaluation already exists for this audio recording.",
        )
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Failed to save voice answer evaluation (%s).", type(exc).__name__
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to save voice answer evaluation to the database.",
        ) from exc

    return _to_voice_evaluation_response(answer_record, question, cached=False)
