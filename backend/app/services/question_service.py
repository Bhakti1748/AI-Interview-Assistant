import json
import logging
from typing import Sequence

from fastapi import HTTPException, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.interview import Interview
from app.models.question import Question
from app.models.user import User
from app.schemas.question import (
    ExperienceLevel,
    GeneratedQuestionItem,
    InterviewType,
    PersonalizedQuestionGenerateAPIResponse,
    PersonalizedQuestionGenerateRequest,
    QuestionGenerateAPIResponse,
    QuestionGenerateRequest,
    SavedPersonalizedQuestionItem,
    SavedQuestionItem,
)
from app.services.gemini_service import (
    generate_personalized_questions_with_gemini,
    generate_questions_with_gemini,
)
from app.services.interview_service import get_owned_interview
from app.services.resume_analysis_service import analyze_user_resume

logger = logging.getLogger(__name__)


def _persist_interview_questions(
    db: Session,
    *,
    current_user: User,
    existing_interview: Interview | None,
    interview_type: InterviewType,
    job_role: str,
    experience_level: ExperienceLevel,
    items: Sequence[GeneratedQuestionItem],
) -> tuple[Interview, list[Question]]:
    """Persist generated questions under an existing or new Interview record."""
    try:
        interview = existing_interview
        if interview is None:
            interview = Interview(
                user_id=current_user.id,
                interview_type=interview_type.value,
                job_role=job_role,
                experience_level=experience_level.value,
            )
            db.add(interview)
            db.flush()

        records: list[Question] = []
        for item in items:
            question_record = Question(
                interview_id=interview.id,
                question_text=item.question,
                category=item.category,
                difficulty=item.difficulty,
                expected_topics_json=json.dumps(item.expected_topics),
                resume_context=getattr(item, "resume_context", None),
            )
            db.add(question_record)
            records.append(question_record)

        db.commit()
        for record in records:
            db.refresh(record)

        return interview, records
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Failed to persist generated questions (%s).", type(exc).__name__
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to save generated questions to the database.",
        ) from exc


def generate_and_save_questions(
    db: Session,
    current_user: User,
    payload: QuestionGenerateRequest,
) -> QuestionGenerateAPIResponse:
    """Generate interview questions via Gemini and persist them for the user."""
    existing_interview: Interview | None = None
    if payload.interview_id is not None:
        existing_interview = get_owned_interview(
            db, payload.interview_id, current_user.id
        )

    gemini_result = generate_questions_with_gemini(payload)

    interview, records = _persist_interview_questions(
        db,
        current_user=current_user,
        existing_interview=existing_interview,
        interview_type=payload.interview_type,
        job_role=payload.job_role,
        experience_level=payload.experience_level,
        items=gemini_result.questions,
    )

    saved_items = [
        SavedQuestionItem(
            id=record.id,
            question=record.question_text,
            category=record.category,
            difficulty=record.difficulty,
            expected_topics=item.expected_topics,
        )
        for record, item in zip(records, gemini_result.questions)
    ]

    return QuestionGenerateAPIResponse(
        interview_id=interview.id,
        questions=saved_items,
    )


def generate_and_save_personalized_questions(
    db: Session,
    current_user: User,
    payload: PersonalizedQuestionGenerateRequest,
) -> PersonalizedQuestionGenerateAPIResponse:
    """Generate resume-based personalized questions and persist them for the user."""
    existing_interview: Interview | None = None
    if payload.interview_id is not None:
        existing_interview = get_owned_interview(
            db, payload.interview_id, current_user.id
        )

    analysis = analyze_user_resume(
        db=db,
        current_user=current_user,
        resume_id=payload.resume_id,
        target_role=payload.target_role,
    )

    ai_result = generate_personalized_questions_with_gemini(
        request=payload,
        extracted_data=analysis.extracted_data,
        skill_profile=analysis.skill_profile,
    )

    effective_experience = (
        payload.experience_level or ai_result.inferred_experience_level
    )

    interview, records = _persist_interview_questions(
        db,
        current_user=current_user,
        existing_interview=existing_interview,
        interview_type=payload.interview_type,
        job_role=payload.target_role,
        experience_level=effective_experience,
        items=ai_result.questions,
    )

    saved_items = [
        SavedPersonalizedQuestionItem(
            id=record.id,
            question=record.question_text,
            category=record.category,
            difficulty=record.difficulty,
            expected_topics=item.expected_topics,
            resume_context=item.resume_context,
        )
        for record, item in zip(records, ai_result.questions)
    ]

    return PersonalizedQuestionGenerateAPIResponse(
        interview_id=interview.id,
        resume_id=payload.resume_id,
        target_role=payload.target_role,
        questions=saved_items,
    )
