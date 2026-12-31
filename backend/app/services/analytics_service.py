from collections import Counter, defaultdict

from sqlalchemy.orm import Session, selectinload

from app.models.answer import Answer
from app.models.interview import Interview
from app.models.question import Question
from app.models.user import User
from app.schemas.analytics import (
    CategoryPerformanceItem,
    InterviewAnalyticsResponse,
    InterviewScoreSummaryItem,
    InterviewTypePerformanceItem,
    OverallAnalyticsResponse,
    QuestionScoreItem,
)
from app.services.answer_service import parse_stored_feedback
from app.services.interview_service import get_owned_interview


def _compute_score_stats(
    scores: list[float],
) -> tuple[float | None, float | None, float | None]:
    """Compute rounded average, highest, and lowest score, or None if empty."""
    if not scores:
        return None, None, None
    avg_score = round(sum(scores) / len(scores), 2)
    return avg_score, round(max(scores), 2), round(min(scores), 2)


def _aggregate_feedback_points(
    answers: list[Answer],
    limit: int = 10,
) -> tuple[list[str], list[str], list[str]]:
    """Aggregate strengths, weaknesses, and missing key points from saved feedback."""
    strengths_counter: Counter[str] = Counter()
    weaknesses_counter: Counter[str] = Counter()
    missing_counter: Counter[str] = Counter()
    canonical_labels: dict[str, str] = {}

    def _record_points(counter: Counter[str], points: list[str]) -> None:
        for point in points:
            cleaned = point.strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            canonical_labels.setdefault(key, cleaned)
            counter[key] += 1

    for answer in answers:
        parsed = parse_stored_feedback(answer.feedback)
        if parsed is None:
            continue
        _record_points(strengths_counter, parsed.strengths)
        _record_points(weaknesses_counter, parsed.weaknesses)
        _record_points(missing_counter, parsed.missing_key_points)

    top_strengths = [
        canonical_labels[k] for k, _ in strengths_counter.most_common(limit)
    ]
    top_weaknesses = [
        canonical_labels[k] for k, _ in weaknesses_counter.most_common(limit)
    ]
    top_missing = [
        canonical_labels[k] for k, _ in missing_counter.most_common(limit)
    ]
    return top_strengths, top_weaknesses, top_missing


def get_interview_analytics(
    db: Session,
    current_user: User,
    interview_id: int,
) -> InterviewAnalyticsResponse:
    """Compute analytics for a specific interview owned by the authenticated user."""
    interview = get_owned_interview(db, interview_id, current_user.id)

    questions = (
        db.query(Question)
        .filter(Question.interview_id == interview.id)
        .order_by(Question.id.asc())
        .all()
    )
    answers = (
        db.query(Answer)
        .join(Question, Answer.question_id == Question.id)
        .filter(
            Question.interview_id == interview.id,
            Answer.user_id == current_user.id,
        )
        .order_by(Answer.created_at.asc(), Answer.id.asc())
        .all()
    )

    latest_answer_by_q: dict[int, Answer] = {}
    for ans in answers:
        latest_answer_by_q[ans.question_id] = ans

    question_scores: list[QuestionScoreItem] = []
    category_groups: dict[str, list[QuestionScoreItem]] = defaultdict(list)

    for q in questions:
        ans = latest_answer_by_q.get(q.id)
        item = QuestionScoreItem(
            question_id=q.id,
            question_text=q.question_text,
            category=q.category,
            difficulty=q.difficulty,
            answered=ans is not None,
            score=ans.score if ans is not None else None,
        )
        question_scores.append(item)
        category_groups[q.category].append(item)

    scored_values = [
        item.score for item in question_scores if item.score is not None
    ]
    avg_score, highest_score, lowest_score = _compute_score_stats(scored_values)

    total_questions = len(questions)
    total_answered_questions = len(latest_answer_by_q)
    completion_rate = (
        round((total_answered_questions / total_questions) * 100, 1)
        if total_questions > 0
        else 0.0
    )

    category_performance: list[CategoryPerformanceItem] = []
    for category, items in category_groups.items():
        cat_scores = [i.score for i in items if i.score is not None]
        cat_avg, _, _ = _compute_score_stats(cat_scores)
        category_performance.append(
            CategoryPerformanceItem(
                category=category,
                total_questions=len(items),
                answered_questions=sum(1 for i in items if i.answered),
                average_score=cat_avg,
            )
        )

    latest_answers = list(latest_answer_by_q.values())
    strengths, weaknesses, missing_key_points = _aggregate_feedback_points(
        latest_answers
    )

    return InterviewAnalyticsResponse(
        interview_id=interview.id,
        interview_type=interview.interview_type,
        job_role=interview.job_role,
        experience_level=interview.experience_level,
        status=interview.status,
        created_at=interview.created_at,
        total_questions=total_questions,
        total_answered_questions=total_answered_questions,
        completion_rate=completion_rate,
        average_score=avg_score,
        highest_score=highest_score,
        lowest_score=lowest_score,
        question_scores=question_scores,
        category_performance=category_performance,
        strengths=strengths,
        weaknesses=weaknesses,
        missing_key_points=missing_key_points,
    )


def get_overall_user_analytics(
    db: Session,
    current_user: User,
) -> OverallAnalyticsResponse:
    """Compute overall performance analytics across all interviews of a user."""
    interviews = (
        db.query(Interview)
        .options(selectinload(Interview.questions))
        .filter(Interview.user_id == current_user.id)
        .order_by(Interview.created_at.asc(), Interview.id.asc())
        .all()
    )
    answers = (
        db.query(Answer)
        .filter(Answer.user_id == current_user.id)
        .order_by(Answer.created_at.asc(), Answer.id.asc())
        .all()
    )

    latest_answer_by_q: dict[int, Answer] = {}
    for ans in answers:
        latest_answer_by_q[ans.question_id] = ans

    total_questions = 0
    total_answered_questions = 0
    all_scores: list[float] = []
    interview_wise_scores: list[InterviewScoreSummaryItem] = []

    type_counts: Counter[str] = Counter()
    type_completed_counts: Counter[str] = Counter()
    type_scores: dict[str, list[float]] = defaultdict(list)

    for interview in interviews:
        q_list = interview.questions
        iv_total_q = len(q_list)
        iv_answered_q = 0
        iv_scores: list[float] = []

        for q in q_list:
            ans = latest_answer_by_q.get(q.id)
            if ans is not None:
                iv_answered_q += 1
                if ans.score is not None:
                    iv_scores.append(ans.score)
                    all_scores.append(ans.score)
                    type_scores[interview.interview_type].append(ans.score)

        total_questions += iv_total_q
        total_answered_questions += iv_answered_q

        iv_avg, _, _ = _compute_score_stats(iv_scores)
        interview_wise_scores.append(
            InterviewScoreSummaryItem(
                interview_id=interview.id,
                interview_type=interview.interview_type,
                job_role=interview.job_role,
                experience_level=interview.experience_level,
                status=interview.status,
                created_at=interview.created_at,
                total_questions=iv_total_q,
                total_answered_questions=iv_answered_q,
                average_score=iv_avg,
            )
        )

        type_counts[interview.interview_type] += 1
        if interview.status == "completed":
            type_completed_counts[interview.interview_type] += 1

    overall_avg, highest_score, lowest_score = _compute_score_stats(all_scores)

    interview_type_breakdown: list[InterviewTypePerformanceItem] = []
    for itype, count in sorted(type_counts.items()):
        t_avg, _, _ = _compute_score_stats(type_scores.get(itype, []))
        interview_type_breakdown.append(
            InterviewTypePerformanceItem(
                interview_type=itype,
                interview_count=count,
                completed_count=type_completed_counts[itype],
                average_score=t_avg,
            )
        )

    top_strengths, top_weaknesses, _ = _aggregate_feedback_points(
        list(latest_answer_by_q.values()), limit=10
    )

    return OverallAnalyticsResponse(
        total_interviews=len(interviews),
        total_completed_interviews=sum(
            1 for iv in interviews if iv.status == "completed"
        ),
        total_questions=total_questions,
        total_answered_questions=total_answered_questions,
        overall_average_score=overall_avg,
        highest_score=highest_score,
        lowest_score=lowest_score,
        interview_wise_scores=interview_wise_scores,
        interview_type_breakdown=interview_type_breakdown,
        top_strengths=top_strengths,
        top_weaknesses=top_weaknesses,
    )
