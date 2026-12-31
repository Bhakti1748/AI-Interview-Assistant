from app.models.interview import Interview
from app.models.question import Question
from app.schemas.answer import AnswerEvaluationResult
from app.services.gemini_service import evaluate_answer_with_gemini


def evaluate_interview_answer(
    *,
    interview: Interview,
    question: Question,
    answer_text: str,
) -> AnswerEvaluationResult:
    """Evaluate a candidate's answer against the interview and question context."""
    return evaluate_answer_with_gemini(
        job_role=interview.job_role,
        experience_level=interview.experience_level,
        interview_type=interview.interview_type,
        question_text=question.question_text,
        category=question.category,
        difficulty=question.difficulty,
        answer_text=answer_text,
    )
