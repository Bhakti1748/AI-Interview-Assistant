import logging
from typing import TypeVar

from fastapi import HTTPException, status
from google import genai
from google.genai import _interactions_errors as interactions_errors
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError

from app.core.config import settings
from app.schemas.answer import AnswerEvaluationResult
from app.schemas.question import (
    GeneratedQuestionItem,
    InterviewType,
    PersonalizedQuestionGenerateRequest,
    PersonalizedQuestionGenerateResponse,
    PersonalizedQuestionItem,
    QuestionGenerateRequest,
    QuestionGenerateResponse,
)
from app.schemas.resume import (
    CandidateSkillProfile,
    JobMatchAIResult,
    ResumeAnalysisAIResult,
    ResumeExtractedData,
    ResumeExperienceItem,
    ResumeProjectItem,
)

logger = logging.getLogger(__name__)

_PLACEHOLDER_KEYS = {"", "your-gemini-api-key-here"}
_TRANSIENT_RETRY_STATUS_CODES = [408, 500, 502, 503, 504]

SchemaT = TypeVar("SchemaT", bound=BaseModel)
QuestionItemT = TypeVar("QuestionItemT", bound=GeneratedQuestionItem)

SYSTEM_INSTRUCTION = (
    "You are an expert technical, behavioral, and algorithms interviewer. "
    "Generate clear, relevant, non-repetitive interview questions tailored to "
    "the candidate's job role, experience level, interview type, skills, and "
    "requested difficulty. Respond strictly with valid JSON matching the "
    "requested schema."
)

EVALUATION_SYSTEM_INSTRUCTION = (
    "You are an expert interview evaluator. Assess the candidate's answer "
    "objectively on four criteria: technical correctness, relevance to the "
    "question, completeness of key concepts, and clarity of explanation. "
    "Provide a fair score from 0 to 10 and structured, constructive feedback. "
    "Respond strictly with valid JSON matching the requested schema."
)

RESUME_ANALYSIS_SYSTEM_INSTRUCTION = (
    "You are an expert technical recruiter and resume reviewer. "
    "Extract structured candidate information accurately without fabricating "
    "missing contact details, credentials, work history, or projects. "
    "Build an evidence-grounded skill profile: categorize technical skills, "
    "distinguish skills demonstrated in work experience or projects from "
    "unsubstantiated skills, and assign proficiency levels (Beginner, "
    "Intermediate, Advanced) ONLY when clear resume evidence supports them—"
    "otherwise use 'Unknown'. Evaluate the resume objectively across skills, "
    "experience, projects, education, and overall clarity and completeness, "
    "providing a score out of 100 and actionable feedback. Respond strictly "
    "with valid JSON matching the requested schema."
)

JOB_MATCH_SYSTEM_INSTRUCTION = (
    "You are an expert technical hiring manager and career coach. "
    "Compare a candidate's structured skill profile, projects, and work "
    "experience against a target job role and optional job description. "
    "Only reference projects and work experience actually present in the "
    "candidate data—never invent experience or projects. Provide an accurate "
    "0-100 match score, categorize matching, partially matching, and missing "
    "skills, and give personalized improvement and learning recommendations. "
    "Respond strictly with valid JSON matching the requested schema."
)

PERSONALIZED_QUESTIONS_SYSTEM_INSTRUCTION = (
    "You are an expert interviewer tailoring questions to a candidate's "
    "actual resume and target role. Generate clear, non-repetitive, practical "
    "interview questions grounded strictly in the candidate's listed skills, "
    "projects, work experience, education, and target-role skill gaps. "
    "Never invent projects or jobs not present in the resume data. "
    "Respond strictly with valid JSON matching the requested schema."
)

_INTERVIEW_TYPE_GUIDANCE: dict[InterviewType, str] = {
    InterviewType.TECHNICAL: (
        "Focus on practical system design, language/framework internals, "
        "debugging, architecture trade-offs, and real-world engineering scenarios "
        "related to the listed skills."
    ),
    InterviewType.HR: (
        "Focus on behavioral, situational, teamwork, communication, ownership, "
        "conflict-resolution, and career-motivation questions suited to the role "
        "and experience level (STAR-method friendly)."
    ),
    InterviewType.DSA: (
        "Focus on data structures, algorithms, problem-solving patterns, time and "
        "space complexity analysis, and edge cases relevant to the requested "
        "difficulty level."
    ),
}


def _get_gemini_api_key() -> str:
    """Return the configured Gemini API key or raise 503 if missing."""
    api_key = settings.GEMINI_API_KEY.strip()
    if api_key in _PLACEHOLDER_KEYS:
        logger.warning("Gemini API request blocked: GEMINI_API_KEY is not set.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Gemini API key is not configured. Set GEMINI_API_KEY in your .env file."
            ),
        )
    return api_key


def _get_gemini_model() -> str:
    """Return the configured Gemini model name or raise 503 if blank."""
    model_name = settings.LLM_MODEL.strip()
    if not model_name:
        logger.warning("Gemini API request blocked: LLM_MODEL is not set.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM_MODEL is not configured. Set LLM_MODEL in your .env file.",
        )
    return model_name


def _build_question_prompt(request: QuestionGenerateRequest) -> str:
    """Build a structured prompt tailored to the interview type and inputs."""
    skills_text = ", ".join(request.skills)
    type_guidance = _INTERVIEW_TYPE_GUIDANCE[request.interview_type]

    return (
        f"Generate exactly {request.number_of_questions} unique, non-repetitive "
        f"interview questions with the following requirements:\n"
        f"- Job Role: {request.job_role}\n"
        f"- Experience Level: {request.experience_level.value}\n"
        f"- Interview Type: {request.interview_type.value}\n"
        f"- Skills to Cover: {skills_text}\n"
        f"- Difficulty: {request.difficulty.value}\n\n"
        f"Interview Type Focus:\n{type_guidance}\n\n"
        "Guidelines:\n"
        "1. Every question must be distinct and directly relevant to the role and skills.\n"
        "2. Set 'difficulty' to the requested difficulty level.\n"
        "3. Set 'category' to the primary skill or topic tested by the question.\n"
        "4. Include 2 to 5 concise 'expected_topics' per question describing key concepts "
        "a strong candidate should mention."
    )


def _build_evaluation_prompt(
    *,
    job_role: str,
    experience_level: str,
    interview_type: str,
    question_text: str,
    category: str,
    difficulty: str,
    answer_text: str,
) -> str:
    """Build a structured prompt for evaluating a candidate's answer."""
    return (
        "Evaluate the candidate's interview answer using the context below:\n"
        f"- Job Role: {job_role}\n"
        f"- Experience Level: {experience_level}\n"
        f"- Interview Type: {interview_type}\n"
        f"- Question Category: {category}\n"
        f"- Question Difficulty: {difficulty}\n"
        f"- Interview Question: {question_text}\n\n"
        f"Candidate's Answer:\n{answer_text}\n\n"
        "Evaluation Criteria:\n"
        "1. Technical correctness\n"
        "2. Relevance to the question\n"
        "3. Completeness of key points\n"
        "4. Clarity and structure\n\n"
        "Output Requirements:\n"
        "- 'score': numeric score from 0.0 to 10.0.\n"
        "- 'feedback.strengths': list of specific strengths in the answer.\n"
        "- 'feedback.weaknesses': list of specific weaknesses or inaccuracies.\n"
        "- 'feedback.missing_key_points': list of important concepts missed.\n"
        "- 'feedback.suggested_improved_answer': a clear, strong improved answer.\n"
        "- 'feedback.overall_feedback': concise overall assessment referencing "
        "correctness, relevance, completeness, and clarity."
    )


def _build_resume_analysis_prompt(
    *,
    resume_text: str,
    target_role: str | None = None,
) -> str:
    """Build a structured prompt for resume profiling and evaluation."""
    role_line = (
        f"Target Role Context: {target_role}\n\n" if target_role else ""
    )
    return (
        "Analyze the following resume text.\n"
        f"{role_line}"
        "Tasks:\n"
        "1. Extract structured facts into 'extracted_data': candidate_name, email, "
        "phone (use null when absent—never invent contact info), education, "
        "work_experience, projects (with name, concise description, and "
        "project-wise technologies), and certifications.\n"
        "2. Build 'skill_profile':\n"
        "   - 'technical_skills': categorize every technical skill into "
        "programming_languages, frameworks_and_libraries, databases, "
        "cloud_platforms, developer_tools, and other_technologies.\n"
        "   - 'soft_skills': interpersonal, communication, or leadership skills.\n"
        "   - 'experience_summary': concise summary of work experience (or state "
        "explicitly if none is provided).\n"
        "   - 'project_summary': concise summary of projects (or state explicitly "
        "if none are provided).\n"
        "   - 'evidence_backed_skills': skills directly demonstrated in work "
        "experience or projects.\n"
        "   - 'skills_without_evidence': skills listed without supporting work "
        "experience or project evidence.\n"
        "   - 'skill_proficiencies': for each key technical skill, provide "
        "'skill', 'has_supporting_evidence' (boolean), and 'proficiency_level' "
        "('Beginner', 'Intermediate', 'Advanced', or 'Unknown'). Use 'Unknown' "
        "whenever supporting evidence is missing or insufficient.\n"
        "   - 'strongest_technical_areas': top verified technical strengths.\n"
        "   - 'skills_requiring_improvement': weak, missing, or unsubstantiated "
        "skills relevant to the candidate's profile or target role.\n"
        "3. Score each category from 0 to 100 in 'section_scores': skills, "
        "experience, projects, education, and clarity_and_completeness.\n"
        "4. Compute 'overall_score' from 0 to 100 reflecting overall resume strength.\n"
        "5. Provide actionable lists in 'feedback': strengths, weaknesses, "
        "missing_information, and improvement_suggestions.\n\n"
        f"Resume Text:\n{resume_text}"
    )


def _build_job_match_prompt(
    *,
    target_role: str,
    job_description: str | None,
    skill_profile: CandidateSkillProfile,
    work_experience: list[ResumeExperienceItem],
    projects: list[ResumeProjectItem],
) -> str:
    """Build a structured prompt comparing candidate profile to a target job role."""
    jd_section = (
        f"Job Description:\n{job_description}\n\n"
        if job_description
        else "Job Description: Not provided (evaluate against standard industry expectations for the target role).\n\n"
    )
    experience_json = [item.model_dump() for item in work_experience]
    projects_json = [item.model_dump() for item in projects]

    return (
        f"Target Job Role: {target_role}\n\n"
        f"{jd_section}"
        f"Candidate Skill Profile JSON:\n{skill_profile.model_dump_json()}\n\n"
        f"Candidate Work Experience:\n{experience_json}\n\n"
        f"Candidate Projects:\n{projects_json}\n\n"
        "Instructions:\n"
        "1. Compute 'match_score' (0-100) reflecting how well the candidate matches "
        "the target role and job description (penalize missing core skills or lack of evidence).\n"
        "2. Write a concise 'match_summary'.\n"
        "3. Populate 'skill_gap':\n"
        "   - 'matching_skills': required/relevant skills strongly supported by the candidate.\n"
        "   - 'partially_matching_skills': related or foundational skills, or skills listed "
        "without strong project/work depth.\n"
        "   - 'missing_skills': required or expected skills absent from the candidate profile.\n"
        "4. Populate 'relevant_projects' and 'relevant_work_experience' ONLY from the "
        "provided lists (return empty lists if none exist or none are relevant).\n"
        "5. Provide personalized 'improvement_suggestions' and prioritized "
        "'learning_recommendations' (High, Medium, Low)."
    )


def _build_personalized_question_prompt(
    *,
    request: PersonalizedQuestionGenerateRequest,
    extracted_data: ResumeExtractedData,
    skill_profile: CandidateSkillProfile,
) -> str:
    """Build a prompt for generating resume-grounded personalized questions."""
    type_guidance = _INTERVIEW_TYPE_GUIDANCE[request.interview_type]
    return (
        f"Generate exactly {request.number_of_questions} unique, non-repetitive "
        f"personalized interview questions.\n"
        f"- Target Role: {request.target_role}\n"
        f"- Interview Type: {request.interview_type.value}\n"
        f"- Difficulty: {request.difficulty.value}\n\n"
        f"Interview Type Focus:\n{type_guidance}\n\n"
        f"Candidate Extracted Resume Data:\n{extracted_data.model_dump_json()}\n\n"
        f"Candidate Skill Profile:\n{skill_profile.model_dump_json()}\n\n"
        "Guidelines:\n"
        "1. Base questions on the candidate's actual skills, projects, work "
        "experience, and education.\n"
        "2. When projects or work experience are present, include project-specific "
        "and practical implementation/trade-off questions referencing those items.\n"
        "3. Include questions probing missing, weak, or unsubstantiated skills "
        "('skills_requiring_improvement' or 'skills_without_evidence') when "
        "relevant to the target role.\n"
        "4. If projects or work experience are absent, focus on listed skills, "
        "education, and core target-role fundamentals without inventing history.\n"
        "5. For each question, set 'difficulty' to the requested difficulty, "
        "'category' to the primary skill/topic, 'expected_topics' (2-5 items), "
        "and 'resume_context' explaining the exact resume skill, project, "
        "experience, education, or gap that motivated the question.\n"
        "6. Set 'inferred_experience_level' to Beginner, Intermediate, or Advanced "
        "based on the candidate's resume."
    )


def _deduplicate_questions(
    items: list[QuestionItemT],
    limit: int,
) -> list[QuestionItemT]:
    """Remove duplicate questions while preserving order up to the requested limit."""
    unique_items: list[QuestionItemT] = []
    seen_questions: set[str] = set()
    for item in items:
        key = item.question.strip().lower()
        if key and key not in seen_questions:
            seen_questions.add(key)
            unique_items.append(item)
        if len(unique_items) == limit:
            break
    return unique_items


def _extract_retry_after(exc: Exception, default_seconds: str) -> str:
    """Read Retry-After header from an SDK error response if present."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after and str(retry_after).strip():
            return str(retry_after).strip()
    return default_seconds


def _is_quota_exhausted_message(exc: Exception) -> bool:
    """Detect whether a 429 error indicates daily/tier quota exhaustion."""
    message = str(exc).lower()
    return any(
        marker in message
        for marker in ("per day", "quota", "free tier", "daily limit")
    )


def _map_gemini_error(exc: Exception) -> HTTPException:
    """Map Gemini SDK and network exceptions to safe HTTP errors without leaking keys."""
    if isinstance(exc, (interactions_errors.APITimeoutError, TimeoutError)):
        logger.error("Gemini API request timed out (%s).", type(exc).__name__)
        return HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=(
                "Gemini service timed out while processing the request. "
                "Please try again shortly."
            ),
        )

    if isinstance(exc, interactions_errors.APIConnectionError):
        logger.error("Gemini API connection failed (%s).", type(exc).__name__)
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Unable to reach the Gemini service. "
                "Please check network connectivity and try again."
            ),
        )

    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    is_api_error = (
        isinstance(exc, (genai_errors.APIError, interactions_errors.APIError))
        or status_code is not None
    )

    if is_api_error:
        logger.error(
            "Gemini API error occurred (code=%s, type=%s).",
            status_code,
            type(exc).__name__,
        )
        if status_code == 429:
            retry_after = _extract_retry_after(exc, default_seconds="60")
            detail = (
                "Gemini API rate limit or daily quota exceeded for the configured "
                "model. Please retry later or check your Gemini API quota."
                if _is_quota_exhausted_message(exc)
                else "Gemini API rate limit exceeded. Please wait briefly and try again."
            )
            return HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=detail,
                headers={"Retry-After": retry_after},
            )
        if status_code in (401, 403):
            return HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    "Gemini authentication failed. Please verify your API key "
                    "configuration."
                ),
            )
        if status_code == 404:
            return HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Configured Gemini model was not found or is unavailable.",
            )
        if status_code == 503:
            retry_after = _extract_retry_after(exc, default_seconds="30")
            return HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "Gemini service is temporarily unavailable due to high demand. "
                    "Please try again shortly."
                ),
                headers={"Retry-After": retry_after},
            )
        return HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to process request with Gemini.",
        )

    logger.error("Unexpected error while calling Gemini (%s).", type(exc).__name__)
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail="Unable to reach the Gemini service. Please try again later.",
    )


def _call_gemini_structured(
    *,
    system_instruction: str,
    prompt: str,
    response_schema: type[SchemaT],
) -> SchemaT:
    """Execute a structured-JSON Gemini interaction and validate its response."""
    api_key = _get_gemini_api_key()
    model_name = _get_gemini_model()

    client = genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(
            timeout=60000,
            retry_options=genai_types.HttpRetryOptions(
                attempts=2,
                initial_delay=1.0,
                max_delay=3.0,
                http_status_codes=_TRANSIENT_RETRY_STATUS_CODES,
            ),
        ),
    )

    try:
        interaction = client.interactions.create(
            model=model_name,
            system_instruction=system_instruction,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": response_schema.model_json_schema(),
            },
            store=False,
            timeout=60.0,
        )
    except Exception as exc:
        raise _map_gemini_error(exc) from exc

    raw_output = getattr(interaction, "output_text", None)
    if not raw_output or not raw_output.strip():
        logger.error("Gemini returned an empty output_text response.")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Gemini returned an empty response.",
        )

    try:
        return response_schema.model_validate_json(raw_output)
    except (ValidationError, ValueError) as exc:
        logger.error(
            "Gemini returned invalid structured JSON (%s).", type(exc).__name__
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Gemini returned an invalid JSON structure.",
        ) from exc


def generate_questions_with_gemini(
    request: QuestionGenerateRequest,
) -> QuestionGenerateResponse:
    """Generate structured interview questions using the Google Gemini API."""
    prompt = _build_question_prompt(request)
    parsed = _call_gemini_structured(
        system_instruction=SYSTEM_INSTRUCTION,
        prompt=prompt,
        response_schema=QuestionGenerateResponse,
    )

    questions = _deduplicate_questions(
        parsed.questions, limit=request.number_of_questions
    )
    if not questions:
        logger.error("Gemini response contained zero valid questions after parsing.")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Gemini did not generate any valid interview questions.",
        )

    return QuestionGenerateResponse(questions=questions)


def evaluate_answer_with_gemini(
    *,
    job_role: str,
    experience_level: str,
    interview_type: str,
    question_text: str,
    category: str,
    difficulty: str,
    answer_text: str,
) -> AnswerEvaluationResult:
    """Evaluate a candidate's answer using Gemini and return score + structured feedback."""
    prompt = _build_evaluation_prompt(
        job_role=job_role,
        experience_level=experience_level,
        interview_type=interview_type,
        question_text=question_text,
        category=category,
        difficulty=difficulty,
        answer_text=answer_text,
    )
    evaluation = _call_gemini_structured(
        system_instruction=EVALUATION_SYSTEM_INSTRUCTION,
        prompt=prompt,
        response_schema=AnswerEvaluationResult,
    )
    return AnswerEvaluationResult(
        score=round(evaluation.score, 1),
        feedback=evaluation.feedback,
    )


def analyze_resume_with_gemini(
    *,
    resume_text: str,
    target_role: str | None = None,
) -> ResumeAnalysisAIResult:
    """Extract structured resume details and evaluate resume quality using Gemini."""
    prompt = _build_resume_analysis_prompt(
        resume_text=resume_text,
        target_role=target_role,
    )
    return _call_gemini_structured(
        system_instruction=RESUME_ANALYSIS_SYSTEM_INSTRUCTION,
        prompt=prompt,
        response_schema=ResumeAnalysisAIResult,
    )


def match_job_role_with_gemini(
    *,
    target_role: str,
    job_description: str | None,
    skill_profile: CandidateSkillProfile,
    work_experience: list[ResumeExperienceItem],
    projects: list[ResumeProjectItem],
) -> JobMatchAIResult:
    """Match a candidate's skill profile against a target job role using Gemini."""
    prompt = _build_job_match_prompt(
        target_role=target_role,
        job_description=job_description,
        skill_profile=skill_profile,
        work_experience=work_experience,
        projects=projects,
    )
    return _call_gemini_structured(
        system_instruction=JOB_MATCH_SYSTEM_INSTRUCTION,
        prompt=prompt,
        response_schema=JobMatchAIResult,
    )


def generate_personalized_questions_with_gemini(
    *,
    request: PersonalizedQuestionGenerateRequest,
    extracted_data: ResumeExtractedData,
    skill_profile: CandidateSkillProfile,
) -> PersonalizedQuestionGenerateResponse:
    """Generate personalized interview questions grounded in a candidate's resume."""
    prompt = _build_personalized_question_prompt(
        request=request,
        extracted_data=extracted_data,
        skill_profile=skill_profile,
    )
    parsed = _call_gemini_structured(
        system_instruction=PERSONALIZED_QUESTIONS_SYSTEM_INSTRUCTION,
        prompt=prompt,
        response_schema=PersonalizedQuestionGenerateResponse,
    )

    unique_items = _deduplicate_questions(
        parsed.questions, limit=request.number_of_questions
    )

    if not unique_items:
        logger.error(
            "Gemini response contained zero valid personalized questions after parsing."
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Gemini did not generate any valid personalized questions.",
        )

    return PersonalizedQuestionGenerateResponse(
        inferred_experience_level=parsed.inferred_experience_level,
        questions=unique_items,
    )
