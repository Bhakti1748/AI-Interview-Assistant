import hashlib
import logging

from fastapi import HTTPException, status
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.resume import ResumeAnalysisCache, ResumeJobMatchCache
from app.models.user import User
from app.schemas.resume import (
    CandidateSkillProfile,
    CategorizedTechnicalSkills,
    JobMatchAIResult,
    JobMatchRequest,
    JobMatchResponse,
    ResumeAnalysisAIResult,
    ResumeAnalysisResponse,
    ResumeExtractedData,
    SkillGapBreakdown,
    SkillProficiencyItem,
    SkillProficiencyLevel,
)
from app.services.gemini_service import (
    analyze_resume_with_gemini,
    match_job_role_with_gemini,
)
from app.services.resume_service import get_owned_resume, get_resume_extracted_text

logger = logging.getLogger(__name__)


def _dedupe_str_list(values: list[str]) -> list[str]:
    """Trim and deduplicate strings case-insensitively while preserving order."""
    result: list[str] = []
    seen: set[str] = set()
    for item in values:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _normalize_skill_profile(ai_result: ResumeAnalysisAIResult) -> CandidateSkillProfile:
    """Normalize categorized skills and enforce evidence-backed proficiency rules."""
    profile = ai_result.skill_profile
    extracted = ai_result.extracted_data

    cats = profile.technical_skills
    categorized = CategorizedTechnicalSkills(
        programming_languages=_dedupe_str_list(cats.programming_languages),
        frameworks_and_libraries=_dedupe_str_list(cats.frameworks_and_libraries),
        databases=_dedupe_str_list(cats.databases),
        cloud_platforms=_dedupe_str_list(cats.cloud_platforms),
        developer_tools=_dedupe_str_list(cats.developer_tools),
        other_technologies=_dedupe_str_list(cats.other_technologies),
    )

    has_experience_or_projects = bool(
        extracted.work_experience or extracted.projects
    )
    evidence_backed = _dedupe_str_list(profile.evidence_backed_skills)
    without_evidence = _dedupe_str_list(profile.skills_without_evidence)

    if not has_experience_or_projects:
        all_tech_skills = _dedupe_str_list(
            categorized.programming_languages
            + categorized.frameworks_and_libraries
            + categorized.databases
            + categorized.cloud_platforms
            + categorized.developer_tools
            + categorized.other_technologies
            + evidence_backed
            + without_evidence
        )
        evidence_backed = []
        without_evidence = all_tech_skills

    evidence_keys = {s.lower() for s in evidence_backed}
    no_evidence_keys = {s.lower() for s in without_evidence} - evidence_keys

    normalized_proficiencies: list[SkillProficiencyItem] = []
    seen_prof_skills: set[str] = set()
    for item in profile.skill_proficiencies:
        skill_name = item.skill.strip()
        if not skill_name:
            continue
        key = skill_name.lower()
        if key in seen_prof_skills:
            continue
        seen_prof_skills.add(key)

        supported = (
            has_experience_or_projects
            and item.has_supporting_evidence
            and key not in no_evidence_keys
        )
        level = (
            item.proficiency_level
            if supported
            else SkillProficiencyLevel.UNKNOWN
        )
        normalized_proficiencies.append(
            SkillProficiencyItem(
                skill=skill_name,
                proficiency_level=level,
                has_supporting_evidence=supported,
            )
        )

    return CandidateSkillProfile(
        technical_skills=categorized,
        soft_skills=_dedupe_str_list(profile.soft_skills),
        experience_summary=(
            profile.experience_summary
            if extracted.work_experience
            else "No work experience provided in resume."
        ),
        project_summary=(
            profile.project_summary
            if extracted.projects
            else "No projects provided in resume."
        ),
        evidence_backed_skills=evidence_backed,
        skills_without_evidence=[
            s for s in without_evidence if s.lower() in no_evidence_keys
        ],
        skill_proficiencies=normalized_proficiencies,
        strongest_technical_areas=(
            _dedupe_str_list(profile.strongest_technical_areas)
            if has_experience_or_projects
            else []
        ),
        skills_requiring_improvement=_dedupe_str_list(
            profile.skills_requiring_improvement
        ),
    )


def _normalize_target_role(target_role: str | None) -> str | None:
    """Trim optional target_role and convert empty strings to None."""
    if target_role is None:
        return None
    cleaned = target_role.strip()
    return cleaned or None


def _build_job_match_cache_key(
    target_role: str,
    job_description: str | None,
) -> str:
    """Build a deterministic SHA-256 cache key for (target_role, job_description)."""
    role_key = target_role.strip().lower()
    desc_key = job_description.strip() if job_description is not None else ""
    raw = f"{role_key}\n{desc_key}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def analyze_user_resume(
    db: Session,
    current_user: User,
    resume_id: int,
    target_role: str | None = None,
) -> ResumeAnalysisResponse:
    """Retrieve extracted resume text for an owned resume, reuse valid cache, or analyze with Gemini."""
    get_owned_resume(db, resume_id, current_user.id)
    normalized_role = _normalize_target_role(target_role)

    cached = (
        db.query(ResumeAnalysisCache)
        .filter(ResumeAnalysisCache.resume_id == resume_id)
        .first()
    )
    if cached is not None and (
        (cached.target_role or "").lower() == (normalized_role or "").lower()
    ):
        try:
            return ResumeAnalysisResponse.model_validate_json(cached.analysis_json)
        except ValidationError:
            logger.warning(
                "Cached resume analysis for resume_id=%s is invalid; recomputing.",
                resume_id,
            )

    resume_text_data = get_resume_extracted_text(
        db=db,
        current_user=current_user,
        resume_id=resume_id,
    )

    ai_result = analyze_resume_with_gemini(
        resume_text=resume_text_data.extracted_text,
        target_role=normalized_role,
    )
    normalized_profile = _normalize_skill_profile(ai_result)

    response = ResumeAnalysisResponse(
        id=resume_text_data.id,
        filename=resume_text_data.filename,
        uploaded_at=resume_text_data.uploaded_at,
        target_role=normalized_role,
        overall_score=ai_result.overall_score,
        section_scores=ai_result.section_scores,
        extracted_data=ai_result.extracted_data,
        skill_profile=normalized_profile,
        feedback=ai_result.feedback,
    )

    serialized = response.model_dump_json()
    try:
        if cached is None:
            cached = ResumeAnalysisCache(
                resume_id=resume_id,
                user_id=current_user.id,
                target_role=normalized_role,
                analysis_json=serialized,
            )
            db.add(cached)
        else:
            cached.target_role = normalized_role
            cached.analysis_json = serialized
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to cache resume analysis (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to save resume analysis result.",
        ) from exc

    return response


def get_saved_resume_analysis(
    db: Session,
    current_user: User,
    resume_id: int,
) -> ResumeAnalysisResponse:
    """Retrieve the latest saved analysis result for an owned resume."""
    get_owned_resume(db, resume_id, current_user.id)
    cached = (
        db.query(ResumeAnalysisCache)
        .filter(
            ResumeAnalysisCache.resume_id == resume_id,
            ResumeAnalysisCache.user_id == current_user.id,
        )
        .first()
    )
    if cached is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No saved analysis found for this resume.",
        )
    try:
        return ResumeAnalysisResponse.model_validate_json(cached.analysis_json)
    except ValidationError as exc:
        logger.error("Stored resume analysis JSON is invalid (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No valid saved analysis found for this resume.",
        ) from exc


def _normalize_job_match_result(
    ai_match: JobMatchAIResult,
    extracted_data: ResumeExtractedData,
) -> JobMatchAIResult:
    """Deduplicate skill gap buckets and guard against hallucinated experience/projects."""
    matching = _dedupe_str_list(ai_match.skill_gap.matching_skills)
    matching_keys = {s.lower() for s in matching}

    partial = [
        s
        for s in _dedupe_str_list(ai_match.skill_gap.partially_matching_skills)
        if s.lower() not in matching_keys
    ]
    partial_keys = {s.lower() for s in partial}

    missing = [
        s
        for s in _dedupe_str_list(ai_match.skill_gap.missing_skills)
        if s.lower() not in matching_keys and s.lower() not in partial_keys
    ]

    relevant_projects = (
        ai_match.relevant_projects if extracted_data.projects else []
    )
    relevant_experience = (
        ai_match.relevant_work_experience
        if extracted_data.work_experience
        else []
    )

    return JobMatchAIResult(
        match_score=ai_match.match_score,
        match_summary=ai_match.match_summary.strip(),
        skill_gap=SkillGapBreakdown(
            matching_skills=matching,
            partially_matching_skills=partial,
            missing_skills=missing,
        ),
        relevant_projects=relevant_projects,
        relevant_work_experience=relevant_experience,
        improvement_suggestions=_dedupe_str_list(
            ai_match.improvement_suggestions
        ),
        learning_recommendations=ai_match.learning_recommendations,
    )


def match_resume_to_job_role(
    db: Session,
    current_user: User,
    resume_id: int,
    payload: JobMatchRequest,
) -> JobMatchResponse:
    """Reuse cached job-match or CandidateSkillProfile to match an owned resume against a job role."""
    get_owned_resume(db, resume_id, current_user.id)
    cache_key = _build_job_match_cache_key(
        payload.target_role, payload.job_description
    )

    cached = (
        db.query(ResumeJobMatchCache)
        .filter(
            ResumeJobMatchCache.resume_id == resume_id,
            ResumeJobMatchCache.cache_key == cache_key,
        )
        .first()
    )
    if cached is not None:
        try:
            return JobMatchResponse.model_validate_json(cached.match_json)
        except ValidationError:
            logger.warning(
                "Cached job-match for resume_id=%s is invalid; recomputing.",
                resume_id,
            )

    analysis = analyze_user_resume(
        db=db,
        current_user=current_user,
        resume_id=resume_id,
        target_role=payload.target_role,
    )

    raw_match = match_job_role_with_gemini(
        target_role=payload.target_role,
        job_description=payload.job_description,
        skill_profile=analysis.skill_profile,
        work_experience=analysis.extracted_data.work_experience,
        projects=analysis.extracted_data.projects,
    )
    normalized_match = _normalize_job_match_result(
        raw_match, analysis.extracted_data
    )

    response = JobMatchResponse(
        id=analysis.id,
        filename=analysis.filename,
        uploaded_at=analysis.uploaded_at,
        target_role=payload.target_role,
        has_job_description=payload.job_description is not None,
        match_score=normalized_match.match_score,
        match_summary=normalized_match.match_summary,
        skill_profile=analysis.skill_profile,
        skill_gap=normalized_match.skill_gap,
        relevant_projects=normalized_match.relevant_projects,
        relevant_work_experience=normalized_match.relevant_work_experience,
        improvement_suggestions=normalized_match.improvement_suggestions,
        learning_recommendations=normalized_match.learning_recommendations,
    )

    serialized = response.model_dump_json()
    try:
        if cached is None:
            cached = ResumeJobMatchCache(
                resume_id=resume_id,
                user_id=current_user.id,
                target_role=payload.target_role,
                job_description=payload.job_description,
                cache_key=cache_key,
                match_json=serialized,
            )
            db.add(cached)
        else:
            cached.target_role = payload.target_role
            cached.job_description = payload.job_description
            cached.match_json = serialized
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to cache job-match result (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to save job-match result.",
        ) from exc

    return response


def get_saved_job_match(
    db: Session,
    current_user: User,
    resume_id: int,
    target_role: str,
    job_description: str | None = None,
) -> JobMatchResponse:
    """Retrieve a cached job-match result for an owned resume, target_role, and job_description."""
    get_owned_resume(db, resume_id, current_user.id)
    try:
        validated = JobMatchRequest(
            target_role=target_role,
            job_description=job_description,
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(),
        ) from exc

    cache_key = _build_job_match_cache_key(
        validated.target_role, validated.job_description
    )
    cached = (
        db.query(ResumeJobMatchCache)
        .filter(
            ResumeJobMatchCache.resume_id == resume_id,
            ResumeJobMatchCache.user_id == current_user.id,
            ResumeJobMatchCache.cache_key == cache_key,
        )
        .first()
    )
    if cached is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No saved job-match result found for this resume and target role.",
        )
    try:
        return JobMatchResponse.model_validate_json(cached.match_json)
    except ValidationError as exc:
        logger.error("Stored job-match JSON is invalid (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No valid saved job-match result found for this resume.",
        ) from exc
