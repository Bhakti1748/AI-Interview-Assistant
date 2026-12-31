from fastapi import APIRouter, Body, Depends, File, Path, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.db.database import get_db
from app.models.user import User
from app.schemas.resume import (
    JobMatchRequest,
    JobMatchResponse,
    ResumeAnalysisResponse,
    ResumeAnalyzeRequest,
    ResumeListResponse,
    ResumeTextResponse,
    ResumeUploadResponse,
)
from app.services.resume_analysis_service import (
    analyze_user_resume,
    get_saved_job_match,
    get_saved_resume_analysis,
    match_resume_to_job_role,
)
from app.services.resume_service import (
    get_resume_extracted_text,
    list_user_resumes,
    upload_and_extract_resume,
)

router = APIRouter(prefix="/api/resumes", tags=["Resumes"])


@router.post(
    "/upload",
    response_model=ResumeUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_resume(
    file: UploadFile = File(..., description="Resume file in PDF or DOCX format (max 5 MB)."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ResumeUploadResponse:
    """Upload a PDF or DOCX resume, extract its text, and store metadata privately."""
    return await upload_and_extract_resume(
        db=db,
        current_user=current_user,
        upload_file=file,
    )


@router.get(
    "",
    response_model=ResumeListResponse,
    status_code=status.HTTP_200_OK,
)
def get_my_resumes(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ResumeListResponse:
    """Retrieve all resumes uploaded by the authenticated user."""
    return list_user_resumes(db=db, current_user=current_user)


@router.get(
    "/{resume_id}/text",
    response_model=ResumeTextResponse,
    status_code=status.HTTP_200_OK,
)
def get_resume_text(
    resume_id: int = Path(..., gt=0, description="ID of the uploaded resume."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ResumeTextResponse:
    """Retrieve extracted text for a specific resume owned by the user."""
    return get_resume_extracted_text(
        db=db,
        current_user=current_user,
        resume_id=resume_id,
    )


@router.post(
    "/{resume_id}/analyze",
    response_model=ResumeAnalysisResponse,
    status_code=status.HTTP_200_OK,
)
def analyze_resume(
    resume_id: int = Path(..., gt=0, description="ID of the uploaded resume."),
    payload: ResumeAnalyzeRequest | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ResumeAnalysisResponse:
    """Analyze an uploaded resume using Gemini AI and return structured feedback."""
    target_role = payload.target_role if payload is not None else None
    return analyze_user_resume(
        db=db,
        current_user=current_user,
        resume_id=resume_id,
        target_role=target_role,
    )


@router.get(
    "/{resume_id}/analysis",
    response_model=ResumeAnalysisResponse,
    status_code=status.HTTP_200_OK,
)
def get_resume_analysis(
    resume_id: int = Path(..., gt=0, description="ID of the uploaded resume."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ResumeAnalysisResponse:
    """Retrieve the latest saved AI analysis result for an owned resume."""
    return get_saved_resume_analysis(
        db=db,
        current_user=current_user,
        resume_id=resume_id,
    )


@router.post(
    "/{resume_id}/match",
    response_model=JobMatchResponse,
    status_code=status.HTTP_200_OK,
)
def match_resume_job_role(
    payload: JobMatchRequest,
    resume_id: int = Path(..., gt=0, description="ID of the uploaded resume."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> JobMatchResponse:
    """Match an uploaded resume against a target job role and optional job description."""
    return match_resume_to_job_role(
        db=db,
        current_user=current_user,
        resume_id=resume_id,
        payload=payload,
    )


@router.get(
    "/{resume_id}/match",
    response_model=JobMatchResponse,
    status_code=status.HTTP_200_OK,
)
def get_resume_job_match(
    resume_id: int = Path(..., gt=0, description="ID of the uploaded resume."),
    target_role: str = Query(
        ...,
        min_length=2,
        max_length=100,
        description="Target job role used when caching the match.",
    ),
    job_description: str | None = Query(
        default=None,
        max_length=15000,
        description="Optional job description used when caching the match.",
    ),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> JobMatchResponse:
    """Retrieve a cached job-match result for an owned resume and target role."""
    return get_saved_job_match(
        db=db,
        current_user=current_user,
        resume_id=resume_id,
        target_role=target_role,
        job_description=job_description,
    )
