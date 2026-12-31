from datetime import datetime
from enum import Enum
import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class LearningPriority(str, Enum):
    """Priority level for recommended skill learning."""

    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class SkillProficiencyLevel(str, Enum):
    """Estimated proficiency levels grounded in resume evidence."""

    BEGINNER = "Beginner"
    INTERMEDIATE = "Intermediate"
    ADVANCED = "Advanced"
    UNKNOWN = "Unknown"


class ResumeMetadataResponse(BaseModel):
    """Metadata for an uploaded resume without exposing internal storage paths."""

    id: int
    filename: str
    uploaded_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ResumeUploadResponse(ResumeMetadataResponse):
    """Response payload returned after uploading and extracting a resume."""

    character_count: int
    extracted_text: str


class ResumeListResponse(BaseModel):
    """Response payload containing all resumes uploaded by the authenticated user."""

    total_resumes: int
    resumes: list[ResumeMetadataResponse]


class ResumeTextResponse(ResumeMetadataResponse):
    """Response payload containing the extracted text of a specific resume."""

    character_count: int
    extracted_text: str


class ResumeAnalyzeRequest(BaseModel):
    """Optional request payload to tailor resume analysis toward a target role."""

    target_role: str | None = Field(
        default=None,
        max_length=100,
        examples=["Backend Python Developer"],
    )

    @field_validator("target_role")
    @classmethod
    def clean_target_role(cls, value: str | None) -> str | None:
        """Normalize empty strings to None."""
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ResumeEducationItem(BaseModel):
    """Structured education entry extracted from a resume."""

    degree: str = Field(..., description="Degree or qualification name.")
    institution: str | None = Field(
        default=None, description="University, college, or school name."
    )
    duration: str | None = Field(
        default=None, description="Graduation year or study period."
    )


class ResumeExperienceItem(BaseModel):
    """Structured work experience entry extracted from a resume."""

    role: str = Field(..., description="Job title or position held.")
    company: str | None = Field(default=None, description="Employer or organization.")
    duration: str | None = Field(default=None, description="Employment dates.")
    highlights: list[str] = Field(
        default_factory=list,
        description="Key responsibilities or achievements.",
    )


class ResumeProjectItem(BaseModel):
    """Structured project entry extracted from a resume."""

    name: str = Field(..., description="Project title.")
    description: str = Field(..., description="Brief summary of the project.")
    technologies: list[str] = Field(
        default_factory=list,
        description="Technologies or tools used in the project.",
    )


class ResumeExtractedData(BaseModel):
    """Structured candidate facts extracted from resume text."""

    candidate_name: str | None = Field(
        default=None, description="Full name of the candidate if present."
    )
    email: str | None = Field(
        default=None, description="Email address if present."
    )
    phone: str | None = Field(
        default=None, description="Phone number if present."
    )
    education: list[ResumeEducationItem] = Field(default_factory=list)
    work_experience: list[ResumeExperienceItem] = Field(default_factory=list)
    projects: list[ResumeProjectItem] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)


class CategorizedTechnicalSkills(BaseModel):
    """Technical skills grouped by domain category."""

    programming_languages: list[str] = Field(default_factory=list)
    frameworks_and_libraries: list[str] = Field(default_factory=list)
    databases: list[str] = Field(default_factory=list)
    cloud_platforms: list[str] = Field(default_factory=list)
    developer_tools: list[str] = Field(default_factory=list)
    other_technologies: list[str] = Field(default_factory=list)


class SkillProficiencyItem(BaseModel):
    """Evidence-backed skill proficiency assessment."""

    skill: str = Field(..., min_length=1)
    proficiency_level: SkillProficiencyLevel = SkillProficiencyLevel.UNKNOWN
    has_supporting_evidence: bool = Field(
        default=False,
        description="True when supported by work experience or projects.",
    )

    @model_validator(mode="after")
    def enforce_unknown_without_evidence(self) -> "SkillProficiencyItem":
        """Never assign a proficiency level if no supporting evidence exists."""
        if not self.has_supporting_evidence:
            self.proficiency_level = SkillProficiencyLevel.UNKNOWN
        return self


class CandidateSkillProfile(BaseModel):
    """Structured candidate skill and experience profile."""

    technical_skills: CategorizedTechnicalSkills = Field(
        default_factory=CategorizedTechnicalSkills
    )
    soft_skills: list[str] = Field(default_factory=list)
    experience_summary: str = Field(
        default="Insufficient work experience information provided in resume."
    )
    project_summary: str = Field(
        default="Insufficient project information provided in resume."
    )
    evidence_backed_skills: list[str] = Field(default_factory=list)
    skills_without_evidence: list[str] = Field(default_factory=list)
    skill_proficiencies: list[SkillProficiencyItem] = Field(default_factory=list)
    strongest_technical_areas: list[str] = Field(default_factory=list)
    skills_requiring_improvement: list[str] = Field(default_factory=list)

    @field_validator("experience_summary", mode="before")
    @classmethod
    def default_experience_summary(cls, value: str | None) -> str:
        """Provide a safe fallback if experience summary is empty."""
        cleaned = (value or "").strip()
        return cleaned or "Insufficient work experience information provided in resume."

    @field_validator("project_summary", mode="before")
    @classmethod
    def default_project_summary(cls, value: str | None) -> str:
        """Provide a safe fallback if project summary is empty."""
        cleaned = (value or "").strip()
        return cleaned or "Insufficient project information provided in resume."


class ResumeSectionScores(BaseModel):
    """Section-wise resume evaluation scores out of 100."""

    skills: int = Field(..., ge=0, le=100)
    experience: int = Field(..., ge=0, le=100)
    projects: int = Field(..., ge=0, le=100)
    education: int = Field(..., ge=0, le=100)
    clarity_and_completeness: int = Field(..., ge=0, le=100)


class ResumeAnalysisFeedback(BaseModel):
    """Structured resume critique and improvement recommendations."""

    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    improvement_suggestions: list[str] = Field(default_factory=list)


class ResumeAnalysisAIResult(BaseModel):
    """Validated structured output returned by Gemini for resume analysis."""

    extracted_data: ResumeExtractedData
    skill_profile: CandidateSkillProfile
    overall_score: int = Field(..., ge=0, le=100)
    section_scores: ResumeSectionScores
    feedback: ResumeAnalysisFeedback


class ResumeAnalysisResponse(ResumeMetadataResponse):
    """API response payload for AI-powered resume analysis and skill profiling."""

    target_role: str | None = None
    overall_score: int = Field(..., ge=0, le=100)
    section_scores: ResumeSectionScores
    extracted_data: ResumeExtractedData
    skill_profile: CandidateSkillProfile
    feedback: ResumeAnalysisFeedback


class JobMatchRequest(BaseModel):
    """Request payload for matching an uploaded resume against a target job role."""

    target_role: str = Field(
        ...,
        min_length=2,
        max_length=100,
        examples=["Backend Python Developer"],
    )
    job_description: str | None = Field(
        default=None,
        max_length=15000,
        examples=[
            "Looking for a Backend Python Developer experienced with FastAPI, PostgreSQL, Docker, and AWS."
        ],
    )

    @field_validator("target_role")
    @classmethod
    def validate_target_role(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank or non-meaningful roles."""
        cleaned = value.strip()
        if len(cleaned) < 2 or not re.search(r"[A-Za-z]", cleaned):
            raise ValueError(
                "target_role must contain at least 2 characters with letters."
            )
        return cleaned

    @field_validator("job_description")
    @classmethod
    def validate_job_description(cls, value: str | None) -> str | None:
        """Validate optional job_description to reject blank or gibberish text."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(
                "job_description cannot be empty when provided; omit it or pass null."
            )
        words = re.findall(r"[A-Za-z]{2,}", cleaned)
        if len(cleaned) < 20 or len(words) < 3:
            raise ValueError(
                "job_description is too short or invalid; provide at least 20 characters and 3 meaningful words."
            )
        return cleaned


class SkillGapBreakdown(BaseModel):
    """Categorized skill comparison between the candidate and target role."""

    matching_skills: list[str] = Field(default_factory=list)
    partially_matching_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)


class RelevantProjectMatch(BaseModel):
    """Project from the resume that supports the target job role."""

    name: str
    relevance_reason: str
    matched_technologies: list[str] = Field(default_factory=list)


class RelevantExperienceMatch(BaseModel):
    """Work experience from the resume that supports the target job role."""

    role: str
    company: str | None = None
    relevance_reason: str


class LearningRecommendationItem(BaseModel):
    """Personalized learning recommendation for closing a skill gap."""

    skill: str
    priority: LearningPriority = LearningPriority.MEDIUM
    recommended_action: str


class JobMatchAIResult(BaseModel):
    """Validated structured output returned by Gemini for job-role matching."""

    match_score: int = Field(..., ge=0, le=100)
    match_summary: str = Field(..., min_length=5)
    skill_gap: SkillGapBreakdown
    relevant_projects: list[RelevantProjectMatch] = Field(default_factory=list)
    relevant_work_experience: list[RelevantExperienceMatch] = Field(
        default_factory=list
    )
    improvement_suggestions: list[str] = Field(default_factory=list)
    learning_recommendations: list[LearningRecommendationItem] = Field(
        default_factory=list
    )


class JobMatchResponse(ResumeMetadataResponse):
    """API response payload for job-role matching and skill gap analysis."""

    target_role: str
    has_job_description: bool
    match_score: int = Field(..., ge=0, le=100)
    match_summary: str
    skill_profile: CandidateSkillProfile
    skill_gap: SkillGapBreakdown
    relevant_projects: list[RelevantProjectMatch] = Field(default_factory=list)
    relevant_work_experience: list[RelevantExperienceMatch] = Field(
        default_factory=list
    )
    improvement_suggestions: list[str] = Field(default_factory=list)
    learning_recommendations: list[LearningRecommendationItem] = Field(
        default_factory=list
    )
