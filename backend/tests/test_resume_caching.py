from datetime import datetime, timezone
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.security import create_access_token, hash_password
from app.db.database import Base, get_db
from app.main import app
from app.models.resume import Resume, ResumeAnalysisCache, ResumeJobMatchCache
from app.models.user import User
from app.schemas.resume import (
    CandidateSkillProfile,
    CategorizedTechnicalSkills,
    JobMatchAIResult,
    LearningPriority,
    LearningRecommendationItem,
    RelevantExperienceMatch,
    RelevantProjectMatch,
    ResumeAnalysisAIResult,
    ResumeAnalysisFeedback,
    ResumeExperienceItem,
    ResumeExtractedData,
    ResumeProjectItem,
    ResumeSectionScores,
    ResumeTextResponse,
    SkillGapBreakdown,
    SkillProficiencyItem,
    SkillProficiencyLevel,
)


def _mock_analysis_ai_result(score: int = 85) -> ResumeAnalysisAIResult:
    return ResumeAnalysisAIResult(
        extracted_data=ResumeExtractedData(
            candidate_name="Alice Developer",
            email="alice@example.com",
            phone="+1-555-0100",
            education=[],
            work_experience=[
                ResumeExperienceItem(
                    role="Backend Engineer",
                    company="Acme Corp",
                    duration="2023-2026",
                    highlights=["Built FastAPI microservices"],
                )
            ],
            projects=[
                ResumeProjectItem(
                    name="Interview Assistant",
                    description="AI interview prep backend",
                    technologies=["Python", "FastAPI", "PostgreSQL"],
                )
            ],
            certifications=[],
        ),
        skill_profile=CandidateSkillProfile(
            technical_skills=CategorizedTechnicalSkills(
                programming_languages=["Python"],
                frameworks_and_libraries=["FastAPI"],
                databases=["PostgreSQL"],
                cloud_platforms=[],
                developer_tools=[],
                other_technologies=[],
            ),
            soft_skills=["Communication"],
            experience_summary="3 years building FastAPI services.",
            project_summary="Built Interview Assistant backend.",
            evidence_backed_skills=["Python", "FastAPI", "PostgreSQL"],
            skills_without_evidence=[],
            skill_proficiencies=[
                SkillProficiencyItem(
                    skill="Python",
                    proficiency_level=SkillProficiencyLevel.ADVANCED,
                    has_supporting_evidence=True,
                )
            ],
            strongest_technical_areas=["Backend APIs"],
            skills_requiring_improvement=["Kubernetes"],
        ),
        overall_score=score,
        section_scores=ResumeSectionScores(
            skills=85,
            experience=84,
            projects=86,
            education=80,
            clarity_and_completeness=88,
        ),
        feedback=ResumeAnalysisFeedback(
            strengths=["Strong FastAPI and PostgreSQL experience"],
            weaknesses=["Limited cloud orchestration details"],
            missing_information=[],
            improvement_suggestions=["Add Docker/Kubernetes metrics"],
        ),
    )


def _mock_job_match_ai_result(score: int = 82) -> JobMatchAIResult:
    return JobMatchAIResult(
        match_score=score,
        match_summary="Strong backend Python match with minor cloud gaps.",
        skill_gap=SkillGapBreakdown(
            matching_skills=["Python", "FastAPI", "PostgreSQL"],
            partially_matching_skills=[],
            missing_skills=["Docker", "AWS"],
        ),
        relevant_projects=[
            RelevantProjectMatch(
                name="Interview Assistant",
                relevance_reason="Uses FastAPI and PostgreSQL.",
                matched_technologies=["FastAPI", "PostgreSQL"],
            )
        ],
        relevant_work_experience=[
            RelevantExperienceMatch(
                role="Backend Engineer",
                company="Acme Corp",
                relevance_reason="Production FastAPI experience.",
            )
        ],
        improvement_suggestions=["Containerize services with Docker."],
        learning_recommendations=[
            LearningRecommendationItem(
                skill="Docker",
                priority=LearningPriority.HIGH,
                recommended_action="Deploy a FastAPI app with Docker Compose.",
            )
        ],
    )


class TestResumeAnalysisAndJobMatchCaching(unittest.TestCase):
    """Tests for resume analysis and job-match caching and GET retrieval APIs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        cls.TestingSessionLocal = sessionmaker(
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            bind=cls.engine,
        )
        Base.metadata.create_all(bind=cls.engine)

    @classmethod
    def tearDownClass(cls) -> None:
        Base.metadata.drop_all(bind=cls.engine)
        cls.engine.dispose()

    def setUp(self) -> None:
        Base.metadata.drop_all(bind=self.engine)
        Base.metadata.create_all(bind=self.engine)

        def override_get_db():
            db = self.TestingSessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

        with self.TestingSessionLocal() as db:
            self.owner = User(
                name="Alice Owner",
                email="alice@example.com",
                hashed_password=hash_password("Password123!"),
            )
            self.other_user = User(
                name="Bob Other",
                email="bob@example.com",
                hashed_password=hash_password("Password123!"),
            )
            db.add_all([self.owner, self.other_user])
            db.commit()
            db.refresh(self.owner)
            db.refresh(self.other_user)

            self.resume = Resume(
                user_id=self.owner.id,
                filename="alice_resume.pdf",
                file_path="uploads/resumes/1/alice_resume.pdf",
            )
            db.add(self.resume)
            db.commit()
            db.refresh(self.resume)

        self.owner_headers = {
            "Authorization": f"Bearer {create_access_token(str(self.owner.id))}"
        }
        self.other_headers = {
            "Authorization": f"Bearer {create_access_token(str(self.other_user.id))}"
        }
        self.fake_text = ResumeTextResponse(
            id=self.resume.id,
            filename=self.resume.filename,
            uploaded_at=datetime(2026, 12, 28, 8, 0, 0, tzinfo=timezone.utc),
            character_count=120,
            extracted_text="Alice Developer. Backend Engineer with Python, FastAPI, PostgreSQL.",
        )

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_analysis_cached_reused_and_retrievable(self) -> None:
        with (
            patch(
                "app.services.resume_analysis_service.get_resume_extracted_text",
                return_value=self.fake_text,
            ) as mock_extract,
            patch(
                "app.services.resume_analysis_service.analyze_resume_with_gemini",
                return_value=_mock_analysis_ai_result(85),
            ) as mock_gemini,
        ):
            first = self.client.post(
                f"/api/resumes/{self.resume.id}/analyze",
                headers=self.owner_headers,
            )
            self.assertEqual(first.status_code, 200)
            self.assertEqual(first.json()["overall_score"], 85)
            self.assertEqual(mock_gemini.call_count, 1)
            self.assertEqual(mock_extract.call_count, 1)

            # Second POST with same target_role (None) reuses cache without Gemini
            second = self.client.post(
                f"/api/resumes/{self.resume.id}/analyze",
                headers=self.owner_headers,
            )
            self.assertEqual(second.status_code, 200)
            self.assertEqual(second.json(), first.json())
            self.assertEqual(mock_gemini.call_count, 1)
            self.assertEqual(mock_extract.call_count, 1)

        # GET returns the persisted analysis
        fetched = self.client.get(
            f"/api/resumes/{self.resume.id}/analysis",
            headers=self.owner_headers,
        )
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.json(), first.json())

        # Re-analyzing with a different target_role updates the single cached row
        with (
            patch(
                "app.services.resume_analysis_service.get_resume_extracted_text",
                return_value=self.fake_text,
            ),
            patch(
                "app.services.resume_analysis_service.analyze_resume_with_gemini",
                return_value=_mock_analysis_ai_result(91),
            ) as mock_gemini_2,
        ):
            updated = self.client.post(
                f"/api/resumes/{self.resume.id}/analyze",
                json={"target_role": "Senior Python Developer"},
                headers=self.owner_headers,
            )
            self.assertEqual(updated.status_code, 200)
            self.assertEqual(updated.json()["overall_score"], 91)
            self.assertEqual(updated.json()["target_role"], "Senior Python Developer")
            self.assertEqual(mock_gemini_2.call_count, 1)

        with self.TestingSessionLocal() as db:
            count = (
                db.query(ResumeAnalysisCache)
                .filter(ResumeAnalysisCache.resume_id == self.resume.id)
                .count()
            )
            self.assertEqual(count, 1)

    def test_job_match_cached_by_role_and_description(self) -> None:
        jd_a = "Looking for a Backend Python Developer experienced with FastAPI and PostgreSQL."
        jd_b = "Looking for a Backend Python Developer experienced with FastAPI, Docker, and Kubernetes."

        with (
            patch(
                "app.services.resume_analysis_service.get_resume_extracted_text",
                return_value=self.fake_text,
            ),
            patch(
                "app.services.resume_analysis_service.analyze_resume_with_gemini",
                return_value=_mock_analysis_ai_result(85),
            ) as mock_analyze,
            patch(
                "app.services.resume_analysis_service.match_job_role_with_gemini",
                side_effect=[
                    _mock_job_match_ai_result(82),
                    _mock_job_match_ai_result(75),
                    _mock_job_match_ai_result(60),
                ],
            ) as mock_match,
        ):
            # 1. Initial match for role A + jd_a
            res_1 = self.client.post(
                f"/api/resumes/{self.resume.id}/match",
                json={"target_role": "Backend Python Developer", "job_description": jd_a},
                headers=self.owner_headers,
            )
            self.assertEqual(res_1.status_code, 200)
            self.assertEqual(res_1.json()["match_score"], 82)
            self.assertEqual(mock_analyze.call_count, 1)
            self.assertEqual(mock_match.call_count, 1)

            # 2. Repeat same role + jd_a -> cached, zero new Gemini calls
            res_1_cached = self.client.post(
                f"/api/resumes/{self.resume.id}/match",
                json={"target_role": "  backend python developer ", "job_description": jd_a},
                headers=self.owner_headers,
            )
            self.assertEqual(res_1_cached.status_code, 200)
            self.assertEqual(res_1_cached.json(), res_1.json())
            self.assertEqual(mock_analyze.call_count, 1)
            self.assertEqual(mock_match.call_count, 1)

            # 3. Same role, different job_description -> separate cache entry
            res_2 = self.client.post(
                f"/api/resumes/{self.resume.id}/match",
                json={"target_role": "Backend Python Developer", "job_description": jd_b},
                headers=self.owner_headers,
            )
            self.assertEqual(res_2.status_code, 200)
            self.assertEqual(res_2.json()["match_score"], 75)
            self.assertEqual(mock_match.call_count, 2)

            # 4. Different target_role, no job_description -> separate cache entry
            res_3 = self.client.post(
                f"/api/resumes/{self.resume.id}/match",
                json={"target_role": "Data Engineer"},
                headers=self.owner_headers,
            )
            self.assertEqual(res_3.status_code, 200)
            self.assertEqual(res_3.json()["match_score"], 60)
            self.assertEqual(mock_match.call_count, 3)

        # Verify no duplicate rows and all 3 distinct keys are stored
        with self.TestingSessionLocal() as db:
            count = (
                db.query(ResumeJobMatchCache)
                .filter(ResumeJobMatchCache.resume_id == self.resume.id)
                .count()
            )
            self.assertEqual(count, 3)

        # GET retrieves each cached match accurately
        get_1 = self.client.get(
            f"/api/resumes/{self.resume.id}/match",
            params={"target_role": "Backend Python Developer", "job_description": jd_a},
            headers=self.owner_headers,
        )
        self.assertEqual(get_1.status_code, 200)
        self.assertEqual(get_1.json()["match_score"], 82)

        get_3 = self.client.get(
            f"/api/resumes/{self.resume.id}/match",
            params={"target_role": "Data Engineer"},
            headers=self.owner_headers,
        )
        self.assertEqual(get_3.status_code, 200)
        self.assertEqual(get_3.json()["match_score"], 60)

    def test_missing_cached_results_return_404(self) -> None:
        analysis_resp = self.client.get(
            f"/api/resumes/{self.resume.id}/analysis",
            headers=self.owner_headers,
        )
        self.assertEqual(analysis_resp.status_code, 404)

        match_resp = self.client.get(
            f"/api/resumes/{self.resume.id}/match",
            params={"target_role": "Backend Python Developer"},
            headers=self.owner_headers,
        )
        self.assertEqual(match_resp.status_code, 404)

    def test_unauthorized_access_returns_401(self) -> None:
        self.assertEqual(
            self.client.get(f"/api/resumes/{self.resume.id}/analysis").status_code,
            401,
        )
        self.assertEqual(
            self.client.get(
                f"/api/resumes/{self.resume.id}/match",
                params={"target_role": "Backend Python Developer"},
            ).status_code,
            401,
        )

    def test_cross_user_access_returns_403(self) -> None:
        self.assertEqual(
            self.client.get(
                f"/api/resumes/{self.resume.id}/analysis",
                headers=self.other_headers,
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.get(
                f"/api/resumes/{self.resume.id}/match",
                params={"target_role": "Backend Python Developer"},
                headers=self.other_headers,
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.post(
                f"/api/resumes/{self.resume.id}/analyze",
                headers=self.other_headers,
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.post(
                f"/api/resumes/{self.resume.id}/match",
                json={"target_role": "Backend Python Developer"},
                headers=self.other_headers,
            ).status_code,
            403,
        )


if __name__ == "__main__":
    unittest.main()
