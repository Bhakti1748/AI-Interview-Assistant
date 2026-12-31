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
from app.models.audio import AudioRecording
from app.models.interview import Interview
from app.models.question import Question
from app.models.resume import Resume
from app.models.user import User
from app.schemas.audio import AudioTranscriptionResponse, TranscriptionStatus
from app.schemas.question import (
    ExperienceLevel,
    GeneratedQuestionItem,
    PersonalizedQuestionGenerateResponse,
    PersonalizedQuestionItem,
    QuestionGenerateResponse,
)
from app.schemas.resume import (
    CandidateSkillProfile,
    CategorizedTechnicalSkills,
    ResumeAnalysisFeedback,
    ResumeAnalysisResponse,
    ResumeExtractedData,
    ResumeSectionScores,
)


def _fake_analysis_response(resume_id: int) -> ResumeAnalysisResponse:
    return ResumeAnalysisResponse(
        id=resume_id,
        filename="resume.pdf",
        uploaded_at=datetime(2026, 12, 28, 8, 0, 0, tzinfo=timezone.utc),
        target_role="Backend Python Developer",
        overall_score=84,
        section_scores=ResumeSectionScores(
            skills=85,
            experience=82,
            projects=86,
            education=80,
            clarity_and_completeness=85,
        ),
        extracted_data=ResumeExtractedData(candidate_name="Alice"),
        skill_profile=CandidateSkillProfile(
            technical_skills=CategorizedTechnicalSkills(
                programming_languages=["Python"],
                frameworks_and_libraries=["FastAPI"],
                databases=["PostgreSQL"],
            ),
            soft_skills=["Communication"],
            experience_summary="Built FastAPI APIs.",
            project_summary="Built Interview Prep backend.",
            evidence_backed_skills=["Python", "FastAPI"],
            skills_without_evidence=[],
            skill_proficiencies=[],
            strongest_technical_areas=["Backend APIs"],
            skills_requiring_improvement=["Docker"],
        ),
        feedback=ResumeAnalysisFeedback(),
    )


class TestBackwardCompatibleAPIConsistency(unittest.TestCase):
    """Tests for Step 8.5 metadata persistence and additive response fields."""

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
                filename="alice.pdf",
                file_path="uploads/resumes/1/alice.pdf",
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

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_standard_question_generation_persists_expected_topics_and_returns_question_text(
        self,
    ) -> None:
        mock_output = QuestionGenerateResponse(
            questions=[
                GeneratedQuestionItem(
                    question="How does FastAPI handle dependency injection?",
                    category="FastAPI",
                    difficulty="Medium",
                    expected_topics=["Depends", "Yield dependencies", "Sub-dependencies"],
                )
            ]
        )

        with patch(
            "app.services.question_service.generate_questions_with_gemini",
            return_value=mock_output,
        ):
            gen_resp = self.client.post(
                "/api/questions/generate",
                json={
                    "interview_type": "Technical",
                    "job_role": "Backend Python Developer",
                    "experience_level": "Intermediate",
                    "skills": ["Python", "FastAPI"],
                    "difficulty": "Medium",
                    "number_of_questions": 1,
                },
                headers=self.owner_headers,
            )

        self.assertEqual(gen_resp.status_code, 201)
        gen_data = gen_resp.json()
        item = gen_data["questions"][0]
        self.assertEqual(item["question"], "How does FastAPI handle dependency injection?")
        self.assertEqual(item["question_text"], item["question"])
        self.assertEqual(
            item["expected_topics"],
            ["Depends", "Yield dependencies", "Sub-dependencies"],
        )

        # Reload questions from DB via GET /api/interviews/{interview_id}/questions
        reload_resp = self.client.get(
            f"/api/interviews/{gen_data['interview_id']}/questions",
            headers=self.owner_headers,
        )
        self.assertEqual(reload_resp.status_code, 200)
        reloaded = reload_resp.json()["questions"][0]
        self.assertEqual(
            reloaded["question_text"],
            "How does FastAPI handle dependency injection?",
        )
        self.assertEqual(
            reloaded["expected_topics"],
            ["Depends", "Yield dependencies", "Sub-dependencies"],
        )
        self.assertIsNone(reloaded["resume_context"])

    def test_personalized_question_generation_persists_metadata_and_reloads(
        self,
    ) -> None:
        mock_personalized = PersonalizedQuestionGenerateResponse(
            inferred_experience_level=ExperienceLevel.INTERMEDIATE,
            questions=[
                PersonalizedQuestionItem(
                    question="In your Interview Prep project, how did you index PostgreSQL?",
                    category="Databases",
                    difficulty="Medium",
                    expected_topics=["B-tree index", "Foreign key index", "EXPLAIN ANALYZE"],
                    resume_context="Project: Interview Prep backend using PostgreSQL",
                )
            ],
        )

        with (
            patch(
                "app.services.question_service.analyze_user_resume",
                return_value=_fake_analysis_response(self.resume.id),
            ),
            patch(
                "app.services.question_service.generate_personalized_questions_with_gemini",
                return_value=mock_personalized,
            ),
        ):
            gen_resp = self.client.post(
                "/api/questions/generate-from-resume",
                json={
                    "resume_id": self.resume.id,
                    "target_role": "Backend Python Developer",
                    "interview_type": "Technical",
                    "difficulty": "Medium",
                    "number_of_questions": 1,
                },
                headers=self.owner_headers,
            )

        self.assertEqual(gen_resp.status_code, 201)
        gen_data = gen_resp.json()
        item = gen_data["questions"][0]
        self.assertEqual(
            item["question"],
            "In your Interview Prep project, how did you index PostgreSQL?",
        )
        self.assertEqual(item["question_text"], item["question"])
        self.assertEqual(
            item["resume_context"],
            "Project: Interview Prep backend using PostgreSQL",
        )

        reload_resp = self.client.get(
            f"/api/interviews/{gen_data['interview_id']}/questions",
            headers=self.owner_headers,
        )
        self.assertEqual(reload_resp.status_code, 200)
        reloaded = reload_resp.json()["questions"][0]
        self.assertEqual(
            reloaded["expected_topics"],
            ["B-tree index", "Foreign key index", "EXPLAIN ANALYZE"],
        )
        self.assertEqual(
            reloaded["resume_context"],
            "Project: Interview Prep backend using PostgreSQL",
        )

    def test_malformed_expected_topics_json_safely_defaults_to_empty_list(self) -> None:
        with self.TestingSessionLocal() as db:
            interview = Interview(
                user_id=self.owner.id,
                interview_type="Technical",
                job_role="Backend Developer",
                experience_level="Intermediate",
                status="pending",
            )
            db.add(interview)
            db.flush()
            q = Question(
                interview_id=interview.id,
                question_text="Legacy question with invalid JSON.",
                category="General",
                difficulty="Easy",
                expected_topics_json="{not-valid-json",
                resume_context=None,
            )
            db.add(q)
            db.commit()
            interview_id = interview.id

        resp = self.client.get(
            f"/api/interviews/{interview_id}/questions",
            headers=self.owner_headers,
        )
        self.assertEqual(resp.status_code, 200)
        reloaded = resp.json()["questions"][0]
        self.assertEqual(reloaded["expected_topics"], [])
        self.assertIsNone(reloaded["resume_context"])

    def test_interview_and_audio_responses_include_backward_compatible_id(self) -> None:
        start_resp = self.client.post(
            "/api/interviews/start",
            json={
                "interview_type": "Technical",
                "job_role": "Backend Python Developer",
                "experience_level": "Intermediate",
            },
            headers=self.owner_headers,
        )
        self.assertEqual(start_resp.status_code, 201)
        start_data = start_resp.json()
        self.assertEqual(start_data["id"], start_data["interview_id"])

        list_resp = self.client.get("/api/interviews", headers=self.owner_headers)
        self.assertEqual(list_resp.status_code, 200)
        list_item = list_resp.json()["items"][0]
        self.assertEqual(list_item["id"], list_item["interview_id"])

        with self.TestingSessionLocal() as db:
            q = Question(
                interview_id=start_data["interview_id"],
                question_text="Explain REST.",
                category="API",
                difficulty="Easy",
            )
            db.add(q)
            db.flush()
            recording = AudioRecording(
                user_id=self.owner.id,
                interview_id=start_data["interview_id"],
                question_id=q.id,
                filename="test.wav",
                audio_format="wav",
                file_size_bytes=512,
                file_path="uploads/audio/1/test.wav",
                transcription_status="completed",
                transcribed_text="REST uses HTTP methods.",
                detected_language="en",
            )
            db.add(recording)
            db.commit()
            db.refresh(recording)
            audio_id = recording.id

        audio_detail = self.client.get(
            f"/api/audio/{audio_id}",
            headers=self.owner_headers,
        )
        self.assertEqual(audio_detail.status_code, 200)
        audio_data = audio_detail.json()
        self.assertEqual(audio_data["audio_id"], audio_id)
        self.assertEqual(audio_data["id"], audio_id)

        audio_list = self.client.get(
            f"/api/audio/interview/{start_data['interview_id']}",
            headers=self.owner_headers,
        )
        self.assertEqual(audio_list.status_code, 200)
        list_audio_item = audio_list.json()["recordings"][0]
        self.assertEqual(list_audio_item["audio_id"], audio_id)
        self.assertEqual(list_audio_item["id"], audio_id)

        # Verify AudioTranscriptionResponse also serializes both audio_id and id
        transcription_payload = AudioTranscriptionResponse(
            audio_id=audio_id,
            interview_id=start_data["interview_id"],
            question_id=q.id,
            filename="test.wav",
            format="wav",
            transcribed_text="REST uses HTTP methods.",
            detected_language="en",
            transcription_status=TranscriptionStatus.COMPLETED,
            cached=True,
        ).model_dump()
        self.assertEqual(transcription_payload["audio_id"], audio_id)
        self.assertEqual(transcription_payload["id"], audio_id)

    def test_ownership_protection_for_interview_questions_and_generation(self) -> None:
        with self.TestingSessionLocal() as db:
            interview = Interview(
                user_id=self.owner.id,
                interview_type="HR",
                job_role="Backend Developer",
                experience_level="Beginner",
                status="pending",
            )
            db.add(interview)
            db.commit()
            db.refresh(interview)
            interview_id = interview.id

        # Unauthenticated
        self.assertEqual(
            self.client.get(f"/api/interviews/{interview_id}/questions").status_code,
            401,
        )
        # Cross-user GET
        self.assertEqual(
            self.client.get(
                f"/api/interviews/{interview_id}/questions",
                headers=self.other_headers,
            ).status_code,
            403,
        )
        # Cross-user POST attaching to another user's interview_id
        self.assertEqual(
            self.client.post(
                "/api/questions/generate",
                json={
                    "interview_id": interview_id,
                    "interview_type": "Technical",
                    "job_role": "Backend Python Developer",
                    "experience_level": "Intermediate",
                    "skills": ["Python"],
                    "difficulty": "Easy",
                    "number_of_questions": 1,
                },
                headers=self.other_headers,
            ).status_code,
            403,
        )


if __name__ == "__main__":
    unittest.main()
