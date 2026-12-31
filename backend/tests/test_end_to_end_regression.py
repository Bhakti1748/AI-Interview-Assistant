import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

from docx import Document
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.db.database import Base, get_db
from app.main import app
from app.schemas.answer import AnswerEvaluationFeedback, AnswerEvaluationResult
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
    SkillGapBreakdown,
    SkillProficiencyItem,
    SkillProficiencyLevel,
)


def _make_docx_bytes(text: str) -> bytes:
    doc = Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_wav_bytes(sample_count: int = 100) -> bytes:
    data_size = sample_count * 2
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        16000,
        32000,
        2,
        16,
        b"data",
        data_size,
    )
    return header + (b"\x00\x00" * sample_count)


def _mock_eval_result(score: float = 8.5) -> AnswerEvaluationResult:
    return AnswerEvaluationResult(
        score=score,
        feedback=AnswerEvaluationFeedback(
            strengths=["Clear explanation of core concepts."],
            weaknesses=["Could mention edge cases."],
            missing_key_points=["Connection pooling tradeoffs"],
            suggested_improved_answer="FastAPI uses Depends() for dependency injection and yield for cleanup.",
            overall_feedback="Strong, accurate answer with room for minor depth.",
        ),
    )


def _mock_resume_ai_result() -> ResumeAnalysisAIResult:
    return ResumeAnalysisAIResult(
        extracted_data=ResumeExtractedData(
            candidate_name="Alice Dev",
            email="alice@example.com",
            work_experience=[
                ResumeExperienceItem(
                    role="Backend Engineer",
                    company="Acme",
                    duration="2023-2026",
                    highlights=["Built FastAPI services"],
                )
            ],
            projects=[
                ResumeProjectItem(
                    name="PrepAI",
                    description="Interview prep backend",
                    technologies=["Python", "FastAPI", "PostgreSQL"],
                )
            ],
        ),
        skill_profile=CandidateSkillProfile(
            technical_skills=CategorizedTechnicalSkills(
                programming_languages=["Python"],
                frameworks_and_libraries=["FastAPI"],
                databases=["PostgreSQL"],
            ),
            soft_skills=["Communication"],
            experience_summary="3 years backend engineering.",
            project_summary="Built PrepAI.",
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
            skills_requiring_improvement=["Docker"],
        ),
        overall_score=86,
        section_scores=ResumeSectionScores(
            skills=86,
            experience=85,
            projects=88,
            education=80,
            clarity_and_completeness=87,
        ),
        feedback=ResumeAnalysisFeedback(
            strengths=["Solid Python/FastAPI stack"],
            weaknesses=["Missing containerization"],
            missing_information=[],
            improvement_suggestions=["Add Docker"],
        ),
    )


def _mock_job_match_ai_result() -> JobMatchAIResult:
    return JobMatchAIResult(
        match_score=80,
        match_summary="Good match for Backend Python Developer.",
        skill_gap=SkillGapBreakdown(
            matching_skills=["Python", "FastAPI"],
            partially_matching_skills=[],
            missing_skills=["Docker"],
        ),
        relevant_projects=[
            RelevantProjectMatch(
                name="PrepAI",
                relevance_reason="Built with FastAPI.",
                matched_technologies=["FastAPI"],
            )
        ],
        relevant_work_experience=[
            RelevantExperienceMatch(
                role="Backend Engineer",
                company="Acme",
                relevance_reason="FastAPI production experience.",
            )
        ],
        improvement_suggestions=["Learn Docker."],
        learning_recommendations=[
            LearningRecommendationItem(
                skill="Docker",
                priority=LearningPriority.MEDIUM,
                recommended_action="Containerize a FastAPI app.",
            )
        ],
    )


class TestBackendEndToEndRegression(unittest.TestCase):
    """End-to-end integration and regression suite across auth, interview, resume, and voice."""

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

        self._temp_dir = tempfile.TemporaryDirectory()
        self._orig_resume_dir = settings.RESUME_UPLOAD_DIR
        self._orig_audio_dir = settings.AUDIO_UPLOAD_DIR
        self._orig_tts_dir = settings.TTS_AUDIO_DIR
        settings.RESUME_UPLOAD_DIR = str(Path(self._temp_dir.name) / "resumes")
        settings.AUDIO_UPLOAD_DIR = str(Path(self._temp_dir.name) / "audio")
        settings.TTS_AUDIO_DIR = str(Path(self._temp_dir.name) / "tts")

        def override_get_db():
            db = self.TestingSessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()
        settings.RESUME_UPLOAD_DIR = self._orig_resume_dir
        settings.AUDIO_UPLOAD_DIR = self._orig_audio_dir
        settings.TTS_AUDIO_DIR = self._orig_tts_dir
        self._temp_dir.cleanup()

    def _register_and_login(self, name: str, email: str, password: str) -> dict[str, str]:
        reg = self.client.post(
            "/api/auth/register",
            json={"name": name, "email": email, "password": password},
        )
        self.assertEqual(reg.status_code, 201)
        login = self.client.post(
            "/api/auth/login",
            json={"email": email, "password": password},
        )
        self.assertEqual(login.status_code, 200)
        token = login.json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    def test_auth_workflow_and_validation(self) -> None:
        # Invalid short password -> 422
        bad_reg = self.client.post(
            "/api/auth/register",
            json={"name": "Bad", "email": "bad@example.com", "password": "short"},
        )
        self.assertEqual(bad_reg.status_code, 422)

        headers = self._register_and_login("Alice", "alice@example.com", "Password123!")

        # Duplicate email -> 409
        dup = self.client.post(
            "/api/auth/register",
            json={"name": "Alice2", "email": "alice@example.com", "password": "Password123!"},
        )
        self.assertEqual(dup.status_code, 409)

        # Wrong password -> 401
        bad_login = self.client.post(
            "/api/auth/login",
            json={"email": "alice@example.com", "password": "WrongPassword!"},
        )
        self.assertEqual(bad_login.status_code, 401)

        # Protected profile
        self.assertEqual(self.client.get("/api/auth/profile").status_code, 401)
        prof = self.client.get("/api/auth/profile", headers=headers)
        self.assertEqual(prof.status_code, 200)
        self.assertEqual(prof.json()["email"], "alice@example.com")

    def test_full_interview_text_and_analytics_workflow(self) -> None:
        alice_headers = self._register_and_login("Alice", "alice@example.com", "Password123!")
        bob_headers = self._register_and_login("Bob", "bob@example.com", "Password123!")

        # 1. Start interview
        start = self.client.post(
            "/api/interviews/start",
            json={
                "interview_type": "Technical",
                "job_role": "Backend Python Developer",
                "experience_level": "Intermediate",
            },
            headers=alice_headers,
        )
        self.assertEqual(start.status_code, 201)
        interview_id = start.json()["interview_id"]
        self.assertEqual(start.json()["id"], interview_id)

        # 2. Generate question attached to interview
        mock_q = QuestionGenerateResponse(
            questions=[
                GeneratedQuestionItem(
                    question="Explain FastAPI dependency injection.",
                    category="FastAPI",
                    difficulty="Medium",
                    expected_topics=["Depends", "Yield cleanup"],
                )
            ]
        )
        with patch(
            "app.services.question_service.generate_questions_with_gemini",
            return_value=mock_q,
        ):
            gen = self.client.post(
                "/api/questions/generate",
                json={
                    "interview_id": interview_id,
                    "interview_type": "Technical",
                    "job_role": "Backend Python Developer",
                    "experience_level": "Intermediate",
                    "skills": ["Python", "FastAPI"],
                    "difficulty": "Medium",
                    "number_of_questions": 1,
                },
                headers=alice_headers,
            )
        self.assertEqual(gen.status_code, 201)
        question_id = gen.json()["questions"][0]["id"]

        # 3. Retrieve questions
        qs = self.client.get(
            f"/api/interviews/{interview_id}/questions",
            headers=alice_headers,
        )
        self.assertEqual(qs.status_code, 200)
        self.assertEqual(qs.json()["questions"][0]["expected_topics"], ["Depends", "Yield cleanup"])

        # 4. Submit text answer
        with patch(
            "app.services.answer_service.evaluate_interview_answer",
            return_value=_mock_eval_result(8.5),
        ):
            ans = self.client.post(
                "/api/answers/submit",
                json={
                    "interview_id": interview_id,
                    "question_id": question_id,
                    "answer_text": "FastAPI uses Depends() to inject dependencies cleanly.",
                },
                headers=alice_headers,
            )
        self.assertEqual(ans.status_code, 201)
        answer_id = ans.json()["id"]
        self.assertEqual(ans.json()["score"], 8.5)

        # 5. Retrieve answers
        ans_list = self.client.get(
            f"/api/answers/interview/{interview_id}",
            headers=alice_headers,
        )
        self.assertEqual(ans_list.status_code, 200)
        self.assertEqual(ans_list.json()["total_answers"], 1)

        ans_single = self.client.get(
            f"/api/answers/{answer_id}",
            headers=alice_headers,
        )
        self.assertEqual(ans_single.status_code, 200)

        # 6. Complete interview
        comp = self.client.patch(
            f"/api/interviews/{interview_id}/status",
            json={"status": "completed"},
            headers=alice_headers,
        )
        self.assertEqual(comp.status_code, 200)
        self.assertEqual(comp.json()["status"], "completed")

        # 7. Analytics
        iv_analytics = self.client.get(
            f"/api/analytics/interview/{interview_id}",
            headers=alice_headers,
        )
        self.assertEqual(iv_analytics.status_code, 200)
        self.assertEqual(iv_analytics.json()["average_score"], 8.5)
        self.assertEqual(iv_analytics.json()["total_answered_questions"], 1)

        overview = self.client.get("/api/analytics/overview", headers=alice_headers)
        self.assertEqual(overview.status_code, 200)
        self.assertEqual(overview.json()["total_completed_interviews"], 1)

        # 8. Cross-user isolation
        self.assertEqual(
            self.client.get(f"/api/answers/{answer_id}", headers=bob_headers).status_code,
            403,
        )
        self.assertEqual(
            self.client.get(
                f"/api/analytics/interview/{interview_id}",
                headers=bob_headers,
            ).status_code,
            403,
        )

    def test_full_resume_and_voice_workflows(self) -> None:
        alice_headers = self._register_and_login("Alice", "alice@example.com", "Password123!")
        bob_headers = self._register_and_login("Bob", "bob@example.com", "Password123!")

        # 1. Invalid resume format -> 400
        bad_upload = self.client.post(
            "/api/resumes/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            headers=alice_headers,
        )
        self.assertEqual(bad_upload.status_code, 400)

        # 2. Valid DOCX resume upload
        docx_bytes = _make_docx_bytes(
            "Alice Dev - Backend Engineer with Python, FastAPI, PostgreSQL experience."
        )
        up = self.client.post(
            "/api/resumes/upload",
            files={
                "file": (
                    "resume.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
            headers=alice_headers,
        )
        self.assertEqual(up.status_code, 201)
        up_data = up.json()
        resume_id = up_data["id"]
        self.assertNotIn("file_path", up_data)

        # 3. Resume list, text, analyze, match, personalized question generation
        self.assertEqual(
            self.client.get("/api/resumes", headers=alice_headers).json()["total_resumes"],
            1,
        )
        self.assertIn(
            "FastAPI",
            self.client.get(f"/api/resumes/{resume_id}/text", headers=alice_headers).json()["extracted_text"],
        )

        with (
            patch(
                "app.services.resume_analysis_service.analyze_resume_with_gemini",
                return_value=_mock_resume_ai_result(),
            ),
            patch(
                "app.services.resume_analysis_service.match_job_role_with_gemini",
                return_value=_mock_job_match_ai_result(),
            ),
            patch(
                "app.services.question_service.generate_personalized_questions_with_gemini",
                return_value=PersonalizedQuestionGenerateResponse(
                    inferred_experience_level=ExperienceLevel.INTERMEDIATE,
                    questions=[
                        PersonalizedQuestionItem(
                            question="Tell me about PrepAI.",
                            category="Projects",
                            difficulty="Medium",
                            expected_topics=["FastAPI", "PostgreSQL"],
                            resume_context="Project: PrepAI",
                        )
                    ],
                ),
            ),
        ):
            self.assertEqual(
                self.client.post(
                    f"/api/resumes/{resume_id}/analyze",
                    headers=alice_headers,
                ).status_code,
                200,
            )
            self.assertEqual(
                self.client.post(
                    f"/api/resumes/{resume_id}/match",
                    json={"target_role": "Backend Python Developer"},
                    headers=alice_headers,
                ).status_code,
                200,
            )
            p_gen = self.client.post(
                "/api/questions/generate-from-resume",
                json={
                    "resume_id": resume_id,
                    "target_role": "Backend Python Developer",
                    "interview_type": "Technical",
                    "difficulty": "Medium",
                    "number_of_questions": 1,
                },
                headers=alice_headers,
            )
            self.assertEqual(p_gen.status_code, 201)
            interview_id = p_gen.json()["interview_id"]
            question_id = p_gen.json()["questions"][0]["id"]

        # 4. Question TTS generation & audio streaming (mocked Piper)
        def fake_synth(text: str, output_path: Path) -> None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(_make_wav_bytes(100))

        with patch("app.services.tts_service._synthesize_wav_file", side_effect=fake_synth):
            tts_meta = self.client.post(
                f"/api/questions/{question_id}/tts",
                headers=alice_headers,
            )
            self.assertEqual(tts_meta.status_code, 200)
            self.assertEqual(tts_meta.json()["audio_format"], "wav")

            tts_stream = self.client.get(
                f"/api/questions/{question_id}/audio",
                headers=alice_headers,
            )
            self.assertEqual(tts_stream.status_code, 200)
            self.assertEqual(tts_stream.headers["content-type"], "audio/wav")

            # Cross-user TTS forbidden
            self.assertEqual(
                self.client.post(
                    f"/api/questions/{question_id}/tts",
                    headers=bob_headers,
                ).status_code,
                403,
            )

        # 5. Audio upload, Whisper transcription, Gemini evaluation, and retrieval
        bad_audio = self.client.post(
            "/api/audio/upload",
            data={"interview_id": str(interview_id), "question_id": str(question_id)},
            files={"file": ("bad.txt", b"not audio", "text/plain")},
            headers=alice_headers,
        )
        self.assertEqual(bad_audio.status_code, 400)

        audio_up = self.client.post(
            "/api/audio/upload",
            data={"interview_id": str(interview_id), "question_id": str(question_id)},
            files={"file": ("answer.wav", _make_wav_bytes(), "audio/wav")},
            headers=alice_headers,
        )
        self.assertEqual(audio_up.status_code, 201)
        audio_id = audio_up.json()["id"]
        self.assertNotIn("file_path", audio_up.json())

        with patch(
            "app.services.transcription_service._run_whisper_transcription",
            return_value=("PrepAI uses FastAPI and PostgreSQL.", "en"),
        ):
            trans = self.client.post(
                f"/api/audio/{audio_id}/transcribe",
                headers=alice_headers,
            )
        self.assertEqual(trans.status_code, 200)
        self.assertEqual(trans.json()["id"], audio_id)
        self.assertEqual(trans.json()["audio_id"], audio_id)
        self.assertEqual(trans.json()["transcription_status"], "completed")

        with patch(
            "app.services.answer_service.evaluate_interview_answer",
            return_value=_mock_eval_result(9.0),
        ) as mock_voice_eval:
            ev1 = self.client.post(
                f"/api/audio/{audio_id}/evaluate",
                headers=alice_headers,
            )
            self.assertEqual(ev1.status_code, 200)
            self.assertFalse(ev1.json()["cached"])
            self.assertEqual(ev1.json()["score"], 9.0)

            # Repeat evaluation returns cached Answer without calling Gemini again
            ev2 = self.client.post(
                f"/api/audio/{audio_id}/evaluate",
                headers=alice_headers,
            )
            self.assertEqual(ev2.status_code, 200)
            self.assertTrue(ev2.json()["cached"])
            self.assertEqual(mock_voice_eval.call_count, 1)

        # Audio retrieval endpoints
        audio_detail = self.client.get(f"/api/audio/{audio_id}", headers=alice_headers)
        self.assertEqual(audio_detail.status_code, 200)
        self.assertEqual(audio_detail.json()["id"], audio_id)
        self.assertNotIn("file_path", audio_detail.json())


if __name__ == "__main__":
    unittest.main()
