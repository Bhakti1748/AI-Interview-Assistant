from datetime import datetime, timezone
from pathlib import Path
import sys
import unittest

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
from app.models.user import User


class TestAudioRetrievalAPIs(unittest.TestCase):
    """Tests for GET /api/audio/interview/{interview_id} and GET /api/audio/{audio_id}."""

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

            self.interview = Interview(
                user_id=self.owner.id,
                interview_type="Technical",
                job_role="Backend Engineer",
                experience_level="Intermediate",
                status="in_progress",
            )
            self.empty_interview = Interview(
                user_id=self.owner.id,
                interview_type="HR",
                job_role="Backend Engineer",
                experience_level="Beginner",
                status="pending",
            )
            self.other_interview = Interview(
                user_id=self.other_user.id,
                interview_type="DSA",
                job_role="Software Engineer",
                experience_level="Advanced",
                status="pending",
            )
            db.add_all([self.interview, self.empty_interview, self.other_interview])
            db.commit()
            db.refresh(self.interview)
            db.refresh(self.empty_interview)
            db.refresh(self.other_interview)

            self.question_1 = Question(
                interview_id=self.interview.id,
                question_text="Explain database indexing.",
                category="Databases",
                difficulty="Medium",
            )
            self.question_2 = Question(
                interview_id=self.interview.id,
                question_text="What is dependency injection?",
                category="Architecture",
                difficulty="Easy",
            )
            self.other_question = Question(
                interview_id=self.other_interview.id,
                question_text="Explain quicksort.",
                category="Algorithms",
                difficulty="Medium",
            )
            db.add_all([self.question_1, self.question_2, self.other_question])
            db.commit()
            db.refresh(self.question_1)
            db.refresh(self.question_2)
            db.refresh(self.other_question)

            transcribed_at = datetime(2026, 12, 28, 8, 0, 0, tzinfo=timezone.utc)
            self.audio_1 = AudioRecording(
                user_id=self.owner.id,
                interview_id=self.interview.id,
                question_id=self.question_1.id,
                filename="answer1.wav",
                audio_format="wav",
                file_size_bytes=2048,
                file_path="uploads/audio/1/private_answer1.wav",
                transcription_status="completed",
                transcribed_text="Indexes speed up read queries using B-trees.",
                detected_language="en",
                transcribed_at=transcribed_at,
            )
            self.audio_2 = AudioRecording(
                user_id=self.owner.id,
                interview_id=self.interview.id,
                question_id=self.question_2.id,
                filename="answer2.mp3",
                audio_format="mp3",
                file_size_bytes=4096,
                file_path="uploads/audio/1/private_answer2.mp3",
                transcription_status="pending",
                transcribed_text=None,
                detected_language=None,
                transcribed_at=None,
            )
            self.other_audio = AudioRecording(
                user_id=self.other_user.id,
                interview_id=self.other_interview.id,
                question_id=self.other_question.id,
                filename="other.wav",
                audio_format="wav",
                file_size_bytes=1024,
                file_path="uploads/audio/2/private_other.wav",
                transcription_status="pending",
            )
            db.add_all([self.audio_1, self.audio_2, self.other_audio])
            db.commit()
            db.refresh(self.audio_1)
            db.refresh(self.audio_2)
            db.refresh(self.other_audio)

        self.owner_headers = {
            "Authorization": f"Bearer {create_access_token(str(self.owner.id))}"
        }
        self.other_headers = {
            "Authorization": f"Bearer {create_access_token(str(self.other_user.id))}"
        }

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_get_interview_audio_recordings_success(self) -> None:
        response = self.client.get(
            f"/api/audio/interview/{self.interview.id}",
            headers=self.owner_headers,
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data["interview_id"], self.interview.id)
        self.assertEqual(data["total_recordings"], 2)
        self.assertEqual(len(data["recordings"]), 2)

        first = data["recordings"][0]
        self.assertEqual(first["audio_id"], self.audio_1.id)
        self.assertEqual(first["question_id"], self.question_1.id)
        self.assertEqual(first["audio_format"], "wav")
        self.assertEqual(first["file_size_bytes"], 2048)
        self.assertIsNotNone(first["uploaded_at"])
        self.assertEqual(first["transcription_status"], "completed")
        self.assertEqual(
            first["transcribed_text"],
            "Indexes speed up read queries using B-trees.",
        )
        self.assertEqual(first["detected_language"], "en")
        self.assertIsNotNone(first["transcribed_at"])
        self.assertNotIn("file_path", first)

        second = data["recordings"][1]
        self.assertEqual(second["audio_id"], self.audio_2.id)
        self.assertEqual(second["transcription_status"], "pending")
        self.assertIsNone(second["transcribed_text"])
        self.assertNotIn("file_path", second)

    def test_get_interview_audio_recordings_empty(self) -> None:
        response = self.client.get(
            f"/api/audio/interview/{self.empty_interview.id}",
            headers=self.owner_headers,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "interview_id": self.empty_interview.id,
                "total_recordings": 0,
                "recordings": [],
            },
        )

    def test_get_interview_audio_recordings_not_found(self) -> None:
        response = self.client.get(
            "/api/audio/interview/999999",
            headers=self.owner_headers,
        )
        self.assertEqual(response.status_code, 404)

    def test_get_interview_audio_recordings_unauthorized(self) -> None:
        response = self.client.get(f"/api/audio/interview/{self.interview.id}")
        self.assertEqual(response.status_code, 401)

    def test_get_interview_audio_recordings_cross_user_forbidden(self) -> None:
        response = self.client.get(
            f"/api/audio/interview/{self.interview.id}",
            headers=self.other_headers,
        )
        self.assertEqual(response.status_code, 403)

    def test_get_single_audio_recording_success(self) -> None:
        response = self.client.get(
            f"/api/audio/{self.audio_1.id}",
            headers=self.owner_headers,
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data["audio_id"], self.audio_1.id)
        self.assertEqual(data["interview_id"], self.interview.id)
        self.assertEqual(data["question_id"], self.question_1.id)
        self.assertEqual(data["audio_format"], "wav")
        self.assertEqual(data["file_size_bytes"], 2048)
        self.assertIsNotNone(data["uploaded_at"])
        self.assertEqual(data["transcription_status"], "completed")
        self.assertEqual(
            data["transcribed_text"],
            "Indexes speed up read queries using B-trees.",
        )
        self.assertEqual(data["detected_language"], "en")
        self.assertIsNotNone(data["transcribed_at"])
        self.assertNotIn("file_path", data)

    def test_get_single_audio_recording_not_found(self) -> None:
        response = self.client.get(
            "/api/audio/999999",
            headers=self.owner_headers,
        )
        self.assertEqual(response.status_code, 404)

    def test_get_single_audio_recording_unauthorized(self) -> None:
        response = self.client.get(f"/api/audio/{self.audio_1.id}")
        self.assertEqual(response.status_code, 401)

    def test_get_single_audio_recording_cross_user_forbidden(self) -> None:
        response = self.client.get(
            f"/api/audio/{self.other_audio.id}",
            headers=self.owner_headers,
        )
        self.assertEqual(response.status_code, 403)


if __name__ == "__main__":
    unittest.main()
