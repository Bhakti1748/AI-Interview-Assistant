from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, computed_field


class TranscriptionStatus(str, Enum):
    """Supported statuses for audio transcription."""

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"


class AudioUploadResponse(BaseModel):
    """Response payload for an uploaded audio answer without exposing file_path."""

    id: int
    filename: str
    format: str = Field(validation_alias="audio_format")
    file_size: int = Field(validation_alias="file_size_bytes")
    interview_id: int
    question_id: int
    uploaded_at: datetime

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class AudioTranscriptionResponse(BaseModel):
    """Response payload for speech-to-text transcription of an audio recording."""

    audio_id: int
    interview_id: int
    question_id: int
    filename: str
    format: str
    transcribed_text: str
    detected_language: str | None = None
    transcription_status: TranscriptionStatus
    transcribed_at: datetime | None = None
    cached: bool = False

    @computed_field
    @property
    def id(self) -> int:
        """Standardized resource ID matching AudioUploadResponse."""
        return self.audio_id


class AudioRecordingDetailResponse(BaseModel):
    """Response payload for an audio recording without exposing file_path."""

    audio_id: int = Field(validation_alias="id")
    interview_id: int
    question_id: int
    filename: str
    audio_format: str
    file_size_bytes: int
    uploaded_at: datetime
    transcription_status: TranscriptionStatus
    transcribed_text: str | None = None
    detected_language: str | None = None
    transcribed_at: datetime | None = None

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    @computed_field
    @property
    def id(self) -> int:
        """Standardized resource ID matching AudioUploadResponse."""
        return self.audio_id


class InterviewAudioListResponse(BaseModel):
    """Response payload containing all audio recordings for an interview."""

    interview_id: int
    total_recordings: int
    recordings: list[AudioRecordingDetailResponse]
