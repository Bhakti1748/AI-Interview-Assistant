from pydantic import BaseModel


class QuestionTTSResponse(BaseModel):
    """Metadata response for generated or cached question TTS audio."""

    question_id: int
    interview_id: int
    audio_format: str = "wav"
    file_size: int
    voice: str
    cached: bool
    audio_url: str
