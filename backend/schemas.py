"""Pydantic request and response models for the FastAPI endpoints."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Returned by GET /health so the UI can verify the backend and provider status."""

    status: str = Field(..., examples=["ok"])
    whisper_model: str = Field(..., examples=["base"])
    whisper_device: str = Field(..., examples=["cpu"])
    llm_provider: str = Field(..., examples=["groq"])
    llm_model: str = Field(..., examples=["qwen/qwen3.8-27b"])
    llm_configured: bool = Field(..., description="Whether the active LLM provider is ready to call.")
    max_audio_size_mb: int = Field(..., examples=[25])


class TranscribeResponse(BaseModel):
    """Returned by POST /api/meetings/transcribe after local Whisper transcription."""

    meeting_id: str = Field(..., description="Unique ID assigned to this meeting session.")
    filename: str = Field(..., description="Sanitized original uploaded filename.")
    language: str = Field(..., description="Language requested for transcription.")
    detected_language: str = Field(..., description="Language detected by Whisper.")
    duration_seconds: float = Field(..., description="Audio duration in seconds.")
    transcript: str = Field(..., description="Transcribed meeting text.")


class AnalyzeRequest(BaseModel):
    """Sent to POST /api/meetings/analyze to generate meeting notes from a transcript."""

    meeting_id: str | None = Field(default=None, description="Optional meeting ID from transcription.")
    transcript: str = Field(..., min_length=1, description="Meeting transcript text to analyze.")


class ActionItem(BaseModel):
    """Single structured action item extracted from the meeting."""

    task: str = Field(..., description="Actionable task description.")
    owner: str = Field(default="Not specified", description="Person responsible, or 'Not specified'.")
    deadline: str = Field(default="Not specified", description="Due date/timeframe, or 'Not specified'.")


class AnalyzeResponse(BaseModel):
    """Returned by POST /api/meetings/analyze with structured meeting insights."""

    meeting_id: str = Field(..., description="Meeting ID associated with this analysis.")
    title: str = Field(..., description="Short meeting title.")
    summary: str = Field(..., description="Concise bullet-point meeting summary.")
    action_items: list[ActionItem] = Field(default_factory=list)
    key_decisions: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    chunk_count: int = Field(..., description="Number of transcript chunks processed.")


class IndexMeetingRequest(BaseModel):
    """Sent to POST /api/meetings/index to store transcript chunks for one meeting."""

    meeting_id: str = Field(..., min_length=1, description="Unique meeting ID for collection isolation.")
    transcript: str = Field(..., min_length=1, description="Full transcript to split and embed.")


class IndexMeetingResponse(BaseModel):
    """Returned by POST /api/meetings/index once chunks are embedded and stored."""

    meeting_id: str
    collection_name: str
    chunk_count: int


class AskRequest(BaseModel):
    """Sent to POST /api/meetings/ask to ask a grounded question about one meeting."""

    meeting_id: str = Field(..., min_length=1, description="Target meeting ID.")
    question: str = Field(..., min_length=1, description="User question about the transcript.")
    top_k: int = Field(default=4, ge=1, le=8, description="Number of transcript chunks to retrieve.")


class SourceChunk(BaseModel):
    """Retrieved transcript chunk returned alongside the answer for transparency."""

    chunk_index: int
    text: str
    distance: float


class AskResponse(BaseModel):
    """Returned by POST /api/meetings/ask with the grounded answer and cited chunks."""

    meeting_id: str
    question: str
    answer: str
    sources: list[SourceChunk] = Field(default_factory=list)


class ChatMessageExport(BaseModel):
    """Single chat message included when exporting meeting Q&A history."""

    role: str = Field(..., description="'user' or 'assistant'.")
    content: str = Field(..., description="Message text.")


class ExportTxtRequest(BaseModel):
    """Sent to POST /api/meetings/export/txt to generate a plain-text meeting report."""

    meeting_id: str = Field(..., min_length=1, description="Meeting ID for filename & header.")
    transcript: str = Field(..., min_length=1, description="Full meeting transcript.")
    title: str | None = Field(default=None, description="Optional generated meeting title.")
    summary: str | None = Field(default=None, description="Optional meeting summary.")
    action_items: list[ActionItem] = Field(default_factory=list)
    key_decisions: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    qa_history: list[ChatMessageExport] = Field(default_factory=list)
    filename: str | None = Field(default=None)
    language: str | None = Field(default=None)
    duration_seconds: float | None = Field(default=None)
