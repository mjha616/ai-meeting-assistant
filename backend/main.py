"""FastAPI backend for the AI Meeting Assistant."""

import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from backend.config import (
    CORS_ORIGINS,
    MAX_AUDIO_SIZE_BYTES,
    MAX_AUDIO_SIZE_MB,
    SUPPORTED_LANGUAGES,
    WHISPER_DEVICE,
    WHISPER_MODEL,
    ensure_runtime_dirs,
    validate_config,
)
from backend.pipeline.analyzer import analyze_transcript
from backend.pipeline.audio_utils import cleanup_file, save_temp_audio, validate_audio_upload
from backend.pipeline.exporter import build_export_filename, format_meeting_report_txt
from backend.pipeline.llm_provider import (
    LLMConfigurationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    get_active_llm_info,
)
from backend.pipeline.rag import (
    MeetingNotIndexedError,
    answer_meeting_question,
    index_meeting_transcript,
)
from backend.pipeline.transcriber import transcribe_audio
from backend.schemas import (
    ActionItem,
    AnalyzeRequest,
    AnalyzeResponse,
    AskRequest,
    AskResponse,
    ExportTxtRequest,
    HealthResponse,
    IndexMeetingRequest,
    IndexMeetingResponse,
    SourceChunk,
    TranscribeResponse,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Validate configuration and ensure runtime directories exist on startup."""
    validate_config()
    ensure_runtime_dirs()
    yield


app = FastAPI(
    title="AI Meeting Assistant API",
    description="Backend API for local Whisper transcription, structured notes, isolated RAG Q&A, and TXT export.",
    version="1.0.0",
    lifespan=lifespan,
)

# Only enable CORS if explicit browser origins are configured in .env
if CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Return beginner-friendly validation messages without exposing raw tracebacks."""
    errors = exc.errors()
    first = errors[0] if errors else {}
    field_path = ".".join(str(part) for part in first.get("loc", []) if part != "body")
    msg = first.get("msg", "Invalid request parameters.")
    detail = f"Invalid input for '{field_path}': {msg}" if field_path else msg
    return JSONResponse(status_code=422, content={"detail": detail})


def _handle_llm_error(exc: Exception) -> HTTPException:
    """Translate internal LLM exceptions into clean, beginner-friendly HTTP errors."""
    if isinstance(exc, LLMConfigurationError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, LLMRateLimitError):
        return HTTPException(status_code=429, detail=str(exc))
    if isinstance(exc, LLMTimeoutError):
        return HTTPException(status_code=504, detail=str(exc))
    if isinstance(exc, LLMProviderError):
        return HTTPException(status_code=502, detail=str(exc))
    return HTTPException(status_code=500, detail="Unexpected AI service error.")


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Health check reporting active local/cloud models without exposing credentials."""
    llm_provider, llm_model, llm_configured = get_active_llm_info()
    return HealthResponse(
        status="ok",
        whisper_model=WHISPER_MODEL,
        whisper_device=WHISPER_DEVICE,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_configured=llm_configured,
        max_audio_size_mb=MAX_AUDIO_SIZE_MB,
    )


@app.post("/api/meetings/transcribe", response_model=TranscribeResponse)
async def transcribe_meeting(
    file: UploadFile = File(..., description="Uploaded meeting audio file."),
    language: str = Form("en", description="Transcription language code (currently 'en')."),
) -> TranscribeResponse:
    """Receive an uploaded audio file, transcribe it locally with Whisper, and clean up.

    Receives: multipart form-data with 'file' and optional 'language' ('en').
    Returns: TranscribeResponse containing a generated meeting_id and the transcript.
    """
    normalized_lang = language.strip().lower()
    if normalized_lang not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language '{language}'. Currently supported: en.",
        )

    # Read at most MAX_AUDIO_SIZE_BYTES + 1 bytes so oversized uploads fail early
    audio_bytes = await file.read(MAX_AUDIO_SIZE_BYTES + 1)
    await file.close()

    try:
        extension = validate_audio_upload(file.filename, len(audio_bytes))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    temp_path: Path | None = None
    try:
        temp_path = save_temp_audio(audio_bytes, extension)
        result = transcribe_audio(temp_path, language=normalized_lang)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Audio transcription failed for upload")
        raise HTTPException(
            status_code=500,
            detail="Could not transcribe this audio file. Please verify it is valid audio and try again.",
        ) from exc
    finally:
        # Always remove temporary audio on both success and failure
        cleanup_file(temp_path)

    meeting_id = uuid.uuid4().hex[:12]
    safe_display_name = Path(file.filename or "audio").name
    return TranscribeResponse(
        meeting_id=meeting_id,
        filename=safe_display_name,
        language=normalized_lang,
        detected_language=result["detected_language"],
        duration_seconds=result["duration_seconds"],
        transcript=result["transcript"],
    )


@app.post("/api/meetings/analyze", response_model=AnalyzeResponse)
def analyze_meeting(payload: AnalyzeRequest) -> AnalyzeResponse:
    """Generate a title, summary, action items, decisions, and open questions.

    Receives: AnalyzeRequest JSON with transcript and optional meeting_id.
    Returns: AnalyzeResponse with structured meeting notes.
    """
    meeting_id = (payload.meeting_id or "").strip() or uuid.uuid4().hex[:12]
    try:
        result = analyze_transcript(payload.transcript)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (LLMConfigurationError, LLMRateLimitError, LLMTimeoutError, LLMProviderError) as exc:
        raise _handle_llm_error(exc) from exc
    except Exception as exc:
        logger.exception("Unexpected error during meeting analysis")
        raise HTTPException(
            status_code=500,
            detail="Meeting analysis failed unexpectedly. Please try again.",
        ) from exc

    return AnalyzeResponse(
        meeting_id=meeting_id,
        title=result["title"],
        summary=result["summary"],
        action_items=[ActionItem(**item) for item in result["action_items"]],
        key_decisions=result["key_decisions"],
        open_questions=result["open_questions"],
        chunk_count=result["chunk_count"],
    )


@app.post("/api/meetings/index", response_model=IndexMeetingResponse)
def index_meeting(payload: IndexMeetingRequest) -> IndexMeetingResponse:
    """Split and embed one meeting's transcript into its isolated vector collection.

    Receives: IndexMeetingRequest JSON with meeting_id and transcript.
    Returns: IndexMeetingResponse with collection name and stored chunk count.
    """
    if not payload.meeting_id.strip():
        raise HTTPException(status_code=400, detail="meeting_id cannot be blank.")
    try:
        result = index_meeting_transcript(
            meeting_id=payload.meeting_id,
            transcript=payload.transcript,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to index meeting transcript for RAG")
        raise HTTPException(
            status_code=500,
            detail="Could not index transcript for Q&A. Please try again.",
        ) from exc

    return IndexMeetingResponse(**result)


@app.post("/api/meetings/ask", response_model=AskResponse)
def ask_meeting(payload: AskRequest) -> AskResponse:
    """Answer a user question grounded in the retrieved chunks of one meeting.

    Receives: AskRequest JSON with meeting_id, question, and optional top_k.
    Returns: AskResponse with the answer and retrieved transcript chunk excerpts.
    """
    if not payload.meeting_id.strip():
        raise HTTPException(status_code=400, detail="meeting_id cannot be blank.")
    try:
        result = answer_meeting_question(
            meeting_id=payload.meeting_id,
            question=payload.question,
            top_k=payload.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except MeetingNotIndexedError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (LLMConfigurationError, LLMRateLimitError, LLMTimeoutError, LLMProviderError) as exc:
        raise _handle_llm_error(exc) from exc
    except Exception as exc:
        logger.exception("Unexpected error during meeting Q&A")
        raise HTTPException(
            status_code=500,
            detail="Could not answer question right now. Please try again.",
        ) from exc

    return AskResponse(
        meeting_id=result["meeting_id"],
        question=result["question"],
        answer=result["answer"],
        sources=[SourceChunk(**src) for src in result["sources"]],
    )


@app.post("/api/meetings/export/txt", response_class=PlainTextResponse)
def export_meeting_txt(payload: ExportTxtRequest) -> PlainTextResponse:
    """Format meeting notes, Q&A history, and transcript into a downloadable .txt file.

    Receives: ExportTxtRequest JSON with transcript and optional notes/Q&A history.
    Returns: Plain text response with Content-Disposition attachment filename.
    """
    if not payload.meeting_id.strip():
        raise HTTPException(status_code=400, detail="meeting_id cannot be blank.")
    if not payload.transcript.strip():
        raise HTTPException(status_code=400, detail="Cannot export an empty transcript.")

    report_text = format_meeting_report_txt(
        meeting_id=payload.meeting_id.strip(),
        transcript=payload.transcript,
        title=payload.title,
        summary=payload.summary,
        action_items=[item.model_dump() for item in payload.action_items],
        key_decisions=payload.key_decisions,
        open_questions=payload.open_questions,
        qa_history=[msg.model_dump() for msg in payload.qa_history],
        filename=payload.filename,
        language=payload.language,
        duration_seconds=payload.duration_seconds,
    )
    export_name = build_export_filename(payload.title, payload.meeting_id)
    return PlainTextResponse(
        content=report_text,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{export_name}"'},
    )
