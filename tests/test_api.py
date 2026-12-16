"""Focused tests for FastAPI endpoints, validation, temp-file cleanup, and export."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.config import TEMP_UPLOAD_DIR
from backend.main import app
from backend.pipeline.llm_provider import (
    LLMConfigurationError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from backend.pipeline.rag import MeetingNotIndexedError

client = TestClient(app)


def test_health_endpoint_reports_provider_without_secrets() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["whisper_model"] == "base"
    assert body["llm_provider"] in {"groq", "ollama"}
    assert isinstance(body["llm_configured"], bool)
    assert body["max_audio_size_mb"] > 0
    assert "api_key" not in response.text.lower()


def test_transcribe_rejects_unsupported_extension() -> None:
    response = client.post(
        "/api/meetings/transcribe",
        files={"file": ("notes.txt", b"not audio", "text/plain")},
        data={"language": "en"},
    )
    assert response.status_code == 400
    assert "Unsupported audio format" in response.json()["detail"]


def test_transcribe_rejects_empty_file() -> None:
    response = client.post(
        "/api/meetings/transcribe",
        files={"file": ("empty.wav", b"", "audio/wav")},
        data={"language": "en"},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_transcribe_rejects_unsupported_language() -> None:
    response = client.post(
        "/api/meetings/transcribe",
        files={"file": ("clip.wav", b"RIFFfake", "audio/wav")},
        data={"language": "fr"},
    )
    assert response.status_code == 400
    assert "Unsupported language" in response.json()["detail"]


def test_transcribe_success_and_cleans_up_temp_file() -> None:
    before_files = set(TEMP_UPLOAD_DIR.iterdir()) if TEMP_UPLOAD_DIR.exists() else set()

    with patch(
        "backend.main.transcribe_audio",
        return_value={
            "transcript": "Hello team, let us review the sprint goals.",
            "detected_language": "en",
            "duration_seconds": 3.5,
        },
    ):
        response = client.post(
            "/api/meetings/transcribe",
            files={"file": ("../../standup.wav", b"RIFF....WAVEfmt ", "audio/wav")},
            data={"language": "en"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "standup.wav"
    assert data["transcript"] == "Hello team, let us review the sprint goals."
    assert data["detected_language"] == "en"
    assert data["duration_seconds"] == 3.5
    assert len(data["meeting_id"]) == 12

    after_files = set(TEMP_UPLOAD_DIR.iterdir()) if TEMP_UPLOAD_DIR.exists() else set()
    assert after_files == before_files


def test_transcribe_cleans_up_temp_file_on_failure() -> None:
    before_files = set(TEMP_UPLOAD_DIR.iterdir()) if TEMP_UPLOAD_DIR.exists() else set()

    with patch("backend.main.transcribe_audio", side_effect=RuntimeError("corrupt audio")):
        response = client.post(
            "/api/meetings/transcribe",
            files={"file": ("bad.wav", b"bad-bytes", "audio/wav")},
            data={"language": "en"},
        )

    assert response.status_code == 500
    assert "Could not transcribe" in response.json()["detail"]

    after_files = set(TEMP_UPLOAD_DIR.iterdir()) if TEMP_UPLOAD_DIR.exists() else set()
    assert after_files == before_files


def test_analyze_endpoint_returns_structured_notes() -> None:
    mocked_analysis = {
        "title": "Q1 Backend Planning",
        "summary": "- Discussed FastAPI migration.\n- Agreed on weekly demos.",
        "action_items": [
            {"task": "Write API schema", "owner": "Alex", "deadline": "Friday"}
        ],
        "key_decisions": ["Use Groq qwen/qwen3.8-27b as primary LLM"],
        "open_questions": ["Should PDF export wait until Phase 6?"],
        "chunk_count": 1,
    }

    with patch("backend.main.analyze_transcript", return_value=mocked_analysis):
        response = client.post(
            "/api/meetings/analyze",
            json={"meeting_id": "abc123", "transcript": "Alex will write API schema by Friday."},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["meeting_id"] == "abc123"
    assert body["title"] == "Q1 Backend Planning"
    assert body["action_items"][0]["owner"] == "Alex"
    assert body["key_decisions"] == ["Use Groq qwen/qwen3.8-27b as primary LLM"]
    assert body["chunk_count"] == 1


def test_analyze_rejects_whitespace_transcript() -> None:
    response = client.post(
        "/api/meetings/analyze",
        json={"transcript": "   "},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_analyze_returns_503_when_api_key_missing() -> None:
    with patch(
        "backend.main.analyze_transcript",
        side_effect=LLMConfigurationError("GROQ_API_KEY is not set."),
    ):
        response = client.post(
            "/api/meetings/analyze",
            json={"transcript": "Team reviewed release checklist."},
        )

    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_analyze_returns_429_on_rate_limit() -> None:
    with patch(
        "backend.main.analyze_transcript",
        side_effect=LLMRateLimitError("Groq free-tier rate limit reached."),
    ):
        response = client.post(
            "/api/meetings/analyze",
            json={"transcript": "Team reviewed release checklist."},
        )

    assert response.status_code == 429
    assert "rate limit" in response.json()["detail"].lower()


def test_analyze_returns_504_on_timeout() -> None:
    with patch(
        "backend.main.analyze_transcript",
        side_effect=LLMTimeoutError("The Groq request timed out."),
    ):
        response = client.post(
            "/api/meetings/analyze",
            json={"transcript": "Team reviewed release checklist."},
        )

    assert response.status_code == 504
    assert "timed out" in response.json()["detail"].lower()


def test_index_endpoint_returns_chunk_count() -> None:
    with patch(
        "backend.main.index_meeting_transcript",
        return_value={
            "meeting_id": "mtg_01",
            "collection_name": "meeting_mtg_01",
            "chunk_count": 3,
        },
    ):
        response = client.post(
            "/api/meetings/index",
            json={"meeting_id": "mtg_01", "transcript": "Sample meeting transcript."},
        )

    assert response.status_code == 200
    assert response.json() == {
        "meeting_id": "mtg_01",
        "collection_name": "meeting_mtg_01",
        "chunk_count": 3,
    }


def test_index_rejects_blank_meeting_id() -> None:
    response = client.post(
        "/api/meetings/index",
        json={"meeting_id": "   ", "transcript": "Sample meeting transcript."},
    )
    assert response.status_code == 400
    assert "meeting_id" in response.json()["detail"]


def test_ask_endpoint_returns_404_for_unindexed_meeting() -> None:
    with patch(
        "backend.main.answer_meeting_question",
        side_effect=MeetingNotIndexedError("Meeting 'missing_id' has not been indexed."),
    ):
        response = client.post(
            "/api/meetings/ask",
            json={"meeting_id": "missing_id", "question": "What was decided?"},
        )

    assert response.status_code == 404
    assert "not been indexed" in response.json()["detail"]


def test_ask_endpoint_returns_answer_and_sources() -> None:
    mocked_qa = {
        "meeting_id": "mtg_01",
        "question": "Who owns the schema?",
        "answer": "Alex owns the API schema [Chunk 0].",
        "sources": [
            {
                "chunk_index": 0,
                "text": "Alex will write the API schema by Friday.",
                "distance": 0.2145,
            }
        ],
    }

    with patch("backend.main.answer_meeting_question", return_value=mocked_qa):
        response = client.post(
            "/api/meetings/ask",
            json={"meeting_id": "mtg_01", "question": "Who owns the schema?"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Alex owns the API schema [Chunk 0]."
    assert len(body["sources"]) == 1
    assert body["sources"][0]["chunk_index"] == 0


def test_export_txt_endpoint_returns_downloadable_text() -> None:
    response = client.post(
        "/api/meetings/export/txt",
        json={
            "meeting_id": "mtg_99",
            "title": "Sprint Review!",
            "summary": "- Shipped Phase 5 export.",
            "action_items": [
                {"task": "Share demo recording", "owner": "Maya", "deadline": "Monday"}
            ],
            "key_decisions": ["Keep TXT export first"],
            "open_questions": ["When to add Hindi support?"],
            "qa_history": [
                {"role": "user", "content": "Who shares the recording?"},
                {"role": "assistant", "content": "Maya shares it on Monday."},
            ],
            "transcript": "Maya will share the demo recording on Monday.",
            "filename": "sprint.wav",
            "language": "en",
            "duration_seconds": 12.5,
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert 'filename="sprint_review_mtg_99.txt"' in response.headers["content-disposition"]
    body = response.text
    assert "Sprint Review!" in body
    assert "Share demo recording" in body
    assert "Owner: Maya | Deadline: Monday" in body
    assert "FULL TRANSCRIPT" in body


def test_export_txt_rejects_empty_transcript() -> None:
    response = client.post(
        "/api/meetings/export/txt",
        json={"meeting_id": "mtg_99", "transcript": "   "},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()
