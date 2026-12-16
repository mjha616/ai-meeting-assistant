"""Focused unit tests for audio validation, provider adapter, chunking, analysis, RAG, and export."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from backend.config import MAX_AUDIO_SIZE_BYTES, validate_config
from backend.pipeline import llm_provider
from backend.pipeline.analyzer import (
    _parse_insights_json,
    analyze_transcript,
    split_text_into_chunks,
)
from backend.pipeline.audio_utils import cleanup_file, save_temp_audio, validate_audio_upload
from backend.pipeline.exporter import build_export_filename, format_meeting_report_txt
from backend.pipeline.llm_provider import (
    LLMConfigurationError,
    _strip_thinking_tags,
)
from backend.pipeline.rag import (
    answer_meeting_question,
    delete_meeting_index,
    index_meeting_transcript,
    retrieve_meeting_chunks,
)


class FakeEmbeddingModel:
    """Lightweight deterministic embedder so RAG tests run offline without model downloads."""

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    float("budget" in lower or "finance" in lower),
                    float("fastapi" in lower or "backend" in lower),
                    float("friday" in lower or "deadline" in lower),
                    1.0,
                ]
            )
        return np.array(vectors, dtype=float)


def test_validate_config_accepts_current_defaults() -> None:
    validate_config()


def test_unsupported_llm_provider_raises_configuration_error() -> None:
    with patch.object(llm_provider, "LLM_PROVIDER", "unsupported_provider"):
        with pytest.raises(LLMConfigurationError, match="Choose 'groq' or 'ollama'"):
            llm_provider.generate_text("sys", "user")


def test_missing_groq_key_raises_without_fallback() -> None:
    with patch.object(llm_provider, "LLM_PROVIDER", "groq"):
        with patch.object(llm_provider, "GROQ_API_KEY", ""):
            with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
                llm_provider.generate_text("sys", "user")


def test_ollama_provider_calls_local_endpoint_only() -> None:
    class FakeResp:
        ok = True
        status_code = 200

        def json(self):
            return {"message": {"content": "Local Ollama reply"}}

    with patch.object(llm_provider, "LLM_PROVIDER", "ollama"):
        with patch("backend.pipeline.llm_provider.requests.post", return_value=FakeResp()) as mock_post:
            out = llm_provider.generate_text("sys", "user")

    assert out == "Local Ollama reply"
    assert mock_post.call_args.args[0].endswith("/api/chat")


def test_validate_audio_upload_rejects_oversized_file() -> None:
    with pytest.raises(ValueError, match="exceeds"):
        validate_audio_upload("large.wav", MAX_AUDIO_SIZE_BYTES + 1)


def test_save_temp_audio_uses_safe_uuid_name_and_cleans_up() -> None:
    ext = validate_audio_upload("../../evil.mp3", 10)
    saved = save_temp_audio(b"fake-mp3-bytes", ext)
    try:
        assert saved.exists()
        assert saved.suffix == ".mp3"
        assert "evil" not in saved.name
    finally:
        cleanup_file(saved)
    assert not saved.exists()


def test_strip_thinking_tags() -> None:
    raw = "<think>internal reasoning</think>\nFinal clean answer"
    assert _strip_thinking_tags(raw) == "Final clean answer"


def test_split_text_into_chunks_preserves_words() -> None:
    sentence = "We agreed to ship the FastAPI endpoint on Friday. "
    long_text = sentence * 30
    chunks = split_text_into_chunks(long_text, chunk_size=250, overlap=40)

    assert len(chunks) > 1
    assert all(len(c) <= 250 for c in chunks)
    assert all(c == c.strip() for c in chunks)


def test_parse_insights_json_handles_fences_and_defaults() -> None:
    model_output = """Here is the extraction:
```json
{
  "action_items": [
    {"task": "Prepare demo script", "owner": "", "deadline": null}
  ],
  "key_decisions": ["Ship Phase 3 on Tuesday"],
  "open_questions": []
}
```"""
    parsed = _parse_insights_json(model_output)
    assert parsed["action_items"] == [
        {"task": "Prepare demo script", "owner": "Not specified", "deadline": "Not specified"}
    ]
    assert parsed["key_decisions"] == ["Ship Phase 3 on Tuesday"]
    assert parsed["open_questions"] == []


def test_analyze_transcript_single_chunk_with_mocked_llm() -> None:
    responses = [
        "- Reviewed backend design.\n- Planned Phase 3 testing.",
        '{"action_items": [{"task": "Add unit tests", "owner": "Sam", "deadline": "Not specified"}], '
        '"key_decisions": ["Keep Groq isolated in llm_provider.py"], '
        '"open_questions": ["Need sample audio?"]}',
        '"Backend Design Sync"',
    ]

    with patch("backend.pipeline.analyzer.generate_text", side_effect=responses) as mock_gen:
        result = analyze_transcript("Sam will add unit tests for the backend design.")

    assert mock_gen.call_count == 3
    assert result["title"] == "Backend Design Sync"
    assert "Reviewed backend design" in result["summary"]
    assert result["action_items"][0]["owner"] == "Sam"
    assert result["key_decisions"] == ["Keep Groq isolated in llm_provider.py"]
    assert result["open_questions"] == ["Need sample audio?"]
    assert result["chunk_count"] == 1


def test_analyze_transcript_multi_chunk_deduplicates_insights() -> None:
    long_transcript = ("Team decided to use FastAPI. Priya will update docs. " * 180).strip()

    def fake_generate(system_prompt: str, user_prompt: str, **kwargs) -> str:
        if "Summarize this section" in system_prompt:
            return "- Partial summary bullet"
        if "Combine the partial section summaries" in system_prompt:
            return "- Final combined summary"
        if "precise meeting analyst" in system_prompt:
            return (
                '{"action_items": [{"task": "Update docs", "owner": "Priya", "deadline": "Not specified"}], '
                '"key_decisions": ["Use FastAPI"], "open_questions": []}'
            )
        return "FastAPI Architecture Sync"

    with patch("backend.pipeline.analyzer.generate_text", side_effect=fake_generate):
        result = analyze_transcript(long_transcript)

    assert result["chunk_count"] > 1
    assert len(result["action_items"]) == 1
    assert result["key_decisions"] == ["Use FastAPI"]
    assert result["title"] == "FastAPI Architecture Sync"


def test_rag_keeps_meetings_isolated(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma"
    fake_model = FakeEmbeddingModel()

    with patch("backend.pipeline.rag.get_embedding_model", return_value=fake_model):
        index_meeting_transcript(
            meeting_id="meeting_alpha",
            transcript="We approved the Q4 budget for finance.",
            persist_dir=chroma_dir,
        )
        index_meeting_transcript(
            meeting_id="meeting_beta",
            transcript="We chose FastAPI for the backend deadline on Friday.",
            persist_dir=chroma_dir,
        )

        alpha_hits = retrieve_meeting_chunks(
            meeting_id="meeting_alpha",
            question="What did we decide about FastAPI?",
            top_k=3,
            persist_dir=chroma_dir,
        )
        beta_hits = retrieve_meeting_chunks(
            meeting_id="meeting_beta",
            question="What did we decide about budget?",
            top_k=3,
            persist_dir=chroma_dir,
        )

        assert all("FastAPI" not in hit["text"] for hit in alpha_hits)
        assert all("budget" not in hit["text"] for hit in beta_hits)

        with patch(
            "backend.pipeline.rag.generate_text",
            return_value="We chose FastAPI for the backend [Chunk 0].",
        ) as mock_llm:
            qa_result = answer_meeting_question(
                meeting_id="meeting_beta",
                question="What backend framework was chosen?",
                top_k=2,
                persist_dir=chroma_dir,
            )

        assert mock_llm.called
        assert qa_result["answer"] == "We chose FastAPI for the backend [Chunk 0]."
        assert qa_result["sources"][0]["chunk_index"] == 0
        assert "FastAPI" in qa_result["sources"][0]["text"]

        delete_meeting_index("meeting_alpha", persist_dir=chroma_dir)
        delete_meeting_index("meeting_beta", persist_dir=chroma_dir)


def test_exporter_formats_report_and_safe_filename() -> None:
    filename = build_export_filename("Q1/Review: Team*Sync", "abc_123")
    assert filename == "q1_review_team_sync_abc_123.txt"

    report = format_meeting_report_txt(
        meeting_id="abc_123",
        transcript="We decided to launch on Monday.",
    )
    assert "Meeting Notes" in report
    assert "No action items recorded." in report
    assert "We decided to launch on Monday." in report
