"""Speech-to-text transcription module (local faster-whisper for English).

Kept separate from FastAPI routes so additional language backends (such as Sarvam
AI for Hindi/Hinglish in a future optional phase) can be plugged in here cleanly.
"""

from pathlib import Path
from faster_whisper import WhisperModel

from backend.config import WHISPER_COMPUTE_TYPE, WHISPER_DEVICE, WHISPER_MODEL

_whisper_model: WhisperModel | None = None


def get_whisper_model() -> WhisperModel:
    """Load and cache the local faster-whisper model once per backend process."""
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel(
            WHISPER_MODEL,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )
    return _whisper_model


def transcribe_audio(audio_path: str | Path, language: str = "en") -> dict:
    """Transcribe an audio file and return text plus basic audio metadata.

    Parameters
    ----------
    audio_path:
        Path to the temporary audio file on disk.
    language:
        ISO language code. Phase 2 supports 'en' via local faster-whisper.
    """
    normalized_lang = language.strip().lower()
    if normalized_lang != "en":
        raise ValueError(
            f"Language '{language}' is not enabled yet. "
            "Currently supported language: 'en' (English)."
        )

    model = get_whisper_model()
    segments, info = model.transcribe(
        str(audio_path),
        language="en",
        beam_size=5,
    )

    # faster-whisper returns a generator; consuming it produces the full text
    transcript_parts = [segment.text.strip() for segment in segments if segment.text.strip()]
    transcript_text = " ".join(transcript_parts).strip()

    return {
        "transcript": transcript_text,
        "detected_language": getattr(info, "language", "en") or "en",
        "duration_seconds": round(float(getattr(info, "duration", 0.0) or 0.0), 2),
    }

