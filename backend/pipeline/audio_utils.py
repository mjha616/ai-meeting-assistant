"""Audio upload validation, safe temporary file storage, and cleanup helpers."""

import logging
import uuid
from pathlib import Path

from backend.config import (
    ALLOWED_AUDIO_EXTENSIONS,
    MAX_AUDIO_SIZE_BYTES,
    MAX_AUDIO_SIZE_MB,
    TEMP_UPLOAD_DIR,
)

logger = logging.getLogger(__name__)


def validate_audio_upload(filename: str | None, file_size_bytes: int) -> str:
    """Validate uploaded audio filename, extension, and size.

    Returns the normalized lowercase file extension (for example, '.wav').
    Raises ValueError with a beginner-friendly message if validation fails.
    """
    if not filename:
        raise ValueError("No file was provided. Please choose an audio file to upload.")

    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_AUDIO_EXTENSIONS:
        allowed_list = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise ValueError(
            f"Unsupported audio format '{extension or 'unknown'}'. "
            f"Allowed formats: {allowed_list}."
        )

    if file_size_bytes <= 0:
        raise ValueError("The uploaded audio file is empty.")

    if file_size_bytes > MAX_AUDIO_SIZE_BYTES:
        raise ValueError(
            f"Audio file exceeds the {MAX_AUDIO_SIZE_MB} MB prototype limit. "
            "Please upload a shorter or smaller audio file."
        )

    return extension


def save_temp_audio(audio_bytes: bytes, extension: str) -> Path:
    """Write uploaded audio bytes to a safe UUID filename in TEMP_UPLOAD_DIR.

    Using a generated UUID name prevents path-traversal attacks and filename
    collisions between concurrent uploads.
    """
    TEMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex}{extension}"
    temp_path = TEMP_UPLOAD_DIR / safe_name
    temp_path.write_bytes(audio_bytes)
    return temp_path


def cleanup_file(file_path: Path | None) -> None:
    """Delete a temporary file if it exists without raising on missing files."""
    if file_path is None:
        return
    try:
        file_path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Could not delete temporary file %s: %s", file_path.name, exc)

