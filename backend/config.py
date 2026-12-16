"""Application settings loaded from environment variables (.env)."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve ai-meeting-assistant/ root and load .env if present
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Safe runtime directories (created automatically on startup or use)
TEMP_UPLOAD_DIR = PROJECT_ROOT / "temp_uploads"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"

# Optional CORS origins (comma-separated). Leave empty unless a browser client calls FastAPI directly.
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]

# Upload validation limits
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}
MAX_AUDIO_SIZE_MB = int(os.getenv("MAX_AUDIO_SIZE_MB", "25"))
MAX_AUDIO_SIZE_BYTES = MAX_AUDIO_SIZE_MB * 1024 * 1024

# Local Whisper settings (English transcription on CPU)
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base").strip()
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu").strip()
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip()
SUPPORTED_LANGUAGES = {"en"}

# LLM provider settings (explicit no-cost options only: 'groq' or 'ollama')
SUPPORTED_LLM_PROVIDERS = {"groq", "ollama"}
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip()

# Transcript chunking settings for LLM analysis (keeps prompts within free-tier TPM limits)
ANALYSIS_CHUNK_CHARS = int(os.getenv("ANALYSIS_CHUNK_CHARS", "6000"))
ANALYSIS_CHUNK_OVERLAP = int(os.getenv("ANALYSIS_CHUNK_OVERLAP", "400"))

# RAG settings (local embeddings + isolated per-meeting ChromaDB collections)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
RAG_CHUNK_CHARS = int(os.getenv("RAG_CHUNK_CHARS", "600"))
RAG_CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "100"))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "4"))


def ensure_runtime_dirs() -> None:
    """Create temporary upload and vector store directories if they do not exist."""
    TEMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)


def validate_config() -> None:
    """Validate core configuration values at startup so misconfigurations fail early."""
    if MAX_AUDIO_SIZE_MB <= 0:
        raise ValueError("MAX_AUDIO_SIZE_MB must be greater than 0.")
    if LLM_PROVIDER not in SUPPORTED_LLM_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{LLM_PROVIDER}'. Choose 'groq' or 'ollama'."
        )
    if ANALYSIS_CHUNK_CHARS <= 0 or ANALYSIS_CHUNK_OVERLAP < 0 or ANALYSIS_CHUNK_OVERLAP >= ANALYSIS_CHUNK_CHARS:
        raise ValueError("ANALYSIS_CHUNK_CHARS must be positive and greater than ANALYSIS_CHUNK_OVERLAP.")
    if RAG_CHUNK_CHARS <= 0 or RAG_CHUNK_OVERLAP < 0 or RAG_CHUNK_OVERLAP >= RAG_CHUNK_CHARS:
        raise ValueError("RAG_CHUNK_CHARS must be positive and greater than RAG_CHUNK_OVERLAP.")
    if not WHISPER_MODEL:
        raise ValueError("WHISPER_MODEL cannot be empty.")
