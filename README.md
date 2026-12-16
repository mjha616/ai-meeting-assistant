# AI Meeting Assistant

A modular, portfolio-ready **AI Meeting Assistant** built with **Streamlit** (frontend) and **FastAPI** (backend). Upload a meeting recording, transcribe it locally with Whisper, generate structured meeting notes, ask grounded questions over the transcript using RAG, and export a clean plain-text (`.txt`) report.

> For step-by-step GitHub publishing instructions and safe disk-cleanup commands, see [instructions.md](instructions.md).

---

## Architecture & Data Flow

```text
Streamlit UI (frontend/app.py)
   │  HTTP requests (UI holds no AI models or API keys)
   ▼
FastAPI Backend (backend/main.py)
   ├── backend/pipeline/audio_utils.py   ──▶ Validate upload, UUID temp path, guaranteed cleanup
   ├── backend/pipeline/transcriber.py   ──▶ Local faster-whisper (English CPU)
   ├── backend/pipeline/llm_provider.py  ──▶ Explicit no-cost LLM adapter (Groq or local Ollama)
   ├── backend/pipeline/analyzer.py      ──▶ Chunked map-reduce summary & JSON insights
   ├── backend/pipeline/rag.py           ──▶ Per-meeting ChromaDB collection + local embeddings
   └── backend/pipeline/exporter.py      ──▶ Plain-text (.txt) report builder
```

### Major Files (Interview Walkthrough)
- `backend/config.py`: Loads `.env` settings, creates runtime directories (`temp_uploads/`, `data/chroma/`), and validates configuration at startup.
- `backend/schemas.py`: Pydantic models defining every endpoint's request and response structure.
- `backend/main.py`: FastAPI routes (`GET /health`, `POST /api/meetings/transcribe`, `POST /api/meetings/analyze`, `POST /api/meetings/index`, `POST /api/meetings/ask`, `POST /api/meetings/export/txt`) with optional CORS only when `CORS_ORIGINS` is set.
- `backend/pipeline/audio_utils.py`: Validates file extension and size (`25 MB` default), writes uploads to UUID-named temp files (ignoring browser filenames), and removes them in `finally:`.
- `backend/pipeline/transcriber.py`: Caches one `faster-whisper` (`base`, `cpu`, `int8`) model instance and structures transcription by `language` so other languages can be added later.
- `backend/pipeline/llm_provider.py`: Isolates LLM calls behind `generate_text()` with explicit selection between `groq` and `ollama` (zero automatic fallback to paid providers). Limits rate-limit retries to 1 attempt (2s wait) so free quota is not unexpectedly drained.
- `backend/pipeline/analyzer.py`: Splits transcripts into overlapping ~6,000-character chunks (map-reduce summarization + one JSON extraction per chunk) to respect free-tier token-per-minute limits.
- `backend/pipeline/rag.py`: Splits transcripts into ~600-character chunks, embeds locally with `sentence-transformers/all-MiniLM-L6-v2`, stores each meeting in an isolated ChromaDB collection (`meeting_<meeting_id>`), and returns supporting chunk excerpts with answers.
- `backend/pipeline/exporter.py`: Formats notes, Q&A history, and the full transcript into a downloadable `.txt` file with a sanitized filename.
- `frontend/app.py`: Streamlit interface with clear empty, loading, error, and success states, tabbed results, and safe Markdown/widget rendering (no raw HTML).

---

## Local Setup & Demo Workflow

### 1. Create a virtual environment with `uv`
```powershell
cd ai-meeting-assistant
uv venv .venv --python 3.12
.\.venv\Scripts\activate
uv pip install -r requirements.txt
```

### 2. Configure environment variables
Copy `.env.example` to `.env` (keep **both** files—`.env` stays local with your key, while `.env.example` stays blank for GitHub):
```powershell
Copy-Item .env.example .env
```
- **To use Groq (free tier):** Set `LLM_PROVIDER=groq` and put your `GROQ_API_KEY` inside `.env`.
- **To run 100% locally with Ollama:** Install Ollama, pull a small model (e.g. `ollama pull qwen2.5:3b`), and set `LLM_PROVIDER=ollama` in `.env` (no API key needed).
- Never commit `.env` or paste keys into client code, logs, or chat.

### 3. Run the backend & frontend (two terminals)
**Terminal 1 — FastAPI backend:**
```powershell
cd ai-meeting-assistant
.\.venv\Scripts\activate
uvicorn backend.main:app --reload --port 8000
```
Health check: `http://127.0.0.1:8000/health` | Interactive API docs: `http://127.0.0.1:8000/docs`

**Terminal 2 — Streamlit frontend:**
```powershell
cd ai-meeting-assistant
.\.venv\Scripts\activate
streamlit run frontend/app.py
```

### 4. Short Demo Workflow
1. Upload a short English audio recording (`.wav`, `.mp3`, `.m4a`, etc.) and click **Transcribe Audio**.
2. Open the **Meeting Notes** tab and click **Generate Meeting Notes** to inspect the title, summary, action items table, decisions, and open questions.
3. Switch to **Ask Questions** to ask follow-up questions and expand **View supporting transcript excerpts** to verify grounding.
4. Open **Export (.txt)**, click **Generate .txt Report**, and download the `.txt` file.

### 5. Run Tests (uses mocks; makes zero live Groq calls)
```powershell
cd ai-meeting-assistant
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Providers, Free-Tier Caveats & Privacy

| Component | Provider / Model | Where It Runs | Cost / Quota Caveats |
| :--- | :--- | :--- | :--- |
| Transcription | `faster-whisper` (`base`, `int8`) | **Local CPU** | Free; first run downloads ~141 MB weights. |
| Embeddings | `all-MiniLM-L6-v2` | **Local CPU** | Free; first run downloads ~87 MB weights. |
| Vector Store | ChromaDB (`data/chroma/`) | **Local Disk** | Free; persistent per-meeting collections. |
| Primary LLM (optional) | Groq (`qwen/qwen3.8-27b`) | **External API** | Free tier requires no card today, but enforces strict per-model limits (baseline ~10 RPM, 100 RPD, 8,000 TPM, 200,000 TPD) that **can change at any time**. Per Groq's billing FAQ, upgrading to Groq's paid Developer tier requires an account upgrade and payment method — a free key does not make future use permanently free. |
| Local LLM Alternative | Ollama (`qwen2.5:3b`) | **Local Machine** | Free, unlimited, and keeps all transcript data on your device. |

### Privacy & Data Handling
- **Local only:** Audio files are never sent outside your machine—they are transcribed locally into `temp_uploads/` and deleted immediately in `finally:`. Embeddings and ChromaDB vectors stay in `data/chroma/`.
- **External API (`LLM_PROVIDER=groq`):** Transcript chunks (during analysis) and retrieved excerpts + questions (during Q&A) are sent to Groq's API over HTTPS. Do **not** upload confidential or regulated recordings while using Groq; switch to `LLM_PROVIDER=ollama` if you require full local privacy.

---

## Disk-Space & Cache Guide

Stop both **FastAPI (`uvicorn`)** and **Streamlit** (`Ctrl+C`) before deleting `.venv`, `data\chroma`, or model caches. Full PowerShell cleanup commands and GitHub publishing steps are in [instructions.md](instructions.md).

| Path (Windows) | Contents | Approx. Size (Observed) | Safety Category | What Is Lost | How It Is Recreated |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ai-meeting-assistant\.venv` | Python 3.12 virtual environment & libraries | ~1,453 MB (~1.45 GB) | Can be deleted; needs re-download/install | Installed Python environment | `uv venv .venv --python 3.12` + `uv pip install -r requirements.txt` |
| `backend\__pycache__`, `backend\pipeline\__pycache__`, `frontend\__pycache__`, `tests\__pycache__` | Compiled Python bytecode | ~0.15 MB | Safe to delete; automatically recreated | Nothing | Recreated automatically on import |
| `ai-meeting-assistant\.pytest_cache` | `pytest` run cache | < 0.1 MB | Safe to delete; automatically recreated | Last test cache | Recreated on next `pytest` run |
| `ai-meeting-assistant\temp_uploads` | Temporary uploaded audio during processing | 0 MB when idle | Do not delete while app is running; confirm empty first | Any active upload mid-request | Created automatically on startup/upload |
| `ai-meeting-assistant\data\chroma` | Local ChromaDB transcript indexes for RAG | ~0.34 MB (grows per meeting) | Safe to delete; personal/runtime data lost | Stored Q&A vector indexes | Recreated on startup; re-index meetings in UI |
| `%USERPROFILE%\.cache\huggingface\hub\models--Systran--faster-whisper-base` | Local `faster-whisper` (`base`) weights | ~141 MB | Can be deleted; needs re-download | Offline Whisper `base` model | Auto-downloads on next transcription |
| `%USERPROFILE%\.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2` | Local `all-MiniLM-L6-v2` embedding weights | ~87 MB | Can be deleted; needs re-download | Offline embedding model | Auto-downloads on next indexing run |
| `%LOCALAPPDATA%\uv\cache` | Shared `uv` global wheel cache | ~4,710 MB (~4.71 GB) | Can be deleted; slows next install | Cached package wheels across `uv` projects | Re-downloaded by `uv` when installing packages (`uv cache clean`) |

---

## Deployment Notes (Portfolio Hosting)

To deploy this as two separate services (for example, Streamlit frontend + FastAPI backend on a single VM, Render, Railway, or Hugging Face Spaces — **note that cloud hosting tiers may be free with sleep/CPU limits or paid depending on usage and storage**):

1. **Backend service (`uvicorn`):**
   - Start command: `uvicorn backend.main:app --host 0.0.0.0 --port 8000`
   - Health check path: `GET /health`
   - Environment variables: `LLM_PROVIDER`, `GROQ_API_KEY` (if using Groq), `GROQ_MODEL`, `WHISPER_MODEL=base`, `MAX_AUDIO_SIZE_MB=25`
   - **Persistent storage:** Mount a persistent volume to `/app/data` if you want ChromaDB Q&A collections (`data/chroma/`) to survive container restarts/redeploys. Ephemeral containers lose indexed meetings on restart.
   - **CORS:** Leave `CORS_ORIGINS` blank when Streamlit calls FastAPI server-side. Only set `CORS_ORIGINS=https://your-frontend.example` if a browser JavaScript client calls FastAPI directly.
2. **Frontend service (`streamlit`):**
   - Start command: `streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0`
   - Environment variable: `BACKEND_URL=https://your-backend-url` (never put `GROQ_API_KEY` on the frontend service).

---

## Honest Prototype Limitations (Why This Is Not Yet Production-Grade)

1. **Single-user, in-memory UI state:** Meeting notes and chat history live in Streamlit's browser `session_state`; refreshing the browser clears the current session (there is no user login, database, or multi-tenant access control).
2. **Synchronous long requests:** Audio transcription and chunked analysis run inside standard HTTP requests. Very long meetings (e.g., 45+ minutes on CPU) can hit HTTP timeouts without a background job queue + worker.
3. **No automatic vector cleanup policy:** ChromaDB collections in `data/chroma/` remain on disk across meetings unless manually cleared.
4. **No centralized observability/rate-limiting:** There is no Prometheus/OpenTelemetry metrics pipeline, per-user rate limiter, or automated retry queue.
5. **Model limitations:** Whisper can mishear accents, jargon, or overlapping speech; LLMs can occasionally misinterpret context despite strict grounding prompts and source citations.
