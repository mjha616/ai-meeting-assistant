# Project Instructions: GitHub Publishing & Freeing Disk Space

This guide covers how to safely publish **AI Meeting Assistant** to GitHub without leaking secrets or personal recordings, and how to reclaim disk space safely on Windows.

---

## Keeping Both `.env` and `.env.example`

Do **not** delete `.env.example` after setting up `.env`:
- **`.env`** holds your real local configuration (such as `GROQ_API_KEY`). It is listed in `.gitignore` and must **never** be uploaded to GitHub.
- **`.env.example`** holds only blank placeholders (`GROQ_API_KEY=`) and **should** be uploaded to GitHub so anyone cloning the project knows which environment variables are required.

---

## Part 1: Publishing to GitHub

### What Belongs in GitHub
Upload only the clean source, tests, dependency list, and documentation inside `ai-meeting-assistant/`:
- `backend/` (`__init__.py`, `config.py`, `main.py`, `schemas.py`, `pipeline/*.py`)
- `frontend/` (`app.py`)
- `tests/` (`test_api.py`, `test_pipeline.py`)
- `README.md`
- `instructions.md`
- `requirements.txt`
- `pytest.ini`
- `.gitignore`
- `.env.example` (blank placeholders only—verify `GROQ_API_KEY=` has no key value)

### What Must NOT Be Uploaded
All of the following are excluded by `.gitignore` and must stay off GitHub:
- **`.env`** (and any `.env.*` file) or any real API key, token, or credential
- **`.venv/`** (and `venv/`) virtual environments (~1.45 GB of installed libraries)
- **`__pycache__/`, `*.pyc`, and `.pytest_cache/`** generated Python/test caches
- **`temp_uploads/`** temporary uploaded audio files
- **`data/chroma/`** (all of `data/`) local ChromaDB vector-store data for indexed meetings
- **Downloaded model weights** stored in your user cache (`%USERPROFILE%\.cache\huggingface\hub\...`)
- **Personal meeting recordings** (`*.wav`, `*.mp3`, `*.m4a`, `*.ogg`, `*.flac`, `*.webm`), transcripts, or exported `.txt` reports in `exports/` unless you explicitly choose to share a synthetic sample
- **`*.log`** or machine-specific temporary files

### Step-by-Step GitHub Upload (PowerShell)

1. **Create an empty GitHub repository:**
   - Go to GitHub and create a new repository (for example, `ai-meeting-assistant`).
   - Do **not** initialize it with a README, `.gitignore`, or license on GitHub (keeps the remote empty so your first push has no conflicts).

2. **Open PowerShell in the project folder:**
   ```powershell
   cd c:\Users\manas\Downloads\AI-Video-Assistant--main\ai-meeting-assistant
   ```

3. **Initialize Git and verify `.env` and runtime folders are ignored:**
   ```powershell
   git init
   ```
   *Initializes a new local Git repository in `ai-meeting-assistant/`.*

   ```powershell
   git check-ignore -v .env .venv temp_uploads data/chroma
   ```
   *Confirms `.gitignore` matches each private/generated path before you stage anything.*

4. **Stage files and carefully inspect `git status`:**
   ```powershell
   git add .
   git status
   ```
   *`git add .` stages all non-ignored files; `git status` lists every file that will be committed. Stop and inspect closely—make sure `.env`, `.venv`, `data/`, `temp_uploads/`, and any personal `.wav`/`.mp3`/`.txt` files do **not** appear under "Changes to be committed".*

   Also double-check `.env.example` contains only blank placeholders:
   ```powershell
   Get-Content .env.example
   ```

5. **Commit, connect your GitHub repository, and push:**
   ```powershell
   git commit -m "Initial commit: AI Meeting Assistant"
   ```
   *Records a local snapshot of the staged source files.*

   ```powershell
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git branch -M main
   git push -u origin main
   ```
   *`git remote add origin` links your local repo to your GitHub URL (replace `<your-username>` and `<your-repo>`). `git branch -M main` names the branch `main`. `git push -u origin main` uploads the commit—Git Credential Manager on Windows will prompt you via browser/sign-in, so never paste tokens into commands or chat.*

### If a Secret Was Ever Committed by Mistake (Recovery Steps)
1. **Revoke/rotate the key immediately** in Groq Console (`console.groq.com/keys`). Deleting a file later does **not** protect a leaked key if someone already fetched it.
2. **Remove the secret from current files** (move the new replacement key only into `.env`, and keep `.env.example` blank).
3. **Scrub Git history:** Making a new commit that deletes the key **does not remove it from earlier commits in Git history**. Anyone inspecting old commits can still read it. To erase it from all commits:
   - Use [`git filter-repo`](https://github.com/newren/git-filter-repo) (for example, `git filter-repo --replace-text replacements.txt` or `--invert-paths --path <leaked-file>`) or BFG Repo-Cleaner.
   - Force-push the rewritten history (`git push --force --all` and `git push --force --tags`).

---

## Part 2: Freeing Disk Space Safely

**Important:** Always **stop both the FastAPI backend (`uvicorn`) and Streamlit (`streamlit`)** with `Ctrl+C` before deleting `.venv`, `data\chroma`, or model caches so files are not locked or in use.

### Safety Categories Explained
- **Safe to delete and automatically recreated:** Small code/test caches recreated automatically next time Python or `pytest` runs.
- **Safe to delete, but personal/runtime data is lost:** Local meeting vector indexes (`data\chroma`); deleting removes stored Q&A indexes until you re-upload/re-index those meetings.
- **Can be deleted, but will need a large or slow re-download:** Virtual environment packages (`.venv`) and downloaded Whisper/embedding weights; features pause until re-installed or re-downloaded.
- **Do not delete while the app is running or files are in use:** Active temp uploads (`temp_uploads\`), `.venv\`, and `data\chroma\` while FastAPI is running.

### Project & Model Cache Locations (Verified on This Machine)

| Location | Contents | Approx. Size (Observed) | Safety Category | What Is Lost | How It Is Recreated |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ai-meeting-assistant\.venv` | Python 3.12 packages (`torch`, `chromadb`, `faster-whisper`, `streamlit`, `fastapi`, etc.) | ~1,453 MB (~1.45 GB) | Can be deleted; needs re-download/install | Installed Python environment | `uv venv .venv --python 3.12` then `uv pip install -r requirements.txt` |
| `ai-meeting-assistant\backend\__pycache__`, `backend\pipeline\__pycache__`, `frontend\__pycache__`, `tests\__pycache__` | Compiled Python bytecode | ~0.15 MB | Safe to delete; automatically recreated | Nothing | Recreated automatically when Python imports modules |
| `ai-meeting-assistant\.pytest_cache` | `pytest` run metadata | < 0.1 MB | Safe to delete; automatically recreated | Last test run cache | Recreated automatically on next `pytest` run |
| `ai-meeting-assistant\temp_uploads` | Temporary uploaded audio during transcription | 0 MB when idle | Do not delete while running; confirm empty before removing | Any in-flight upload if app is mid-request | Created automatically by FastAPI on startup/upload |
| `ai-meeting-assistant\data\chroma` | Local ChromaDB vector collections (`meeting_<id>`) | ~0.34 MB (grows per indexed meeting) | Safe to delete; personal/runtime data lost | Indexed chunks for RAG Q&A | Re-created on startup; re-index meetings via upload/UI |
| `%USERPROFILE%\.cache\huggingface\hub\models--Systran--faster-whisper-base` | Downloaded `faster-whisper` `base` model weights | ~141 MB | Can be deleted; needs re-download | Offline Whisper `base` cache | Automatically re-downloads (~141 MB) on next transcription |
| `%USERPROFILE%\.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2` | Downloaded `all-MiniLM-L6-v2` embedding model weights | ~87 MB | Can be deleted; needs re-download | Offline embedding cache | Automatically re-downloads (~87 MB) on next Q&A indexing |
| `%LOCALAPPDATA%\uv\cache` | Shared `uv` wheel/package download cache (across `uv` projects) | ~4,710 MB (~4.71 GB) | Can be deleted; slows next package install | Cached `.whl` downloads across `uv` projects | Re-downloaded by `uv` if you reinstall dependencies |

### Safe Windows Cleanup Steps

You can delete any of the folders above manually in **File Explorer** (simplest and safest), or run targeted commands in PowerShell from `ai-meeting-assistant\` **after stopping FastAPI and Streamlit**:

```powershell
# 1. Make sure you are in the project folder
cd c:\Users\manas\Downloads\AI-Video-Assistant--main\ai-meeting-assistant

# 2. Safe, automatically recreated caches
Remove-Item -Recurse -Force .\.pytest_cache -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force .\backend\__pycache__, .\backend\pipeline\__pycache__, .\frontend\__pycache__, .\tests\__pycache__ -ErrorAction SilentlyContinue

# 3. Check temp_uploads is empty (only remove files if no transcription is running)
Get-ChildItem .\temp_uploads

# 4. Optional: remove local RAG vector data (loses indexed Q&A data for past meetings)
# Remove-Item -Recurse -Force .\data\chroma

# 5. Optional: remove .venv (~1.45 GB; recreate later with `uv venv .venv --python 3.12` + `uv pip install -r requirements.txt`)
# Remove-Item -Recurse -Force .\.venv

# 6. Optional: clear uv's shared global package cache (~4.71 GB)
# uv cache clean

# 7. Optional: remove downloaded model weights (~141 MB Whisper + ~87 MB embeddings)
# Remove-Item -Recurse -Force "$env:USERPROFILE\.cache\huggingface\hub\models--Systran--faster-whisper-base"
# Remove-Item -Recurse -Force "$env:USERPROFILE\.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2"
```

