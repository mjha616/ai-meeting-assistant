"""Streamlit frontend for the AI Meeting Assistant.

Note: This file never imports AI models or reads API keys. It communicates
strictly with the FastAPI backend over HTTP.
"""

import os
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="AI Meeting Assistant",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_state() -> None:
    defaults = {
        "transcript_result": None,
        "analysis_result": None,
        "rag_ready": False,
        "rag_warning": None,
        "chat_history": [],
        "export_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_meeting_state() -> None:
    st.session_state.transcript_result = None
    st.session_state.analysis_result = None
    st.session_state.rag_ready = False
    st.session_state.rag_warning = None
    st.session_state.chat_history = []
    st.session_state.export_result = None


def _extract_error_detail(response: requests.Response) -> str:
    try:
        return str(response.json().get("detail", response.text))
    except ValueError:
        return f"Unexpected server response (status {response.status_code})."


def _parse_download_filename(content_disposition: str | None, fallback: str) -> str:
    if not content_disposition:
        return fallback
    marker = 'filename="'
    if marker in content_disposition:
        after = content_disposition.split(marker, 1)[1]
        return after.split('"', 1)[0] or fallback
    return fallback


def _fetch_backend_health() -> tuple[dict | None, str | None]:
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=3)
        if resp.ok:
            return resp.json(), None
        return None, f"Backend returned status {resp.status_code}."
    except requests.RequestException:
        return None, "Cannot connect to backend service."


_init_state()
health, health_err = _fetch_backend_health()
max_mb = health.get("max_audio_size_mb", 25) if health else 25

# ─── Header ─────────────────────────────────────────────────────────────────────
st.title("AI Meeting Assistant")
st.caption("Turn meeting recordings into structured notes, grounded Q&A, and shareable text reports.")

# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.subheader("System Status")
    if health:
        st.success("Backend connected")
        st.write(f"**Transcription:** Local Whisper (`{health['whisper_model']}`)")
        provider_label = "Groq Free Tier" if health["llm_provider"] == "groq" else "Local Ollama"
        st.write(f"**AI Provider:** {provider_label} (`{health['llm_model']}`)")
        if health["llm_configured"]:
            st.write("**AI Readiness:** Ready")
        else:
            st.warning("AI key missing in backend `.env`. Transcription works; notes & Q&A require configuration.")
        st.caption(f"Upload limit: {max_mb} MB")
    else:
        st.error(health_err or "Backend unavailable")
        st.info("Start the FastAPI backend first:\n`uvicorn backend.main:app --reload`")

    if st.session_state.transcript_result:
        st.divider()
        mtg = st.session_state.transcript_result
        st.subheader("Current Meeting")
        st.write(f"**File:** {mtg['filename']}")
        st.write(f"**Duration:** {mtg['duration_seconds']} s")
        st.write(f"**Language:** {mtg['detected_language'].upper()}")
        if st.button("Start New Meeting", use_container_width=True):
            _reset_meeting_state()
            st.rerun()

    st.divider()
    st.subheader("Privacy & Quotas")
    if health and health.get("llm_provider") == "ollama":
        st.caption("Audio transcription, embeddings, and AI notes all run locally on your machine.")
    else:
        st.caption(
            "Audio transcription and embeddings run locally. Transcript text is sent to Groq "
            "only when generating notes or answering Q&A."
        )

# ─── Upload & Transcription Card ────────────────────────────────────────────────
with st.container(border=True):
    st.subheader("Upload Meeting Recording")
    up_col, lang_col = st.columns([3, 1])

    with up_col:
        uploaded_file = st.file_uploader(
            "Choose an audio file",
            type=["wav", "mp3", "m4a", "ogg", "flac", "webm"],
            help=f"Supported formats: WAV, MP3, M4A, OGG, FLAC, WEBM (max {max_mb} MB).",
        )
    with lang_col:
        language = st.selectbox(
            "Spoken language",
            options=["en"],
            format_func=lambda code: "English (Local Whisper)" if code == "en" else code,
        )

    transcribe_disabled = uploaded_file is None or health is None
    if st.button("Transcribe Audio", type="primary", disabled=transcribe_disabled):
        if uploaded_file is not None:
            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    "application/octet-stream",
                )
            }
            data = {"language": language}

            with st.status("Processing audio...", expanded=True) as status_box:
                st.write("1/2 Transcribing speech locally with Whisper...")
                try:
                    response = requests.post(
                        f"{BACKEND_URL}/api/meetings/transcribe",
                        files=files,
                        data=data,
                        timeout=300,
                    )
                    if not response.ok:
                        err_msg = _extract_error_detail(response)
                        status_box.update(label="Transcription failed", state="error")
                        st.error(f"Could not transcribe audio: {err_msg}")
                    else:
                        transcript_data = response.json()
                        st.session_state.transcript_result = transcript_data
                        st.session_state.analysis_result = None
                        st.session_state.rag_ready = False
                        st.session_state.rag_warning = None
                        st.session_state.chat_history = []
                        st.session_state.export_result = None

                        if transcript_data["transcript"].strip():
                            st.write("2/2 Preparing transcript for Q&A...")
                            idx_resp = requests.post(
                                f"{BACKEND_URL}/api/meetings/index",
                                json={
                                    "meeting_id": transcript_data["meeting_id"],
                                    "transcript": transcript_data["transcript"],
                                },
                                timeout=120,
                            )
                            if idx_resp.ok:
                                st.session_state.rag_ready = True
                            else:
                                st.session_state.rag_warning = _extract_error_detail(idx_resp)
                        status_box.update(label="Audio ready!", state="complete", expanded=False)
                        st.rerun()
                except requests.ConnectionError:
                    status_box.update(label="Connection error", state="error")
                    st.error("Lost connection to the backend server. Verify FastAPI is running.")
                except requests.Timeout:
                    status_box.update(label="Request timed out", state="error")
                    st.error("Audio processing timed out. Try a shorter recording.")

# ─── Empty State (before first upload) ──────────────────────────────────────────
result = st.session_state.transcript_result
if not result:
    st.markdown("### How It Works")
    step1, step2, step3 = st.columns(3)
    with step1:
        with st.container(border=True):
            st.markdown("**1. Local Transcription**")
            st.caption("Upload an English meeting recording. Whisper transcribes it locally without sending audio files externally.")
    with step2:
        with st.container(border=True):
            st.markdown("**2. Structured Notes**")
            st.caption("Generate a concise title, bullet summary, action items (owner & deadline), decisions, and open questions.")
    with step3:
        with st.container(border=True):
            st.markdown("**3. Grounded Q&A & Export**")
            st.caption("Ask follow-up questions backed by retrieved transcript excerpts and download a clean `.txt` report.")
    st.stop()

# ─── Loaded Meeting Workspace ───────────────────────────────────────────────────
has_speech = bool(result["transcript"].strip())
word_count = len(result["transcript"].split()) if has_speech else 0

m1, m2, m3 = st.columns(3)
m1.metric("Duration", f"{result['duration_seconds']} s")
m2.metric("Detected Language", result["detected_language"].upper())
m3.metric("Transcript Words", word_count)

if not has_speech:
    st.warning("Transcription finished, but no spoken words were detected in this recording. Try another audio file.")
    st.stop()

tab_notes, tab_qa, tab_transcript, tab_export = st.tabs(
    ["Meeting Notes", "Ask Questions", "Full Transcript", "Export (.txt)"]
)

# ── Tab 1: Structured Meeting Notes ─────────────────────────────────────────────
with tab_notes:
    analysis = st.session_state.analysis_result
    if not analysis:
        with st.container(border=True):
            st.markdown("**Ready to summarize this meeting**")
            st.caption(
                "Extracts a meeting title, bullet summary, action items with owners/deadlines, "
                "key decisions, and unresolved questions."
            )
            if health and not health["llm_configured"]:
                st.warning("Configure `GROQ_API_KEY` (or switch to `LLM_PROVIDER=ollama`) in backend `.env` first.")

            if st.button("Generate Meeting Notes", type="primary"):
                with st.spinner("Analyzing transcript in chunks..."):
                    try:
                        analyze_resp = requests.post(
                            f"{BACKEND_URL}/api/meetings/analyze",
                            json={
                                "meeting_id": result["meeting_id"],
                                "transcript": result["transcript"],
                            },
                            timeout=180,
                        )
                        if analyze_resp.ok:
                            st.session_state.analysis_result = analyze_resp.json()
                            st.session_state.export_result = None
                            st.rerun()
                        else:
                            st.error(_extract_error_detail(analyze_resp))
                    except requests.ConnectionError:
                        st.error("Could not reach the backend server.")
                    except requests.Timeout:
                        st.error("Analysis timed out. Please try again.")
    else:
        header_col, regen_col = st.columns([4, 1])
        with header_col:
            st.subheader(analysis["title"])
        with regen_col:
            if st.button("Regenerate Notes", use_container_width=True):
                with st.spinner("Refreshing meeting notes..."):
                    try:
                        analyze_resp = requests.post(
                            f"{BACKEND_URL}/api/meetings/analyze",
                            json={
                                "meeting_id": result["meeting_id"],
                                "transcript": result["transcript"],
                            },
                            timeout=180,
                        )
                        if analyze_resp.ok:
                            st.session_state.analysis_result = analyze_resp.json()
                            st.session_state.export_result = None
                            st.rerun()
                        else:
                            st.error(_extract_error_detail(analyze_resp))
                    except requests.RequestException:
                        st.error("Could not refresh notes right now.")

        with st.container(border=True):
            st.markdown("#### Summary")
            st.markdown(analysis["summary"])

        st.markdown("#### Action Items")
        if analysis["action_items"]:
            st.dataframe(
                [
                    {
                        "Task": item["task"],
                        "Owner": item["owner"],
                        "Deadline": item["deadline"],
                    }
                    for item in analysis["action_items"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No explicit action items were found in this transcript.")

        dec_col, q_col = st.columns(2)
        with dec_col:
            with st.container(border=True):
                st.markdown("#### Key Decisions")
                if analysis["key_decisions"]:
                    for idx, decision in enumerate(analysis["key_decisions"], start=1):
                        st.markdown(f"{idx}. {decision}")
                else:
                    st.info("No key decisions were recorded.")

        with q_col:
            with st.container(border=True):
                st.markdown("#### Open Questions")
                if analysis["open_questions"]:
                    for idx, open_q in enumerate(analysis["open_questions"], start=1):
                        st.markdown(f"{idx}. {open_q}")
                else:
                    st.info("No open questions were recorded.")

# ── Tab 2: Grounded Q&A ─────────────────────────────────────────────────────────
with tab_qa:
    if not st.session_state.rag_ready:
        if st.session_state.rag_warning:
            st.warning(f"Q&A preparation had an issue: {st.session_state.rag_warning}")
        else:
            st.info("Transcript Q&A index is not ready yet.")

        if st.button("Retry Q&A Preparation", type="primary"):
            with st.spinner("Preparing transcript excerpts..."):
                try:
                    idx_resp = requests.post(
                        f"{BACKEND_URL}/api/meetings/index",
                        json={
                            "meeting_id": result["meeting_id"],
                            "transcript": result["transcript"],
                        },
                        timeout=120,
                    )
                    if idx_resp.ok:
                        st.session_state.rag_ready = True
                        st.session_state.rag_warning = None
                        st.rerun()
                    else:
                        st.error(_extract_error_detail(idx_resp))
                except requests.RequestException:
                    st.error("Could not connect to the backend server.")
    else:
        if not st.session_state.chat_history:
            st.info(
                "Ask a question about this meeting. Examples: "
                '"What deadlines were mentioned?", "Who owns the next steps?", or "What was decided?"'
            )
        else:
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    if msg["role"] == "assistant" and msg.get("sources"):
                        with st.expander("View supporting transcript excerpts"):
                            for idx, src in enumerate(msg["sources"], start=1):
                                st.markdown(f"**Excerpt {idx} (Chunk {src['chunk_index']})**")
                                st.caption(src["text"])

        with st.form("qa_form", clear_on_submit=True):
            q_input_col, q_btn_col = st.columns([5, 1])
            with q_input_col:
                user_question = st.text_input(
                    "Ask a question",
                    placeholder="Ask anything discussed in this meeting...",
                    label_visibility="collapsed",
                )
            with q_btn_col:
                submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

        if submitted and user_question.strip():
            clean_q = user_question.strip()
            with st.spinner("Searching transcript and generating answer..."):
                try:
                    ask_resp = requests.post(
                        f"{BACKEND_URL}/api/meetings/ask",
                        json={"meeting_id": result["meeting_id"], "question": clean_q, "top_k": 4},
                        timeout=120,
                    )
                    st.session_state.chat_history.append({"role": "user", "content": clean_q})
                    st.session_state.export_result = None
                    if ask_resp.ok:
                        ask_data = ask_resp.json()
                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": ask_data["answer"],
                                "sources": ask_data.get("sources", []),
                            }
                        )
                    else:
                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": f"Unable to answer right now: {_extract_error_detail(ask_resp)}",
                                "sources": [],
                            }
                        )
                    st.rerun()
                except requests.ConnectionError:
                    st.error("Lost connection to the backend server.")
                except requests.Timeout:
                    st.error("The Q&A request timed out. Please try again.")

        if st.session_state.chat_history:
            if st.button("Clear Conversation"):
                st.session_state.chat_history = []
                st.session_state.export_result = None
                st.rerun()

# ── Tab 3: Full Transcript ──────────────────────────────────────────────────────
with tab_transcript:
    st.subheader("Meeting Transcript")
    st.text_area(
        "Transcript text",
        value=result["transcript"],
        height=380,
        label_visibility="collapsed",
    )

# ── Tab 4: Plain-Text Export ────────────────────────────────────────────────────
with tab_export:
    analysis = st.session_state.analysis_result
    st.subheader("Export Plain-Text Report (.txt)")
    if analysis:
        st.write("Includes the meeting title, summary, action items, decisions, open questions, Q&A log, and full transcript.")
    else:
        st.info("Notes have not been generated yet. Exporting now will include the transcript (and any Q&A log).")

    if st.button("Generate .txt Report", type="primary"):
        export_payload = {
            "meeting_id": result["meeting_id"],
            "transcript": result["transcript"],
            "title": analysis["title"] if analysis else None,
            "summary": analysis["summary"] if analysis else None,
            "action_items": analysis["action_items"] if analysis else [],
            "key_decisions": analysis["key_decisions"] if analysis else [],
            "open_questions": analysis["open_questions"] if analysis else [],
            "qa_history": [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.chat_history
            ],
            "filename": result.get("filename"),
            "language": result.get("detected_language"),
            "duration_seconds": result.get("duration_seconds"),
        }
        with st.spinner("Formatting plain-text report..."):
            try:
                exp_resp = requests.post(
                    f"{BACKEND_URL}/api/meetings/export/txt",
                    json=export_payload,
                    timeout=30,
                )
                if exp_resp.ok:
                    dl_name = _parse_download_filename(
                        exp_resp.headers.get("content-disposition"),
                        f"meeting_{result['meeting_id']}.txt",
                    )
                    st.session_state.export_result = {
                        "filename": dl_name,
                        "content": exp_resp.text,
                    }
                    st.success("Report ready for download!")
                else:
                    st.error(_extract_error_detail(exp_resp))
            except requests.RequestException:
                st.error("Could not connect to the backend server to build the export.")

    export_data = st.session_state.export_result
    if export_data:
        st.download_button(
            label=f"Download {export_data['filename']}",
            data=export_data["content"].encode("utf-8"),
            file_name=export_data["filename"],
            mime="text/plain",
            type="primary",
        )
        with st.expander("Preview Report", expanded=False):
            st.text_area(
                "TXT Export Preview",
                value=export_data["content"],
                height=260,
                label_visibility="collapsed",
            )
