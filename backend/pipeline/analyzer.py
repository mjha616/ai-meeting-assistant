"""Meeting transcript analysis: chunking, map-reduce summary, title, and extraction.

Prompts are kept in one place at the top so beginners can read and tune them easily.
"""

import json
import re

from backend.config import ANALYSIS_CHUNK_CHARS, ANALYSIS_CHUNK_OVERLAP
from backend.pipeline.llm_provider import generate_text

# ---------------------------------------------------------------------------
# Prompts (kept visible and explicit so behavior is easy to inspect & adjust)
# ---------------------------------------------------------------------------

SINGLE_SUMMARY_PROMPT = (
    "You are an accurate meeting assistant. Summarize the meeting transcript below "
    "in 4 to 7 concise markdown bullet points. Only state facts explicitly discussed "
    "in the transcript. Do not invent names, dates, or outcomes."
)

MAP_SUMMARY_PROMPT = (
    "You are an accurate meeting assistant. Summarize this section of a meeting "
    "transcript concisely in 3 to 5 bullet points. Only include facts explicitly stated "
    "in this excerpt."
)

REDUCE_SUMMARY_PROMPT = (
    "You are an accurate meeting assistant. Combine the partial section summaries "
    "below into one clear, non-repetitive meeting summary of 5 to 8 markdown bullet "
    "points. Do not add information that is not in the partial summaries."
)

TITLE_PROMPT = (
    "Generate a short, professional meeting title (maximum 8 words) based only on "
    "the meeting summary below. Return only the title text without quotes."
)

INSIGHTS_JSON_PROMPT = (
    "You are a precise meeting analyst. From ONLY the meeting transcript excerpt below, "
    "extract:\n"
    "1. action_items: tasks people agreed or were assigned to do. Each item must be an "
    'object with keys "task", "owner", and "deadline". If an owner or deadline is not '
    'explicitly stated, write "Not specified".\n'
    "2. key_decisions: list of concrete decisions agreed upon.\n"
    "3. open_questions: list of unresolved questions or follow-up topics.\n\n"
    "Rules:\n"
    "- Never invent owners, deadlines, decisions, or tasks.\n"
    "- If a category has no items in this excerpt, return an empty list [].\n"
    "- Return ONLY valid JSON matching this exact shape:\n"
    '{"action_items": [{"task": "...", "owner": "Not specified", "deadline": "Not specified"}], '
    '"key_decisions": ["..."], "open_questions": ["..."]}'
)


# ---------------------------------------------------------------------------
# Chunking & JSON parsing helpers
# ---------------------------------------------------------------------------

def split_text_into_chunks(
    text: str,
    chunk_size: int = ANALYSIS_CHUNK_CHARS,
    overlap: int = ANALYSIS_CHUNK_OVERLAP,
) -> list[str]:
    """Split long transcripts into overlapping chunks without cutting words in half.

    Chunking keeps each LLM request under free-tier token-per-minute limits (e.g.,
    Groq's 8,000 TPM cap) instead of sending one giant transcript repeatedly.
    """
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)
    safe_overlap = min(overlap, chunk_size // 3)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on whitespace so we do not slice mid-word
            split_at = cleaned.rfind(" ", start + chunk_size // 2, end)
            if split_at > start:
                end = split_at

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - safe_overlap, start + 1)

    return chunks


def _parse_insights_json(raw_response: str) -> dict:
    """Safely parse the JSON insights returned by the LLM."""
    empty_result = {"action_items": [], "key_decisions": [], "open_questions": []}
    if not raw_response or not raw_response.strip():
        return empty_result

    text = raw_response.strip()
    # Strip markdown ```json ... ``` wrappers if the model includes them
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace_match:
            text = brace_match.group(0)

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return empty_result

    if not isinstance(parsed, dict):
        return empty_result

    clean_actions: list[dict[str, str]] = []
    for item in parsed.get("action_items", []) or []:
        if isinstance(item, dict) and str(item.get("task", "")).strip():
            clean_actions.append(
                {
                    "task": str(item["task"]).strip(),
                    "owner": str(item.get("owner") or "").strip() or "Not specified",
                    "deadline": str(item.get("deadline") or "").strip() or "Not specified",
                }
            )
        elif isinstance(item, str) and item.strip():
            clean_actions.append(
                {"task": item.strip(), "owner": "Not specified", "deadline": "Not specified"}
            )

    clean_decisions = [
        str(d).strip() for d in (parsed.get("key_decisions", []) or []) if str(d).strip()
    ]
    clean_questions = [
        str(q).strip() for q in (parsed.get("open_questions", []) or []) if str(q).strip()
    ]

    return {
        "action_items": clean_actions,
        "key_decisions": clean_decisions,
        "open_questions": clean_questions,
    }


def _deduplicate_strings(items: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        key = item.lower().strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _deduplicate_action_items(items: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    unique: list[dict[str, str]] = []
    for item in items:
        key = item["task"].lower().strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


# ---------------------------------------------------------------------------
# Public analysis functions
# ---------------------------------------------------------------------------

def summarize_chunks(chunks: list[str]) -> str:
    """Summarize transcript chunks using single-pass or map-reduce."""
    if len(chunks) == 1:
        return generate_text(SINGLE_SUMMARY_PROMPT, chunks[0], temperature=0.2, max_tokens=600)

    partial_summaries = [
        generate_text(MAP_SUMMARY_PROMPT, chunk, temperature=0.2, max_tokens=400)
        for chunk in chunks
    ]
    combined_partials = "\n\n".join(
        f"Section {i + 1}:\n{summary}" for i, summary in enumerate(partial_summaries)
    )
    return generate_text(REDUCE_SUMMARY_PROMPT, combined_partials, temperature=0.2, max_tokens=700)


def extract_insights_from_chunks(chunks: list[str]) -> dict:
    """Extract action items, key decisions, and open questions across all chunks."""
    all_actions: list[dict[str, str]] = []
    all_decisions: list[str] = []
    all_questions: list[str] = []

    for chunk in chunks:
        raw_json = generate_text(INSIGHTS_JSON_PROMPT, chunk, temperature=0.1, max_tokens=700)
        parsed = _parse_insights_json(raw_json)
        all_actions.extend(parsed["action_items"])
        all_decisions.extend(parsed["key_decisions"])
        all_questions.extend(parsed["open_questions"])

    return {
        "action_items": _deduplicate_action_items(all_actions),
        "key_decisions": _deduplicate_strings(all_decisions),
        "open_questions": _deduplicate_strings(all_questions),
    }


def generate_title_from_summary(summary: str) -> str:
    """Generate a concise meeting title from the summary (saves tokens on long meetings)."""
    title = generate_text(TITLE_PROMPT, summary, temperature=0.2, max_tokens=40)
    return title.strip().strip('"').strip("'") or "Meeting Notes"


def analyze_transcript(transcript: str) -> dict:
    """Run the full analysis pipeline on a meeting transcript."""
    cleaned = transcript.strip()
    if not cleaned:
        raise ValueError("Transcript is empty. Transcribe audio with speech before analyzing.")

    chunks = split_text_into_chunks(cleaned)
    summary = summarize_chunks(chunks)
    insights = extract_insights_from_chunks(chunks)
    title = generate_title_from_summary(summary)

    return {
        "title": title,
        "summary": summary,
        "action_items": insights["action_items"],
        "key_decisions": insights["key_decisions"],
        "open_questions": insights["open_questions"],
        "chunk_count": len(chunks),
    }

