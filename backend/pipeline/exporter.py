"""Plain-text (.txt) meeting report formatter and safe filename builder."""

import re
from typing import Sequence


def build_export_filename(title: str | None, meeting_id: str) -> str:
    """Build a safe downloadable .txt filename without path-traversal characters."""
    raw_title = (title or "meeting_notes").strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "_", raw_title).strip("_")[:48] or "meeting_notes"
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", meeting_id.strip())[:16] or "report"
    return f"{slug}_{safe_id}.txt"


def format_meeting_report_txt(
    *,
    meeting_id: str,
    transcript: str,
    title: str | None = None,
    summary: str | None = None,
    action_items: Sequence[dict] | None = None,
    key_decisions: Sequence[str] | None = None,
    open_questions: Sequence[str] | None = None,
    qa_history: Sequence[dict] | None = None,
    filename: str | None = None,
    language: str | None = None,
    duration_seconds: float | None = None,
) -> str:
    """Format meeting notes, optional Q&A, and transcript into readable plain text."""
    lines: list[str] = []
    report_title = (title or "Meeting Notes").strip()

    lines.append("=" * 60)
    lines.append(report_title)
    lines.append("=" * 60)
    lines.append(f"Meeting ID: {meeting_id}")
    if filename:
        lines.append(f"Source File: {filename}")
    if language:
        lines.append(f"Language: {language}")
    if duration_seconds is not None:
        lines.append(f"Duration: {duration_seconds} s")
    lines.append("")

    if summary and summary.strip():
        lines.append("SUMMARY")
        lines.append("-" * 60)
        lines.append(summary.strip())
        lines.append("")

    lines.append("ACTION ITEMS")
    lines.append("-" * 60)
    if action_items:
        for idx, item in enumerate(action_items, start=1):
            task = str(item.get("task", "")).strip()
            owner = str(item.get("owner") or "Not specified").strip() or "Not specified"
            deadline = str(item.get("deadline") or "Not specified").strip() or "Not specified"
            lines.append(f"{idx}. {task}")
            lines.append(f"   Owner: {owner} | Deadline: {deadline}")
    else:
        lines.append("No action items recorded.")
    lines.append("")

    lines.append("KEY DECISIONS")
    lines.append("-" * 60)
    if key_decisions:
        for idx, decision in enumerate(key_decisions, start=1):
            lines.append(f"{idx}. {str(decision).strip()}")
    else:
        lines.append("No key decisions recorded.")
    lines.append("")

    lines.append("OPEN QUESTIONS")
    lines.append("-" * 60)
    if open_questions:
        for idx, question in enumerate(open_questions, start=1):
            lines.append(f"{idx}. {str(question).strip()}")
    else:
        lines.append("No open questions recorded.")
    lines.append("")

    if qa_history:
        lines.append("Q&A LOG")
        lines.append("-" * 60)
        for msg in qa_history:
            role = "User" if msg.get("role") == "user" else "Assistant"
            content = str(msg.get("content", "")).strip()
            if content:
                lines.append(f"{role}: {content}")
        lines.append("")

    lines.append("FULL TRANSCRIPT")
    lines.append("-" * 60)
    lines.append(transcript.strip())
    lines.append("")

    return "\n".join(lines)

