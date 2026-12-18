"""Student mastery tracking, Markdown study-guide export, and progress reset tools."""

import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.tools._errors import build_tool_error
from app.tools.curriculum_tools import VALID_TOPICS

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SLUG_CLEAN_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _connect_mastery_db() -> sqlite3.Connection:
    """Open the SQLite database configured in Settings and ensure the mastery table exists."""
    db_path: Path = get_settings().resolve_sqlite_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS student_concept_mastery (
            student_id TEXT NOT NULL,
            concept_id TEXT NOT NULL,
            understood INTEGER NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (student_id, concept_id)
        )
        """
    )
    return conn


def _slugify(raw: str, fallback: str = "study_guide") -> str:
    """Convert an arbitrary string into a safe filename slug."""
    cleaned = _SLUG_CLEAN_RE.sub("_", raw.strip()).strip("_-").lower()
    return cleaned[:80] if cleaned else fallback


def record_concept_mastery(
    student_id: str,
    concept_id: str,
    understood: bool,
) -> dict[str, Any]:
    """Save whether a student has understood a specific Agentic AI concept.

    Persists per-student concept mastery in SQLite so the tutor can track progress across
    sessions and celebrate completed topics.

    Args:
        student_id: Safe alphanumeric identifier for the student (e.g. "student_01").
        concept_id: Identifier of the concept (e.g. "llm_vs_agent", "tools", "mcp",
            "memory", "multi_agent", or "guardrails").
        understood: True if the student demonstrated understanding, False if needs review.

    Returns:
        A dictionary containing:
            - status (str): "success" or "error".
            - student_id (str): Validated student identifier (when successful).
            - concept_id (str): Recorded concept identifier (when successful).
            - understood (bool): Saved mastery flag (when successful).
            - known_curriculum_topic (bool): Whether concept_id is one of the 6 core topics.
            - mastered_concepts (list[str]): All concepts currently mastered by this student.
            - mastered_count (int): Total mastered concepts for this student.
            - error_message / recovery_hint (str): Populated if status is "error".
    """
    try:
        clean_student = student_id.strip() if isinstance(student_id, str) else ""
        if not _SAFE_ID_RE.match(clean_student):
            return build_tool_error(
                error_message=f"Invalid student_id '{student_id}'.",
                recovery_hint=(
                    "Use a non-empty alphanumeric student_id (1-64 chars, letters, numbers, "
                    "underscores, or hyphens), such as 'student_demo'."
                ),
            )

        clean_concept = concept_id.strip().lower() if isinstance(concept_id, str) else ""
        if not _SAFE_ID_RE.match(clean_concept):
            return build_tool_error(
                error_message=f"Invalid concept_id '{concept_id}'.",
                recovery_hint=(
                    f"Pass a clean concept identifier such as one of: {', '.join(VALID_TOPICS)}."
                ),
            )

        if not isinstance(understood, bool):
            return build_tool_error(
                error_message="Parameter 'understood' must be a boolean (True or False).",
                recovery_hint="Pass understood=True when mastered or understood=False for review.",
            )

        now_iso = datetime.now(UTC).isoformat()
        with _connect_mastery_db() as conn:
            conn.execute(
                """
                INSERT INTO student_concept_mastery (student_id, concept_id, understood, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(student_id, concept_id) DO UPDATE SET
                    understood = excluded.understood,
                    updated_at = excluded.updated_at
                """,
                (clean_student, clean_concept, int(understood), now_iso),
            )
            cursor = conn.execute(
                """
                SELECT concept_id
                FROM student_concept_mastery
                WHERE student_id = ? AND understood = 1
                ORDER BY concept_id ASC
                """,
                (clean_student,),
            )
            mastered_concepts = [row[0] for row in cursor.fetchall()]

        return {
            "status": "success",
            "student_id": clean_student,
            "concept_id": clean_concept,
            "understood": understood,
            "known_curriculum_topic": clean_concept in VALID_TOPICS,
            "mastered_concepts": mastered_concepts,
            "mastered_count": len(mastered_concepts),
        }
    except Exception as exc:
        return build_tool_error(
            error_message=f"Failed to record concept mastery: {exc}",
            recovery_hint=(
                "Verify student_id and concept_id are valid strings and understood is a boolean."
            ),
        )


def export_study_guide(
    student_id: str,
    title: str,
    summary_markdown: str,
    mermaid_code: str,
) -> dict[str, Any]:
    """Export a personalized Markdown study guide with an embedded Mermaid diagram.

    Intended to be gated by Human-in-the-Loop confirmation before writing files to disk.

    Args:
        student_id: Safe alphanumeric identifier for the student owning the study guide.
        title: Human-readable title placed at the top of the study guide.
        summary_markdown: Concise, jargon-free Markdown lesson notes and analogies.
        mermaid_code: Validated Mermaid diagram code to embed in the study guide.

    Returns:
        A dictionary containing:
            - status (str): "success" or "error".
            - student_id (str): Student identifier (when successful).
            - title (str): Study guide title (when successful).
            - file_path (str): Relative or configured path to the written Markdown file.
            - bytes_written (int): Size of the exported Markdown file in bytes.
            - error_message / recovery_hint (str): Populated if status is "error".
    """
    try:
        clean_student = student_id.strip() if isinstance(student_id, str) else ""
        if not _SAFE_ID_RE.match(clean_student):
            return build_tool_error(
                error_message=f"Invalid student_id '{student_id}'.",
                recovery_hint="Provide an alphanumeric student_id (letters, digits, '_', '-').",
            )

        clean_title = title.strip() if isinstance(title, str) else ""
        if not clean_title:
            return build_tool_error(
                error_message="Study guide title cannot be empty.",
                recovery_hint="Pass a clear title such as 'Agent Tools Study Guide'.",
            )

        clean_summary = summary_markdown.strip() if isinstance(summary_markdown, str) else ""
        if not clean_summary:
            return build_tool_error(
                error_message="summary_markdown cannot be empty.",
                recovery_hint="Include a short analogy and 2-3 bullet points in summary_markdown.",
            )

        clean_mermaid = mermaid_code.strip() if isinstance(mermaid_code, str) else ""
        if not clean_mermaid:
            return build_tool_error(
                error_message="mermaid_code cannot be empty.",
                recovery_hint="Generate diagram syntax with build_simple_diagram first.",
            )

        # Strip accidental outer ```mermaid fences so we render a single clean code block.
        if clean_mermaid.startswith("```"):
            lines = clean_mermaid.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            clean_mermaid = "\n".join(lines).strip()

        exports_root = get_settings().EXPORTS_DIR.resolve()
        student_dir = (exports_root / clean_student).resolve()
        if not student_dir.is_relative_to(exports_root):
            return build_tool_error(
                error_message="Unsafe export path detected.",
                recovery_hint="Use a simple alphanumeric student_id without path separators.",
            )

        student_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{_slugify(clean_title)}.md"
        target_path = (student_dir / filename).resolve()
        if not target_path.is_relative_to(student_dir):
            return build_tool_error(
                error_message="Unsafe study guide filename detected.",
                recovery_hint="Use plain words for the study guide title.",
            )

        document = (
            f"# {clean_title}\n\n"
            f"_Student:_ `{clean_student}`\n\n"
            f"## Key Takeaways\n\n"
            f"{clean_summary}\n\n"
            f"## Visual Diagram\n\n"
            f"```mermaid\n{clean_mermaid}\n```\n"
        )
        encoded = document.encode("utf-8")
        target_path.write_bytes(encoded)

        return {
            "status": "success",
            "student_id": clean_student,
            "title": clean_title,
            "file_path": str(target_path),
            "bytes_written": len(encoded),
        }
    except Exception as exc:
        return build_tool_error(
            error_message=f"Failed to export study guide: {exc}",
            recovery_hint=(
                "Ensure student_id, title, summary_markdown, and mermaid_code "
                "are non-empty strings."
            ),
        )


def reset_learning_progress(student_id: str) -> dict[str, Any]:
    """Clear all recorded concept mastery records for a student.

    Destructive state-reset action intended to be gated by Human-in-the-Loop confirmation.

    Args:
        student_id: Safe alphanumeric identifier for the student whose progress will be cleared.

    Returns:
        A dictionary containing:
            - status (str): "success" or "error".
            - student_id (str): Student identifier whose records were cleared (when successful).
            - deleted_records (int): Number of concept mastery entries removed (when successful).
            - message (str): Confirmation summary (when successful).
            - error_message / recovery_hint (str): Populated if status is "error".
    """
    try:
        clean_student = student_id.strip() if isinstance(student_id, str) else ""
        if not _SAFE_ID_RE.match(clean_student):
            return build_tool_error(
                error_message=f"Invalid student_id '{student_id}'.",
                recovery_hint=(
                    "Pass a valid alphanumeric student_id (letters, digits, '_', '-') "
                    "to reset_learning_progress."
                ),
            )

        with _connect_mastery_db() as conn:
            cursor = conn.execute(
                "DELETE FROM student_concept_mastery WHERE student_id = ?",
                (clean_student,),
            )
            deleted_records = cursor.rowcount if cursor.rowcount is not None else 0

        return {
            "status": "success",
            "student_id": clean_student,
            "deleted_records": deleted_records,
            "message": (
                f"Cleared {deleted_records} mastery record(s) for student '{clean_student}'."
            ),
        }
    except Exception as exc:
        return build_tool_error(
            error_message=f"Failed to reset learning progress: {exc}",
            recovery_hint="Verify student_id is a valid alphanumeric identifier and retry.",
        )
