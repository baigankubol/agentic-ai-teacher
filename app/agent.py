"""Multi-agent ADK pipeline, App compaction config, and async memory consolidation."""

from __future__ import annotations

import asyncio
import re
import sqlite3
from datetime import UTC, datetime
from typing import Any

import structlog
from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps.app import App, EventsCompactionConfig, ResumabilityConfig
from google.adk.tools import FunctionTool, exit_loop

import app.services as services_module
from app.config import get_settings
from app.plugins import (
    AgentOpsPlugin,
    after_tool_telemetry_callback,
    before_model_guardrail_callback,
    before_tool_guardrail_callback,
    build_generate_content_config,
    on_tool_error_recovery_callback,
)
from app.prompts import (
    CLARITY_CRITIC_INSTRUCTION,
    CONCEPT_EXPLAINER_INSTRUCTION,
    COORDINATOR_INSTRUCTION,
    DIAGRAM_ARCHITECT_INSTRUCTION,
    PROGRESS_AND_EXPORT_INSTRUCTION,
)
from app.telemetry import configure_telemetry
from app.tools import (
    build_simple_diagram,
    check_readability_and_jargon,
    export_study_guide,
    lookup_agentic_concept,
    record_concept_mastery,
    reset_learning_progress,
)

logger = structlog.get_logger(__name__)

# Strong references to off-path background tasks so GC never drops in-flight consolidations.
_BACKGROUND_MEMORY_TASKS: set[asyncio.Task[None]] = set()
_SAFE_USER_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _sanitize_student_id(raw_user_id: str | None) -> str:
    """Normalize user_id into a safe student identifier for SQLite lookups."""
    if raw_user_id and _SAFE_USER_RE.match(raw_user_id.strip()):
        return raw_user_id.strip()
    return "default_student"


def _fetch_mastered_concepts_sync(student_id: str) -> list[str]:
    """Read mastered concepts for a student from the local SQLite mastery table."""
    db_path = get_settings().resolve_sqlite_path()
    if not db_path.exists():
        return []
    try:
        with sqlite3.connect(str(db_path)) as conn:
            cursor = conn.execute(
                """
                SELECT name FROM sqlite_master
                WHERE type = 'table' AND name = 'student_concept_mastery'
                """
            )
            if cursor.fetchone() is None:
                return []
            rows = conn.execute(
                """
                SELECT concept_id
                FROM student_concept_mastery
                WHERE student_id = ? AND understood = 1
                ORDER BY concept_id ASC
                """,
                (student_id,),
            ).fetchall()
            return [str(row[0]) for row in rows]
    except Exception as exc:
        logger.warning("mastered_concepts_lookup_failed", student_id=student_id, reason=str(exc))
        return []


def _persist_learned_summary_sync(
    student_id: str,
    learned_concepts: str,
    latest_summary: str,
) -> None:
    """Persist a compact learned-concept summary record off-path in SQLite."""
    db_path = get_settings().resolve_sqlite_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(UTC).isoformat()
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS student_learning_summaries (
                student_id TEXT PRIMARY KEY,
                learned_concepts TEXT NOT NULL,
                latest_summary TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO student_learning_summaries (
                student_id, learned_concepts, latest_summary, updated_at
            )
            VALUES (?, ?, ?, ?)
            ON CONFLICT(student_id) DO UPDATE SET
                learned_concepts = excluded.learned_concepts,
                latest_summary = excluded.latest_summary,
                updated_at = excluded.updated_at
            """,
            (student_id, learned_concepts, latest_summary[:1000], now_iso),
        )


async def _consolidate_memory_background(
    session: Any,
    student_id: str,
    learned_concepts: str,
    latest_summary: str,
) -> None:
    """Background task persisting ADK session memory and learned-concept summaries."""
    try:
        active_memory_service = services_module.memory_service
        if session is not None and hasattr(active_memory_service, "add_session_to_memory"):
            await active_memory_service.add_session_to_memory(session)

        await asyncio.to_thread(
            _persist_learned_summary_sync,
            student_id,
            learned_concepts,
            latest_summary,
        )
        logger.info(
            "async_memory_consolidation_completed",
            student_id=student_id,
            session_id=getattr(session, "id", None),
        )
    except Exception as exc:
        logger.warning(
            "async_memory_consolidation_failed",
            student_id=student_id,
            reason=str(exc),
        )


def hydrate_tutor_session_state(callback_context: CallbackContext) -> None:
    """Populate default student_level and learned_concepts state before agent execution."""
    state = callback_context.state
    if not state.get("student_level"):
        state["student_level"] = "middle_school"

    student_id = _sanitize_student_id(getattr(callback_context, "user_id", None))
    mastered = _fetch_mastered_concepts_sync(student_id)
    if mastered:
        state["learned_concepts"] = ", ".join(mastered)
    elif "learned_concepts" not in state:
        state["learned_concepts"] = "none yet"


def ensure_pipeline_state_keys(callback_context: CallbackContext) -> None:
    """Ensure draft_explanation and mermaid_code keys exist for explicit state templating."""
    state = callback_context.state
    if "draft_explanation" not in state:
        state["draft_explanation"] = ""
    if "mermaid_code" not in state:
        state["mermaid_code"] = ""


def schedule_memory_consolidation(callback_context: CallbackContext) -> None:
    """Schedule non-blocking off-path session memory and mastery summary consolidation.

    Uses `asyncio.create_task(...)` so long-term memory indexing and SQLite summary writes
    never add latency to the student's active response turn.
    """
    try:
        session = getattr(callback_context, "session", None)
        raw_user_id = getattr(callback_context, "user_id", None) or getattr(
            session, "user_id", None
        )
        student_id = _sanitize_student_id(raw_user_id)

        mastered = _fetch_mastered_concepts_sync(student_id)
        learned_str = ", ".join(mastered) if mastered else str(
            callback_context.state.get("learned_concepts", "none yet")
        )
        callback_context.state["learned_concepts"] = learned_str
        latest_summary = str(callback_context.state.get("draft_explanation", ""))

        task = asyncio.create_task(
            _consolidate_memory_background(
                session=session,
                student_id=student_id,
                learned_concepts=learned_str,
                latest_summary=latest_summary,
            ),
            name=f"consolidate_memory_{student_id}",
        )
        _BACKGROUND_MEMORY_TASKS.add(task)
        task.add_done_callback(_BACKGROUND_MEMORY_TASKS.discard)
    except RuntimeError:
        # No running asyncio loop (e.g. synchronous unit test invocation); skip fire-and-forget.
        logger.debug("memory_consolidation_skipped_no_running_loop")
    except Exception as exc:
        logger.warning("schedule_memory_consolidation_error", reason=str(exc))


def build_agent_hierarchy() -> tuple[LlmAgent, App]:
    """Construct the multi-agent tutor hierarchy and ADK App container."""
    settings = get_settings()
    settings.export_vertex_env()
    configure_telemetry(settings)

    shared_agent_callbacks: dict[str, Any] = {
        "before_model_callback": before_model_guardrail_callback,
        "before_tool_callback": before_tool_guardrail_callback,
        "after_tool_callback": after_tool_telemetry_callback,
        "on_tool_error_callback": on_tool_error_recovery_callback,
    }

    # 1. Specialist pipeline step 1: Grounded analogy & key-points drafter (Reasoning tier)
    concept_explainer_agent = LlmAgent(
        name="concept_explainer_agent",
        model=settings.reasoning_model,
        description=(
            "Looks up vetted curriculum analogies and drafts a concise middle-school explanation."
        ),
        instruction=CONCEPT_EXPLAINER_INSTRUCTION,
        generate_content_config=build_generate_content_config(temperature=0.3),
        tools=[FunctionTool(lookup_agentic_concept)],
        output_key="draft_explanation",
        **shared_agent_callbacks,
    )

    # 2. Specialist pipeline step 2: Validated Mermaid diagram builder (Reasoning tier)
    diagram_architect_agent = LlmAgent(
        name="diagram_architect_agent",
        model=settings.reasoning_model,
        description="Creates a validated Mermaid diagram with 7 or fewer nodes for the lesson.",
        instruction=DIAGRAM_ARCHITECT_INSTRUCTION,
        generate_content_config=build_generate_content_config(temperature=0.2),
        tools=[FunctionTool(build_simple_diagram)],
        output_key="mermaid_code",
        **shared_agent_callbacks,
    )

    # 3. Specialist pipeline step 3: Iterative readability & jargon critic loop (Fast tier)
    clarity_critic_agent = LlmAgent(
        name="clarity_critic_agent",
        model=settings.fast_model,
        description=(
            "Checks draft_explanation for dense jargon or long sentences and polishes the lesson."
        ),
        instruction=CLARITY_CRITIC_INSTRUCTION,
        generate_content_config=build_generate_content_config(temperature=0.2),
        include_contents="none",
        tools=[
            FunctionTool(check_readability_and_jargon),
            FunctionTool(exit_loop),
        ],
        output_key="draft_explanation",
        before_agent_callback=ensure_pipeline_state_keys,
        **shared_agent_callbacks,
    )

    clarity_critic_loop = LoopAgent(
        name="clarity_critic_loop",
        description="Runs up to 2 readability review passes until the explanation is crisp.",
        sub_agents=[clarity_critic_agent],
        max_iterations=2,
    )

    explain_and_diagram_pipeline = SequentialAgent(
        name="explain_and_diagram_pipeline",
        description=(
            "Teaches any Agentic AI concept using a short everyday analogy, max 3 crisp bullets, "
            "and 1 validated Mermaid diagram."
        ),
        sub_agents=[
            concept_explainer_agent,
            diagram_architect_agent,
            clarity_critic_loop,
        ],
        before_agent_callback=ensure_pipeline_state_keys,
    )

    # 4. Progress & HITL-gated study-guide / reset specialist (Fast tier)
    progress_and_export_agent = LlmAgent(
        name="progress_and_export_agent",
        model=settings.fast_model,
        description=(
            "Records student concept mastery, exports Markdown study guides (with confirmation), "
            "and resets learning progress (with confirmation)."
        ),
        instruction=PROGRESS_AND_EXPORT_INSTRUCTION,
        generate_content_config=build_generate_content_config(temperature=0.2),
        tools=[
            FunctionTool(record_concept_mastery),
            FunctionTool(export_study_guide, require_confirmation=True),
            FunctionTool(reset_learning_progress, require_confirmation=True),
        ],
        **shared_agent_callbacks,
    )

    # 5. Root coordinator routing requests and scheduling off-path memory consolidation (Fast tier)
    tutor_coordinator = LlmAgent(
        name="tutor_coordinator",
        model=settings.fast_model,
        description=(
            "Middle-school Agentic AI Visual Tutor coordinating lessons, diagrams, and progress."
        ),
        instruction=COORDINATOR_INSTRUCTION,
        generate_content_config=build_generate_content_config(temperature=0.3),
        sub_agents=[
            explain_and_diagram_pipeline,
            progress_and_export_agent,
        ],
        before_agent_callback=hydrate_tutor_session_state,
        after_agent_callback=schedule_memory_consolidation,
        **shared_agent_callbacks,
    )

    agentops_plugin = AgentOpsPlugin()
    configured_app = App(
        name=settings.app_name,
        root_agent=tutor_coordinator,
        plugins=[agentops_plugin],
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=settings.COMPACTION_INTERVAL,
            overlap_size=settings.COMPACTION_OVERLAP_SIZE,
        ),
        resumability_config=ResumabilityConfig(is_resumable=True),
    )

    return tutor_coordinator, configured_app


root_agent, adk_app = build_agent_hierarchy()
# Expose `app` alias as well so `adk web` discovers the configured App container directly.
app = adk_app
