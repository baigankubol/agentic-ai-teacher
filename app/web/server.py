"""Lightweight FastAPI server reusing shared ADK App, persistent Runner, and HITL resume."""

from __future__ import annotations

import re
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google.adk.events.event import Event
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.runners import Runner
from google.genai import types
from pydantic import BaseModel, Field

from app.agent import _fetch_mastered_concepts_sync, _sanitize_student_id, adk_app
from app.services import create_runner
from app.telemetry import configure_telemetry
from app.tools.curriculum_tools import VALID_TOPICS

logger = structlog.get_logger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"
_MERMAID_FENCE_RE = re.compile(r"```mermaid\s*([\s\S]*?)```", re.IGNORECASE)


class PendingConfirmation(BaseModel):
    """Details of a paused Human-in-the-Loop ADK tool confirmation request."""

    invocation_id: str
    tool_call_id: str
    action_name: str
    summary: str


class ChatRequest(BaseModel):
    """Inbound chat message payload from the student visual UI."""

    message: str = Field(..., min_length=1, max_length=2000)
    user_id: str = Field(default="default_student", min_length=1, max_length=64)
    session_id: str | None = Field(default=None, max_length=128)
    student_level: Literal["middle_school", "beginner"] = Field(default="middle_school")


class ConfirmRequest(BaseModel):
    """Inbound Human-in-the-Loop approval/rejection payload."""

    session_id: str = Field(..., min_length=1, max_length=128)
    user_id: str = Field(..., min_length=1, max_length=64)
    tool_call_id: str = Field(..., min_length=1, max_length=128)
    approved: bool
    invocation_id: str | None = Field(default=None, max_length=128)


class ChatResponse(BaseModel):
    """Structured tutor turn response with explanation, Mermaid diagram, and HITL state."""

    session_id: str
    user_id: str
    explanation: str
    mermaid_code: str | None = None
    readability: dict[str, Any] | None = None
    learned_concepts: list[str] = Field(default_factory=list)
    pending_confirmation: PendingConfirmation | None = None


class ProgressResponse(BaseModel):
    """Per-student mastered curriculum concepts payload."""

    user_id: str
    learned_concepts: list[str]
    mastered_count: int
    total_topics: int
    available_topics: list[str]


def _summarize_confirmation_call(action_name: str, orig_args: dict[str, Any], user_id: str) -> str:
    """Build a friendly middle-school confirmation prompt for HITL-gated tools."""
    student = str(orig_args.get("student_id") or user_id)
    if action_name == "export_study_guide":
        guide_title = str(orig_args.get("title") or "Agentic AI Study Guide")
        return f"Save Markdown study guide '{guide_title}' for student '{student}'?"
    if action_name == "reset_learning_progress":
        return f"Clear all saved mastered topics for student '{student}'? This cannot be undone."
    return f"Approve '{action_name}' for student '{student}'?"


def _extract_turn_artifacts(
    events: list[Event],
    user_id: str,
) -> tuple[str, str | None, dict[str, Any] | None, PendingConfirmation | None]:
    """Extract explanation text, Mermaid code, readability info, and HITL state."""
    authored_texts: list[tuple[str, str]] = []
    mermaid_from_tool: str | None = None
    readability_info: dict[str, Any] | None = None
    pending_confirmation: PendingConfirmation | None = None

    for event in events:
        author = event.author or ""

        for fc in event.get_function_calls():
            if fc.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME and fc.id:
                fc_args = fc.args or {}
                orig_fc = fc_args.get("originalFunctionCall")
                orig_dict = orig_fc if isinstance(orig_fc, dict) else {}
                action_name = str(orig_dict.get("name") or "confirm_action")
                orig_args = orig_dict.get("args")
                args_dict = orig_args if isinstance(orig_args, dict) else {}
                pending_confirmation = PendingConfirmation(
                    invocation_id=event.invocation_id,
                    tool_call_id=fc.id,
                    action_name=action_name,
                    summary=_summarize_confirmation_call(action_name, args_dict, user_id),
                )

        for fr in event.get_function_responses():
            resp = fr.response if isinstance(fr.response, dict) else {}
            if fr.name == "build_simple_diagram" and resp.get("status") == "success":
                code = resp.get("mermaid_code")
                if isinstance(code, str) and code.strip():
                    mermaid_from_tool = code.strip()
            elif fr.name == "check_readability_and_jargon" and resp.get("status") == "success":
                readability_info = {
                    "passed": bool(resp.get("passed", True)),
                    "avg_sentence_words": resp.get("avg_sentence_words"),
                    "flagged_jargon": resp.get("flagged_jargon", []),
                    "feedback": resp.get("feedback", ""),
                }

        if author and author != "user" and event.content and event.content.parts:
            text_chunks = [p.text.strip() for p in event.content.parts if p.text and p.text.strip()]
            if text_chunks:
                authored_texts.append((author, "\n\n".join(text_chunks)))

    # Select the best user-facing text (skip raw Mermaid output from diagram_architect_agent).
    chosen_text = ""
    preferred_authors = (
        "clarity_critic_agent",
        "progress_and_export_agent",
        "tutor_coordinator",
        "concept_explainer_agent",
    )
    for target_author in preferred_authors:
        matching = [txt for auth, txt in authored_texts if auth == target_author]
        if matching:
            chosen_text = matching[-1]
            break
    if not chosen_text and authored_texts:
        chosen_text = authored_texts[-1][1]

    # Extract fenced ```mermaid block if present and strip it from the left-pane explanation.
    mermaid_code = mermaid_from_tool
    fence_match = _MERMAID_FENCE_RE.search(chosen_text)
    if fence_match:
        if not mermaid_code:
            mermaid_code = fence_match.group(1).strip()
        chosen_text = _MERMAID_FENCE_RE.sub("", chosen_text).strip()

    if not chosen_text and pending_confirmation is not None:
        chosen_text = (
            f"Permission slip check! Please approve or cancel below: {pending_confirmation.summary}"
        )
    elif not chosen_text:
        chosen_text = "Ready for your next Agentic AI question!"

    return chosen_text, mermaid_code, readability_info, pending_confirmation


async def _collect_learned_concepts(
    runner: Runner,
    user_id: str,
    session_id: str | None,
) -> list[str]:
    """Combine SQLite mastery records with any session-level learned_concepts state."""
    concepts = set(_fetch_mastered_concepts_sync(user_id))
    if session_id:
        session = await runner.session_service.get_session(
            app_name=adk_app.name,
            user_id=user_id,
            session_id=session_id,
        )
        if session and session.state:
            raw_state_concepts = session.state.get("learned_concepts")
            if isinstance(raw_state_concepts, str) and raw_state_concepts != "none yet":
                for item in raw_state_concepts.split(","):
                    cleaned = item.strip()
                    if cleaned:
                        concepts.add(cleaned)
    return sorted(concepts)


def create_fastapi_app(runner: Runner | None = None) -> FastAPI:
    """Create the FastAPI web application wired to the shared ADK Runner."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        configure_telemetry()
        if not hasattr(app_instance.state, "runner") or app_instance.state.runner is None:
            app_instance.state.runner = runner or create_runner(adk_app)
        yield

    fastapi_app = FastAPI(
        title="Agentic AI Teacher",
        description="Interactive Visual AI Tutor for Middle Schoolers",
        version="0.1.0",
        lifespan=lifespan,
    )
    if runner is not None:
        fastapi_app.state.runner = runner

    if STATIC_DIR.exists():
        fastapi_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _get_runner(req: Request) -> Runner:
        active_runner: Runner | None = getattr(req.app.state, "runner", None)
        if active_runner is None:
            active_runner = create_runner(adk_app)
            req.app.state.runner = active_runner
        return active_runner

    @fastapi_app.get("/", response_model=None)
    async def serve_index() -> FileResponse:
        """Serve the single-page Mermaid.js visual tutor interface."""
        if not INDEX_HTML_PATH.is_file():
            raise HTTPException(status_code=404, detail="UI index.html not found.")
        return FileResponse(INDEX_HTML_PATH)

    @fastapi_app.get("/health")
    async def health_check() -> dict[str, str]:
        """Return lightweight container liveness/readiness status."""
        return {"status": "ok"}

    @fastapi_app.get("/api/progress/{user_id}", response_model=ProgressResponse)
    async def get_student_progress(user_id: str, request: Request) -> ProgressResponse:
        """Return all mastered curriculum concepts for a student."""
        clean_user_id = _sanitize_student_id(user_id)
        active_runner = _get_runner(request)
        sessions_resp = await active_runner.session_service.list_sessions(
            app_name=adk_app.name,
            user_id=clean_user_id,
        )
        latest_sid = sessions_resp.sessions[0].id if sessions_resp.sessions else None
        learned = await _collect_learned_concepts(active_runner, clean_user_id, latest_sid)
        return ProgressResponse(
            user_id=clean_user_id,
            learned_concepts=learned,
            mastered_count=len([c for c in learned if c in VALID_TOPICS]),
            total_topics=len(VALID_TOPICS),
            available_topics=list(VALID_TOPICS),
        )

    @fastapi_app.post("/api/chat", response_model=ChatResponse)
    async def chat_endpoint(payload: ChatRequest, request: Request) -> ChatResponse:
        """Run a student message through the shared ADK Runner and extract visual artifacts."""
        active_runner = _get_runner(request)
        clean_user_id = _sanitize_student_id(payload.user_id)
        session_id = (payload.session_id or "").strip() or f"sess_{uuid.uuid4().hex[:12]}"

        existing = await active_runner.session_service.get_session(
            app_name=adk_app.name,
            user_id=clean_user_id,
            session_id=session_id,
        )
        if existing is None:
            await active_runner.session_service.create_session(
                app_name=adk_app.name,
                user_id=clean_user_id,
                session_id=session_id,
                state={"student_level": payload.student_level},
            )

        user_content = types.Content(
            role="user",
            parts=[types.Part.from_text(text=payload.message)],
        )

        events: list[Event] = []
        try:
            async for event in active_runner.run_async(
                user_id=clean_user_id,
                session_id=session_id,
                new_message=user_content,
                state_delta={"student_level": payload.student_level},
            ):
                events.append(event)
        except Exception as exc:
            logger.error(
                "chat_runner_execution_failed",
                session_id=session_id,
                user_id=clean_user_id,
                error_type=type(exc).__name__,
                reason=str(exc),
            )
            raise HTTPException(
                status_code=503,
                detail=(
                    "Tutor model service is temporarily unreachable. "
                    "Check Vertex AI credentials."
                ),
            ) from exc

        explanation, mermaid_code, readability, pending = _extract_turn_artifacts(
            events=events,
            user_id=clean_user_id,
        )
        learned = await _collect_learned_concepts(active_runner, clean_user_id, session_id)

        return ChatResponse(
            session_id=session_id,
            user_id=clean_user_id,
            explanation=explanation,
            mermaid_code=mermaid_code,
            readability=readability,
            learned_concepts=learned,
            pending_confirmation=pending,
        )

    @fastapi_app.post("/api/confirm", response_model=ChatResponse)
    async def confirm_endpoint(payload: ConfirmRequest, request: Request) -> ChatResponse:
        """Resume a paused HITL session with a FunctionResponse for adk_request_confirmation."""
        active_runner = _get_runner(request)
        clean_user_id = _sanitize_student_id(payload.user_id)

        existing = await active_runner.session_service.get_session(
            app_name=adk_app.name,
            user_id=clean_user_id,
            session_id=payload.session_id,
        )
        if existing is None:
            raise HTTPException(
                status_code=404,
                detail=f"Session '{payload.session_id}' not found for user '{clean_user_id}'.",
            )

        confirmation_content = types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=payload.tool_call_id,
                        name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                        response={"confirmed": payload.approved},
                    )
                )
            ],
        )

        events: list[Event] = []
        try:
            async for event in active_runner.run_async(
                user_id=clean_user_id,
                session_id=payload.session_id,
                invocation_id=payload.invocation_id,
                new_message=confirmation_content,
            ):
                events.append(event)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        explanation, mermaid_code, readability, pending = _extract_turn_artifacts(
            events=events,
            user_id=clean_user_id,
        )
        learned = await _collect_learned_concepts(
            active_runner,
            clean_user_id,
            payload.session_id,
        )

        return ChatResponse(
            session_id=payload.session_id,
            user_id=clean_user_id,
            explanation=explanation,
            mermaid_code=mermaid_code,
            readability=readability,
            learned_concepts=learned,
            pending_confirmation=pending,
        )

    return fastapi_app


web_app = create_fastapi_app()
app = web_app
