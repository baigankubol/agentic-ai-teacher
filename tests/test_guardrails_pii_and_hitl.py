"""Tests for PII scrubbing, before/after tool telemetry logs, and end-to-end HITL confirmation."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.adk.agents import LlmAgent
from google.adk.apps.app import App, ResumabilityConfig
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.adk.tools import FunctionTool
from google.genai import types

from app.config import get_settings
from app.plugins import AgentOpsPlugin
from app.telemetry import configure_logging
from app.tools import export_study_guide, record_concept_mastery, reset_learning_progress


class _DeterministicHitlLlm(BaseLlm):
    """Synthetic LLM driving real ADK FunctionTool HITL pause and resume transitions."""

    model: str = "synthetic-hitl-model"

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        del stream
        contents = llm_request.contents or []

        # Inspect latest content part: if tool already executed (or rejected), summarize cleanly.
        for content in reversed(contents):
            for part in content.parts or []:
                fr = part.function_response
                if fr and fr.name in ("export_study_guide", "reset_learning_progress"):
                    resp_dict = fr.response or {}
                    if resp_dict.get("error") or resp_dict.get("status") == "error":
                        text = "Action was cancelled or rejected by user confirmation."
                    else:
                        text = f"Completed {fr.name} after approval!"
                    yield LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[types.Part.from_text(text=text)],
                        )
                    )
                    return

        # Otherwise inspect user message to emit the initial HITL-gated FunctionCall.
        user_text = ""
        for content in contents:
            if content.role == "user":
                for part in content.parts or []:
                    if part.text:
                        user_text = part.text

        if "reset" in user_text.lower():
            fc = types.FunctionCall(
                id="call_reset_1",
                name="reset_learning_progress",
                args={"student_id": "student_hitl"},
            )
        else:
            fc = types.FunctionCall(
                id="call_export_1",
                name="export_study_guide",
                args={
                    "student_id": "student_hitl",
                    "title": "Guardrails Notes",
                    "summary_markdown": "- Guardrails keep AI safe.",
                    "mermaid_code": 'flowchart LR\n    a("Input") --> b("Filter")',
                },
            )

        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(function_call=fc)])
        )


@pytest.mark.asyncio
async def test_before_model_pii_redaction_and_tool_intent_outcome_logs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify PII never reaches model or logs and tool callbacks emit correlated JSON events."""
    configure_logging(force=True)
    plugin = AgentOpsPlugin()
    ctx = SimpleNamespace(
        session=SimpleNamespace(id="sess_pii", user_id="student_pii"),
        user_id="student_pii",
        agent_name="tutor_coordinator",
    )

    req = LlmRequest(
        model="gemini-3.8-flash",
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=(
                            "My name is Jordan Lee at Pinecrest Middle School, "
                            "email jordan.student@example.com, phone 415-555-0199, "
                            "SSN 123-45-6789. Explain AI tools!"
                        )
                    )
                ],
            )
        ],
    )

    short_circuit = await plugin.before_model_callback(
        callback_context=ctx,  # type: ignore[arg-type]
        llm_request=req,
    )
    assert short_circuit is None
    sanitized_prompt = req.contents[0].parts[0].text or ""
    assert "Jordan Lee" not in sanitized_prompt
    assert "Pinecrest Middle School" not in sanitized_prompt
    assert "jordan.student@example.com" not in sanitized_prompt
    assert "415-555-0199" not in sanitized_prompt
    assert "123-45-6789" not in sanitized_prompt
    assert "[REDACTED_NAME]" in sanitized_prompt
    assert "[REDACTED_SCHOOL]" in sanitized_prompt
    assert "[REDACTED_EMAIL]" in sanitized_prompt
    assert "[REDACTED_PHONE]" in sanitized_prompt
    assert "[REDACTED_SSN]" in sanitized_prompt

    # Tool intent + outcome structured JSON log verification (including PII scrubbing in args).
    tool = SimpleNamespace(name="record_concept_mastery")
    tool_ctx = SimpleNamespace(
        function_call_id="fc_telemetry_42",
        session=SimpleNamespace(id="sess_pii", user_id="student_pii"),
        user_id="student_pii",
        agent_name="progress_and_export_agent",
    )
    capsys.readouterr()  # Clear prior stderr buffer.

    await plugin.before_tool_callback(
        tool=tool,  # type: ignore[arg-type]
        tool_args={"student_id": "student_pii", "note": "Reach me at secret@example.org"},
        tool_context=tool_ctx,  # type: ignore[arg-type]
    )
    await plugin.after_tool_callback(
        tool=tool,  # type: ignore[arg-type]
        tool_args={"student_id": "student_pii"},
        tool_context=tool_ctx,  # type: ignore[arg-type]
        result={"status": "success"},
    )

    stderr_lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    parsed_logs = [json.loads(line) for line in stderr_lines]
    intent_log = next(entry for entry in parsed_logs if entry["event"] == "tool_invocation_intent")
    outcome_log = next(
        entry for entry in parsed_logs if entry["event"] == "tool_invocation_outcome"
    )

    assert "secret@example.org" not in json.dumps(intent_log)
    assert "[REDACTED_EMAIL]" in intent_log["sanitized_args"]["note"]
    assert intent_log["correlation_id"] == outcome_log["correlation_id"]
    assert outcome_log["status"] == "success"
    assert isinstance(outcome_log["latency_ms"], float)


@pytest.mark.asyncio
async def test_hitl_export_and_reset_pause_approve_and_reject(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ADK pauses HITL tools with adk_request_confirmation and honors approve/reject."""
    db_file = tmp_path / "hitl.db"
    exports_dir = tmp_path / "exports"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file}")
    monkeypatch.setenv("EXPORTS_DIR", str(exports_dir))
    get_settings.cache_clear()

    hitl_agent = LlmAgent(
        name="hitl_test_agent",
        model=_DeterministicHitlLlm(),
        instruction="Execute export or reset tools when requested.",
        tools=[
            FunctionTool(export_study_guide, require_confirmation=True),
            FunctionTool(reset_learning_progress, require_confirmation=True),
        ],
    )
    hitl_app = App(
        name="hitl_test_app",
        root_agent=hitl_agent,
        plugins=[AgentOpsPlugin()],
        resumability_config=ResumabilityConfig(is_resumable=True),
    )
    session_svc = DatabaseSessionService(db_url=f"sqlite+aiosqlite:///{db_file}")
    runner = Runner(app=hitl_app, session_service=session_svc, auto_create_session=True)

    try:
        # 1. Export study guide -> pauses before writing file -> Approve -> writes file.
        pause_events = [
            ev
            async for ev in runner.run_async(
                user_id="student_hitl",
                session_id="sess_export_approve",
                new_message=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Export my study guide")],
                ),
            )
        ]
        confirm_calls = [
            fc
            for ev in pause_events
            for fc in ev.get_function_calls()
            if fc.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
        ]
        assert len(confirm_calls) == 1
        assert not exports_dir.exists(), "Export must NOT execute before human approval."

        approve_msg = types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=confirm_calls[0].id,
                        name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                        response={"confirmed": True},
                    )
                )
            ],
        )
        resume_events = [
            ev
            async for ev in runner.run_async(
                user_id="student_hitl",
                session_id="sess_export_approve",
                new_message=approve_msg,
            )
        ]
        assert any("Completed export_study_guide" in str(ev.content) for ev in resume_events)
        exported_files = list(exports_dir.rglob("*.md"))
        assert len(exported_files) == 1

        # 2. Reset learning progress -> pauses -> Reject (confirmed=False) -> preserves records!
        record_concept_mastery("student_hitl", "guardrails", True)
        reset_pause_events = [
            ev
            async for ev in runner.run_async(
                user_id="student_hitl",
                session_id="sess_reset_reject",
                new_message=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Reset my progress")],
                ),
            )
        ]
        reset_confirm_calls = [
            fc
            for ev in reset_pause_events
            for fc in ev.get_function_calls()
            if fc.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
        ]
        assert len(reset_confirm_calls) == 1

        reject_msg = types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=reset_confirm_calls[0].id,
                        name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                        response={"confirmed": False},
                    )
                )
            ],
        )
        _ = [
            ev
            async for ev in runner.run_async(
                user_id="student_hitl",
                session_id="sess_reset_reject",
                new_message=reject_msg,
            )
        ]
        # Verify mastery record was NOT deleted when rejected!
        still_mastered = record_concept_mastery("student_hitl", "tools", True)
        assert "guardrails" in still_mastered["mastered_concepts"]
    finally:
        await session_svc.close()
        get_settings.cache_clear()
