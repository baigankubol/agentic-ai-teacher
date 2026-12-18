"""Unit tests for Step 4 FastAPI visual tutor endpoints and HITL confirmation flow."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import httpx
import pytest
from google.adk.events.event import Event
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.sessions import DatabaseSessionService
from google.genai import types

from app.agent import adk_app
from app.config import get_settings
from app.tools import record_concept_mastery
from app.web.server import create_fastapi_app


class _StubRunner:
    """Deterministic stub ADK Runner yielding synthetic lesson and HITL confirmation events."""

    def __init__(self, session_service: DatabaseSessionService) -> None:
        self.session_service = session_service
        self.last_confirm_payload: dict[str, Any] | None = None

    async def run_async(
        self,
        *,
        user_id: str,
        session_id: str,
        invocation_id: str | None = None,
        new_message: types.Content | None = None,
        state_delta: dict[str, Any] | None = None,
    ) -> AsyncGenerator[Event, None]:
        del user_id, session_id, state_delta
        parts = (new_message.parts if new_message else None) or []

        # Branch 1: Resuming from POST /api/confirm with FunctionResponse
        if parts and parts[0].function_response is not None:
            fr = parts[0].function_response
            self.last_confirm_payload = {
                "id": fr.id,
                "name": fr.name,
                "response": fr.response,
                "invocation_id": invocation_id,
            }
            approved = bool((fr.response or {}).get("confirmed"))
            msg = (
                "Study guide exported cleanly!"
                if approved
                else "Okay, cancelled exporting the study guide."
            )
            yield Event(
                invocation_id=invocation_id or "inv_confirm",
                author="progress_and_export_agent",
                content=types.Content(role="model", parts=[types.Part.from_text(text=msg)]),
            )
            return

        prompt_text = parts[0].text if parts and parts[0].text else ""

        # Branch 2: Triggering a Human-in-the-Loop confirmation pause
        if "export" in prompt_text.lower():
            yield Event(
                invocation_id="inv_hitl_1",
                author="progress_and_export_agent",
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id="fc_confirm_99",
                                name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                                args={
                                    "originalFunctionCall": {
                                        "id": "fc_orig_1",
                                        "name": "export_study_guide",
                                        "args": {
                                            "student_id": "student_ui",
                                            "title": "MCP Guide",
                                        },
                                    }
                                },
                            )
                        )
                    ],
                ),
            )
            return

        # Branch 3: Standard visual lesson turn with diagram + readability tool events
        yield Event(
            invocation_id="inv_lesson_1",
            author="diagram_architect_agent",
            content=types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="fc_diag_1",
                            name="build_simple_diagram",
                            response={
                                "status": "success",
                                "mermaid_code": 'flowchart LR\n    a("Agent") --> b("MCP Plug")',
                            },
                        )
                    )
                ],
            ),
        )
        yield Event(
            invocation_id="inv_lesson_1",
            author="clarity_critic_agent",
            content=types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="fc_read_1",
                            name="check_readability_and_jargon",
                            response={
                                "status": "success",
                                "passed": True,
                                "avg_sentence_words": 9.5,
                                "flagged_jargon": [],
                                "feedback": "Crisp!",
                            },
                        )
                    )
                ],
            ),
        )
        yield Event(
            invocation_id="inv_lesson_1",
            author="clarity_critic_agent",
            content=types.Content(
                role="model",
                parts=[
                    types.Part.from_text(
                        text=(
                            "MCP is like one universal USB-C plug for AI tools.\n"
                            "- One standard plug connects many tools.\n\n"
                            "```mermaid\nflowchart LR\n    a(\"Agent\") --> b(\"MCP Plug\")\n```"
                        )
                    )
                ],
            ),
        )


@pytest.mark.asyncio
async def test_web_ui_health_progress_chat_and_hitl_confirm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GET /, GET /health, GET /api/progress, POST /api/chat, and POST /api/confirm."""
    db_file = tmp_path / "web_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file}")
    get_settings.cache_clear()

    session_svc = DatabaseSessionService(db_url=f"sqlite+aiosqlite:///{db_file}")
    stub_runner = _StubRunner(session_service=session_svc)
    fastapi_app = create_fastapi_app(runner=stub_runner)  # type: ignore[arg-type]

    try:
        record_concept_mastery("student_ui", "mcp", True)
        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. GET / serves Mermaid.js visual UI
            index_resp = await client.get("/")
            assert index_resp.status_code == 200
            assert "mermaid@11/dist/mermaid.esm.min.mjs" in index_resp.text
            assert "LLM vs Agent" in index_resp.text
            assert "Student PII Auto-Scrubbed" in index_resp.text

            # 2. GET /health
            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            assert health_resp.json() == {"status": "ok"}

            # 3. GET /api/progress/{user_id}
            prog_resp = await client.get("/api/progress/student_ui")
            assert prog_resp.status_code == 200
            assert "mcp" in prog_resp.json()["learned_concepts"]

            # 4. POST /api/chat (visual lesson extraction)
            chat_resp = await client.post(
                "/api/chat",
                json={"message": "What is MCP?", "user_id": "student_ui"},
            )
            assert chat_resp.status_code == 200
            chat_data = chat_resp.json()
            assert "USB-C plug" in chat_data["explanation"]
            assert "```mermaid" not in chat_data["explanation"]
            assert "flowchart LR" in chat_data["mermaid_code"]
            assert chat_data["readability"]["passed"] is True
            sid = chat_data["session_id"]

            # 5. POST /api/chat triggering HITL confirmation + POST /api/confirm resume
            hitl_resp = await client.post(
                "/api/chat",
                json={
                    "message": "Please export my study guide",
                    "user_id": "student_ui",
                    "session_id": sid,
                },
            )
            assert hitl_resp.status_code == 200
            pending = hitl_resp.json()["pending_confirmation"]
            assert pending is not None
            assert pending["action_name"] == "export_study_guide"
            assert pending["tool_call_id"] == "fc_confirm_99"

            confirm_resp = await client.post(
                "/api/confirm",
                json={
                    "session_id": sid,
                    "user_id": "student_ui",
                    "tool_call_id": pending["tool_call_id"],
                    "invocation_id": pending["invocation_id"],
                    "approved": True,
                },
            )
            assert confirm_resp.status_code == 200
            assert "exported cleanly" in confirm_resp.json()["explanation"]
            assert stub_runner.last_confirm_payload is not None
            assert (
                stub_runner.last_confirm_payload["name"]
                == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
            )
            assert stub_runner.last_confirm_payload["response"] == {"confirmed": True}
    finally:
        await session_svc.close()
        get_settings.cache_clear()
        assert adk_app.name == "agentic_ai_teacher"
