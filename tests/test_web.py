"""FastAPI TestClient tests for /, /health, /api/progress, /api/chat, and /api/confirm."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from google.adk.events.event import Event
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.sessions import DatabaseSessionService
from google.genai import types

from app.config import get_settings
from app.tools import record_concept_mastery
from app.web.server import create_fastapi_app


class _TestClientRunner:
    """Deterministic runner backing FastAPI TestClient verification."""

    def __init__(self, session_service: DatabaseSessionService) -> None:
        self.session_service = session_service

    async def run_async(
        self,
        *,
        user_id: str,
        session_id: str,
        invocation_id: str | None = None,
        new_message: types.Content | None = None,
        state_delta: dict[str, object] | None = None,
    ) -> AsyncGenerator[Event, None]:
        del user_id, session_id, state_delta
        parts = (new_message.parts if new_message else None) or []

        if parts and parts[0].function_response is not None:
            approved = bool((parts[0].function_response.response or {}).get("confirmed"))
            reply = "Reset complete!" if approved else "Progress kept safe!"
            yield Event(
                invocation_id=invocation_id or "inv_2",
                author="progress_and_export_agent",
                content=types.Content(role="model", parts=[types.Part.from_text(text=reply)]),
            )
            return

        text = parts[0].text if parts and parts[0].text else ""
        if "reset" in text.lower():
            yield Event(
                invocation_id="inv_reset",
                author="progress_and_export_agent",
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id="confirm_reset_7",
                                name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                                args={
                                    "originalFunctionCall": {
                                        "id": "orig_reset_7",
                                        "name": "reset_learning_progress",
                                        "args": {"student_id": "student_tc"},
                                    }
                                },
                            )
                        )
                    ],
                ),
            )
            return

        yield Event(
            invocation_id="inv_chat",
            author="diagram_architect_agent",
            content=types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="diag_1",
                            name="build_simple_diagram",
                            response={
                                "status": "success",
                                "mermaid_code": 'flowchart LR\n    a("Brain") --> b("Tool")',
                            },
                        )
                    )
                ],
            ),
        )
        yield Event(
            invocation_id="inv_chat",
            author="clarity_critic_agent",
            content=types.Content(
                role="model",
                parts=[
                    types.Part.from_text(
                        text=(
                            "Tools are like gadgets on an AI utility belt.\n"
                            "- Calculators give exact math."
                        )
                    )
                ],
            ),
        )


def test_fastapi_endpoints_with_testclient(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /, /health, /api/progress, /api/chat, and /api/confirm via FastAPI TestClient."""
    db_file = tmp_path / "testclient.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file}")
    get_settings.cache_clear()

    session_svc = DatabaseSessionService(db_url=f"sqlite+aiosqlite:///{db_file}")
    app = create_fastapi_app(runner=_TestClientRunner(session_svc))  # type: ignore[arg-type]

    try:
        record_concept_mastery("student_tc", "tools", True)
        with TestClient(app) as client:
            res_health = client.get("/health")
            assert res_health.status_code == 200
            assert res_health.json() == {"status": "ok"}

            res_home = client.get("/")
            assert res_home.status_code == 200
            assert "Agentic AI Teacher" in res_home.text
            assert "Copy Mermaid" in res_home.text

            res_prog = client.get("/api/progress/student_tc")
            assert res_prog.status_code == 200
            assert "tools" in res_prog.json()["learned_concepts"]

            res_chat = client.post(
                "/api/chat",
                json={"message": "How do tools work?", "user_id": "student_tc"},
            )
            assert res_chat.status_code == 200
            chat_payload = res_chat.json()
            assert "utility belt" in chat_payload["explanation"]
            assert "flowchart LR" in chat_payload["mermaid_code"]

            res_pause = client.post(
                "/api/chat",
                json={
                    "message": "Reset my progress",
                    "user_id": "student_tc",
                    "session_id": chat_payload["session_id"],
                },
            )
            assert res_pause.status_code == 200
            pending = res_pause.json()["pending_confirmation"]
            assert pending["action_name"] == "reset_learning_progress"

            res_confirm = client.post(
                "/api/confirm",
                json={
                    "session_id": chat_payload["session_id"],
                    "user_id": "student_tc",
                    "tool_call_id": pending["tool_call_id"],
                    "invocation_id": pending["invocation_id"],
                    "approved": False,
                },
            )
            assert res_confirm.status_code == 200
            assert "kept safe" in res_confirm.json()["explanation"]
    finally:
        get_settings.cache_clear()
