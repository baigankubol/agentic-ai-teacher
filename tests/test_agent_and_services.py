"""Unit tests for Step 2 pedagogy prompts, persistent services, multi-agent graph, and memory."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent
from google.adk.cli.utils.agent_loader import AgentLoader
from google.adk.sessions import DatabaseSessionService, InMemorySessionService

import app.services as services_module
from app.agent import (
    _BACKGROUND_MEMORY_TASKS,
    adk_app,
    build_agent_hierarchy,
    root_agent,
    schedule_memory_consolidation,
)
from app.config import Settings, get_settings
from app.prompts import CLARITY_CRITIC_INSTRUCTION, COORDINATOR_INSTRUCTION, PEDAGOGY_CONSTITUTION
from app.services import build_memory_service, build_session_service, create_runner
from app.tools import record_concept_mastery


def _walk_agents(node: object) -> list[object]:
    """Collect every agent in the hierarchy."""
    collected = [node]
    for child in getattr(node, "sub_agents", []) or []:
        collected.extend(_walk_agents(child))
    return collected


def test_pedagogy_constitution_and_state_templating() -> None:
    """Verify middle-school rules, refusals, and session state placeholders in prompts."""
    assert "{student_level?}" in PEDAGOGY_CONSTITUTION
    assert "{learned_concepts?}" in PEDAGOGY_CONSTITUTION
    assert "3 short" in PEDAGOGY_CONSTITUTION
    assert "OFF-TOPIC REFUSAL" in PEDAGOGY_CONSTITUTION
    assert "UNSAFE / PRIVACY REFUSAL" in PEDAGOGY_CONSTITUTION
    assert "{draft_explanation}" in CLARITY_CRITIC_INSTRUCTION
    assert "explain_and_diagram_pipeline" in COORDINATOR_INSTRUCTION


def test_agent_hierarchy_models_and_hitl_gates() -> None:
    """Verify multi-agent topology, Flash/Pro routing, compaction, and HITL confirmations."""
    settings = get_settings()
    coordinator, app_instance = build_agent_hierarchy()

    assert root_agent.name == "tutor_coordinator"
    assert adk_app.root_agent is root_agent
    assert app_instance.events_compaction_config is not None
    assert app_instance.events_compaction_config.compaction_interval == settings.COMPACTION_INTERVAL
    assert app_instance.events_compaction_config.overlap_size == settings.COMPACTION_OVERLAP_SIZE

    assert coordinator.model == settings.fast_model
    pipeline = coordinator.find_agent("explain_and_diagram_pipeline")
    assert isinstance(pipeline, SequentialAgent)

    explainer = coordinator.find_agent("concept_explainer_agent")
    assert isinstance(explainer, LlmAgent)
    assert explainer.model == settings.reasoning_model
    assert explainer.output_key == "draft_explanation"

    architect = coordinator.find_agent("diagram_architect_agent")
    assert isinstance(architect, LlmAgent)
    assert architect.model == settings.reasoning_model
    assert architect.output_key == "mermaid_code"

    critic_loop = coordinator.find_agent("clarity_critic_loop")
    assert isinstance(critic_loop, LoopAgent)
    assert critic_loop.max_iterations == 2

    critic = coordinator.find_agent("clarity_critic_agent")
    assert isinstance(critic, LlmAgent)
    assert critic.model == settings.fast_model
    assert critic.include_contents == "none"

    progress_agent = coordinator.find_agent("progress_and_export_agent")
    assert isinstance(progress_agent, LlmAgent)
    assert progress_agent.model == settings.fast_model
    tool_confirmations = {
        t.name: getattr(t, "_require_confirmation", False) for t in progress_agent.tools
    }
    assert tool_confirmations["record_concept_mastery"] is False
    assert tool_confirmations["export_study_guide"] is True
    assert tool_confirmations["reset_learning_progress"] is True

    # Ensure no LlmAgent combines output_schema and tools.
    for agent_node in _walk_agents(coordinator):
        if isinstance(agent_node, LlmAgent):
            assert not (agent_node.output_schema is not None and bool(agent_node.tools))


def test_adk_agent_loader_loads_app_cleanly() -> None:
    """Verify ADK CLI/Web AgentLoader loads `app` without errors."""
    repo_root = str(Path(__file__).resolve().parent.parent)
    loader = AgentLoader(repo_root)
    loaded = loader.load_agent("app")
    assert loaded is not None


@pytest.mark.asyncio
async def test_persistent_session_service_and_runner(tmp_path: Path) -> None:
    """Verify DatabaseSessionService persists sessions and VertexAiSessionService routes cleanly."""
    db_file = tmp_path / "sessions_test.db"
    local_settings = Settings(
        _env_file=None,
        DATABASE_URL=f"sqlite+aiosqlite:///{db_file}",
        AGENT_ENGINE_ID="",
    )
    svc = build_session_service(local_settings)
    assert isinstance(svc, DatabaseSessionService)
    assert not isinstance(svc, InMemorySessionService)

    created = await svc.create_session(
        app_name=adk_app.name,
        user_id="student_42",
        state={"student_level": "middle_school"},
    )
    fetched = await svc.get_session(
        app_name=adk_app.name,
        user_id="student_42",
        session_id=created.id,
    )
    assert fetched is not None
    assert fetched.state["student_level"] == "middle_school"

    mem_svc = build_memory_service(local_settings)
    runner = create_runner(adk_app, session_service=svc, memory_service=mem_svc)
    assert runner.session_service is svc
    assert runner.memory_service is mem_svc
    await svc.close()

    with (
        patch("app.services.VertexAiSessionService") as mock_vertex_session,
        patch("app.services.VertexAiMemoryBankService") as mock_vertex_memory,
    ):
        cloud_settings = Settings(
            _env_file=None,
            GOOGLE_CLOUD_PROJECT="your-gcp-project-id",
            GOOGLE_CLOUD_LOCATION="us-central1",
            AGENT_ENGINE_ID="1234567890",
        )
        build_session_service(cloud_settings)
        build_memory_service(cloud_settings)
        mock_vertex_session.assert_called_once()
        mock_vertex_memory.assert_called_once()


@pytest.mark.asyncio
async def test_async_memory_consolidation_callback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify after_agent_callback schedules off-path memory and SQLite summary persistence."""
    db_file = tmp_path / "callback_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file}")
    get_settings.cache_clear()

    mock_memory = SimpleNamespace(add_session_to_memory=AsyncMock())
    monkeypatch.setattr(services_module, "memory_service", mock_memory)

    try:
        record_concept_mastery("student_async", "tools", True)
        fake_session = SimpleNamespace(id="sess_1", user_id="student_async")
        fake_ctx = SimpleNamespace(
            session=fake_session,
            user_id="student_async",
            state={"draft_explanation": "Tools are like gadgets on an AI utility belt."},
        )

        schedule_memory_consolidation(fake_ctx)  # type: ignore[arg-type]
        assert fake_ctx.state["learned_concepts"] == "tools"

        if _BACKGROUND_MEMORY_TASKS:
            await asyncio.gather(*list(_BACKGROUND_MEMORY_TASKS))

        mock_memory.add_session_to_memory.assert_awaited_once_with(fake_session)

        with sqlite3.connect(str(db_file)) as conn:
            row = conn.execute(
                "SELECT learned_concepts, latest_summary FROM student_learning_summaries "
                "WHERE student_id = ?",
                ("student_async",),
            ).fetchone()
        assert row is not None
        assert row[0] == "tools"
        assert "utility belt" in row[1]
    finally:
        get_settings.cache_clear()
