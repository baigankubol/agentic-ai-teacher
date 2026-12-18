"""Unit tests for Step 1 config, Secret Manager fallback, and deterministic tools."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.config import Settings, get_settings
from app.tools import (
    DiagramEdge,
    DiagramNode,
    build_simple_diagram,
    check_readability_and_jargon,
    export_study_guide,
    lookup_agentic_concept,
    record_concept_mastery,
    reset_learning_progress,
)


def test_settings_defaults_and_model_routing() -> None:
    """Verify default settings use configured Gemini models and Vertex AI global ADC."""
    settings = Settings(_env_file=None)
    assert settings.GOOGLE_GENAI_USE_VERTEXAI is True
    assert settings.GOOGLE_CLOUD_LOCATION == "global"
    assert settings.FAST_MODEL == "gemini-3.8-flash"
    assert settings.REASONING_MODEL == "gemini-4-neon"
    assert settings.get_model("fast") == "gemini-3.8-flash"
    assert settings.get_model("reasoning") == "gemini-4-neon"


def test_secret_manager_injection_and_graceful_fallback() -> None:
    """Verify Secret Manager overrides when enabled and falls back cleanly on failure."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.payload.data = b"sqlite+aiosqlite:///./from_secret.db"
    mock_client.access_secret_version.return_value = mock_response

    with patch("app.config.secretmanager.SecretManagerServiceClient", return_value=mock_client):
        settings = Settings(
            _env_file=None,
            USE_SECRET_MANAGER=True,
            GOOGLE_CLOUD_PROJECT="your-gcp-project-id",
        )
        assert settings.DATABASE_URL == "sqlite+aiosqlite:///./from_secret.db"

    with patch(
        "app.config.secretmanager.SecretManagerServiceClient",
        side_effect=RuntimeError("No ADC locally"),
    ):
        fallback = Settings(
            _env_file=None,
            USE_SECRET_MANAGER=True,
            DATABASE_URL="sqlite+aiosqlite:///./local_fallback.db",
        )
        assert fallback.DATABASE_URL == "sqlite+aiosqlite:///./local_fallback.db"


@pytest.mark.parametrize(
    "topic",
    ["llm_vs_agent", "tools", "mcp", "memory", "multi_agent", "guardrails"],
)
def test_curriculum_topics_and_readability_alignment(topic: str) -> None:
    """Ensure every curriculum topic builds a valid diagram and passes middle-school checks."""
    res = lookup_agentic_concept(topic=topic, audience="middle_school")  # type: ignore[arg-type]
    assert res["status"] == "success"
    assert len(res["key_points"]) >= 2

    readability = check_readability_and_jargon(res["analogy"])
    assert readability["status"] == "success"
    assert readability["passed"] is True, f"Topic {topic} failed: {readability}"

    diagram = build_simple_diagram(
        diagram_type=res["recommended_diagram_type"],
        title=res["recommended_diagram_title"],
        nodes=res["recommended_diagram_nodes"],
        edges=res["recommended_diagram_edges"],
    )
    assert diagram["status"] == "success"
    assert diagram["node_count"] <= 7


def test_build_simple_diagram_rejects_over_seven_nodes_and_missing_edges() -> None:
    """Verify diagram tool returns structured recovery errors instead of raising."""
    too_many_nodes = [DiagramNode(id=f"n{i}", label=f"Step {i}") for i in range(8)]
    err_many = build_simple_diagram(
        diagram_type="flowchart",
        title="Too Complex",
        nodes=too_many_nodes,
        edges=[],
    )
    assert err_many["status"] == "error"
    assert "recovery_hint" in err_many

    valid_nodes = [
        DiagramNode(id="a", label="Start"),
        DiagramNode(id="b", label="Finish"),
    ]
    bad_edges = [DiagramEdge(source="a", target="missing_node", label="oops")]
    err_edge = build_simple_diagram(
        diagram_type="flowchart",
        title="Broken Edge",
        nodes=valid_nodes,
        edges=bad_edges,
    )
    assert err_edge["status"] == "error"
    assert "missing_node" in err_edge["error_message"]


def test_readability_flags_jargon_and_long_sentences() -> None:
    """Verify jargon words and dense sentences are deterministically flagged."""
    dense_text = (
        "This paradigm leverages asynchronous orchestration and telemetry across "
        "microservices to maximize throughput during polymorphic instantiation "
        "in distributed clusters."
    )
    res = check_readability_and_jargon(dense_text, max_avg_sentence_words=15)
    assert res["status"] == "success"
    assert res["passed"] is False
    assert "orchestration" in res["flagged_jargon"]
    assert "paradigm" in res["flagged_jargon"]
    assert "telemetry" in res["flagged_jargon"]
    assert res["avg_sentence_words"] > 15


def test_progress_and_export_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify mastery persistence, study guide export, and progress reset in isolated temp paths."""
    db_file = tmp_path / "test_mastery.db"
    exports_dir = tmp_path / "exports"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file}")
    monkeypatch.setenv("EXPORTS_DIR", str(exports_dir))
    get_settings.cache_clear()

    try:
        r1 = record_concept_mastery("student_1", "mcp", True)
        assert r1["status"] == "success"
        assert r1["mastered_concepts"] == ["mcp"]

        exp = export_study_guide(
            student_id="student_1",
            title="MCP USB-C Guide",
            summary_markdown="- MCP is like a universal USB-C plug for AI tools.",
            mermaid_code="flowchart LR\n    a(\"Agent\") --> b(\"MCP\")",
        )
        assert exp["status"] == "success"
        assert Path(exp["file_path"]).exists()

        rst = reset_learning_progress("student_1")
        assert rst["status"] == "success"
        assert rst["deleted_records"] == 1
    finally:
        get_settings.cache_clear()
