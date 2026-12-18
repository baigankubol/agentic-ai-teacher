"""Unit tests for tool docstrings, Pydantic validation, diagram caps, and jargon checks."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import get_settings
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

ALL_PUBLIC_TOOLS = (
    lookup_agentic_concept,
    build_simple_diagram,
    check_readability_and_jargon,
    record_concept_mastery,
    export_study_guide,
    reset_learning_progress,
)

_VERB_OBJECT_RE = re.compile(r"^[a-z]+_[a-z0-9_]+$")


@pytest.mark.parametrize("tool_fn", ALL_PUBLIC_TOOLS)
def test_every_tool_has_verb_object_name_and_google_style_docstring(tool_fn: object) -> None:
    """Verify every tool follows verb_object naming and documents Args and Returns."""
    fn_name = getattr(tool_fn, "__name__", "")
    assert _VERB_OBJECT_RE.match(fn_name), f"Tool {fn_name} must use verb_object naming."

    doc = inspect.getdoc(tool_fn) or ""
    assert len(doc) > 40, f"Tool {fn_name} is missing a descriptive docstring."
    assert "Args:" in doc, f"Tool {fn_name} docstring must contain an 'Args:' section."
    assert "Returns:" in doc, f"Tool {fn_name} docstring must contain a 'Returns:' section."

    sig = inspect.signature(tool_fn)  # type: ignore[arg-type]
    for param_name in sig.parameters:
        assert f"{param_name}:" in doc, (
            f"Parameter '{param_name}' must be documented in {fn_name} docstring."
        )


def test_pydantic_diagram_models_reject_invalid_inputs() -> None:
    """Verify DiagramNode and DiagramEdge enforce strict Pydantic validation."""
    with pytest.raises(ValidationError):
        DiagramNode(id="", label="Empty ID")

    with pytest.raises(ValidationError):
        DiagramNode(id="valid_id", label="Bad Shape", shape="hexagon")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        DiagramNode(id="valid_id", label="Extra Field", unknown="nope")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        DiagramEdge(source="", target="b")

    # Tool-level call with malformed dict returns structured error JSON rather than raising.
    res = build_simple_diagram(
        diagram_type="flowchart",
        title="Malformed Node Test",
        nodes=[{"id": "ok", "label": ""}],  # type: ignore[list-item]
        edges=[],
    )
    assert res["status"] == "error"
    assert "error_message" in res
    assert "recovery_hint" in res


def test_build_simple_diagram_enforces_node_cap_and_edge_integrity() -> None:
    """Verify > 7 nodes and missing edge IDs return structured recovery JSON."""
    eight_nodes = [DiagramNode(id=f"step_{i}", label=f"Step {i}") for i in range(8)]
    over_cap = build_simple_diagram(
        diagram_type="flowchart",
        title="Eight Steps",
        nodes=eight_nodes,
        edges=[],
    )
    assert over_cap["status"] == "error"
    assert "7" in over_cap["error_message"]
    assert "recovery_hint" in over_cap

    missing_edge = build_simple_diagram(
        diagram_type="sequence",
        title="Missing Target",
        nodes=[DiagramNode(id="student", label="Student")],
        edges=[DiagramEdge(source="student", target="ghost_node", label="hello")],
    )
    assert missing_edge["status"] == "error"
    assert "ghost_node" in missing_edge["error_message"]
    assert "student" in missing_edge["recovery_hint"]

    valid = build_simple_diagram(
        diagram_type="flowchart",
        title="Crisp Flow",
        nodes=[
            DiagramNode(id="student", label="Student"),
            DiagramNode(id="agent", label="Tutor Agent", shape="rect"),
        ],
        edges=[DiagramEdge(source="student", target="agent", label="asks")],
    )
    assert valid["status"] == "success"
    assert "flowchart LR" in valid["mermaid_code"]


def test_check_readability_and_jargon_catches_dense_prose() -> None:
    """Verify dense technical jargon and long sentences fail deterministically."""
    jargon_text = (
        "Our paradigm uses telemetry and orchestration with polymorphism to coordinate "
        "asynchronous microservices across a distributed runtime environment."
    )
    bad = check_readability_and_jargon(jargon_text, max_avg_sentence_words=15)
    assert bad["status"] == "success"
    assert bad["passed"] is False
    for term in ("orchestration", "paradigm", "telemetry", "polymorphism"):
        assert term in bad["flagged_jargon"]
    assert bad["avg_sentence_words"] > 15

    good = check_readability_and_jargon(
        "MCP is like a USB-C plug for AI tools. One simple plug connects many apps!"
    )
    assert good["status"] == "success"
    assert good["passed"] is True
    assert good["flagged_jargon"] == []


def test_lookup_mastery_export_and_reset_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify lookup, mastery tracking, export, and reset tools return expected payloads."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'tools.db'}")
    monkeypatch.setenv("EXPORTS_DIR", str(tmp_path / "exports"))
    get_settings.cache_clear()

    try:
        bad_topic = lookup_agentic_concept(topic="quantum", audience="middle_school")  # type: ignore[arg-type]
        assert bad_topic["status"] == "error"

        ok_topic = lookup_agentic_concept(topic="mcp", audience="middle_school")
        assert ok_topic["status"] == "success"
        assert "USB-C" in ok_topic["analogy"]

        mastery = record_concept_mastery("student_test", "mcp", True)
        assert mastery["status"] == "success"
        assert "mcp" in mastery["mastered_concepts"]

        exported = export_study_guide(
            student_id="student_test",
            title="MCP Quick Guide",
            summary_markdown="- MCP connects AI agents to tools cleanly.",
            mermaid_code='flowchart LR\n    a("Agent") --> b("MCP")',
        )
        assert exported["status"] == "success"
        assert Path(exported["file_path"]).is_file()

        reset = reset_learning_progress("student_test")
        assert reset["status"] == "success"
        assert reset["deleted_records"] == 1
    finally:
        get_settings.cache_clear()
