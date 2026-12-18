"""Curriculum lookup tool for age-appropriate Agentic AI analogies and diagram blueprints."""

import json
from pathlib import Path
from typing import Any, Literal

from app.tools._errors import build_tool_error

CurriculumTopic = Literal[
    "llm_vs_agent",
    "tools",
    "mcp",
    "memory",
    "multi_agent",
    "guardrails",
]
AudienceLevel = Literal["middle_school", "beginner"]

VALID_TOPICS: tuple[str, ...] = (
    "llm_vs_agent",
    "tools",
    "mcp",
    "memory",
    "multi_agent",
    "guardrails",
)
VALID_AUDIENCES: tuple[str, ...] = ("middle_school", "beginner")

_CURRICULUM_PATH = Path(__file__).resolve().parent.parent / "data" / "curriculum.json"


def _load_curriculum() -> dict[str, Any]:
    """Load the curriculum JSON file from disk."""
    with _CURRICULUM_PATH.open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    return data


def lookup_agentic_concept(
    topic: Literal["llm_vs_agent", "tools", "mcp", "memory", "multi_agent", "guardrails"],
    audience: Literal["middle_school", "beginner"],
) -> dict[str, Any]:
    """Look up a vetted analogy, kid-friendly key points, and diagram blueprint for an AI topic.

    Retrieves deterministic curriculum content tailored to middle schoolers or general beginners
    so the tutor can explain Agentic AI concepts without walls of text or dense jargon.

    Args:
        topic: Core curriculum topic identifier. Must be one of "llm_vs_agent", "tools",
            "mcp", "memory", "multi_agent", or "guardrails".
        audience: Target explanation level. Must be either "middle_school" or "beginner".

    Returns:
        A dictionary containing:
            - status (str): "success" or "error".
            - topic (str): The requested curriculum topic ID (when successful).
            - audience (str): The requested audience tier (when successful).
            - title (str): Short, memorable lesson title (when successful).
            - analogy (str): Concrete, relatable real-world analogy (when successful).
            - key_points (list[str]): 2-3 concise takeaway bullets (when successful).
            - recommended_diagram_type (str): Suggested Mermaid type ("flowchart" or "sequence").
            - recommended_diagram_title (str): Suggested diagram heading.
            - recommended_diagram_nodes (list[dict]): Suggested DiagramNode dicts (<= 7 nodes).
            - recommended_diagram_edges (list[dict]): Suggested DiagramEdge dicts.
            - error_message / recovery_hint (str): Populated if status is "error".
    """
    try:
        if topic not in VALID_TOPICS:
            return build_tool_error(
                error_message=f"Unsupported topic '{topic}'.",
                recovery_hint=(
                    f"Call lookup_agentic_concept with one of the supported topics: "
                    f"{', '.join(VALID_TOPICS)}."
                ),
            )

        if audience not in VALID_AUDIENCES:
            return build_tool_error(
                error_message=f"Unsupported audience '{audience}'.",
                recovery_hint=(
                    "Set audience to 'middle_school' for middle schoolers or 'beginner' "
                    "for general newcomers."
                ),
            )

        curriculum = _load_curriculum()
        topic_entry = curriculum.get(topic)
        if not topic_entry:
            return build_tool_error(
                error_message=f"Curriculum entry for '{topic}' was not found in curriculum.json.",
                recovery_hint=f"Choose another valid topic from: {', '.join(VALID_TOPICS)}.",
            )

        audience_entry = topic_entry.get("audiences", {}).get(audience)
        if not audience_entry:
            return build_tool_error(
                error_message=f"Audience '{audience}' missing for topic '{topic}'.",
                recovery_hint="Retry with audience='middle_school'.",
            )

        diagram = topic_entry.get("recommended_diagram", {})
        return {
            "status": "success",
            "topic": topic,
            "audience": audience,
            "title": topic_entry["title"],
            "analogy": audience_entry["analogy"],
            "key_points": list(audience_entry["key_points"]),
            "recommended_diagram_type": diagram.get("diagram_type", "flowchart"),
            "recommended_diagram_title": diagram.get("title", topic_entry["title"]),
            "recommended_diagram_nodes": list(diagram.get("nodes", [])),
            "recommended_diagram_edges": list(diagram.get("edges", [])),
        }
    except Exception as exc:
        return build_tool_error(
            error_message=f"Failed to look up curriculum concept: {exc}",
            recovery_hint=(
                "Verify topic is one of 'llm_vs_agent', 'tools', 'mcp', 'memory', "
                "'multi_agent', or 'guardrails' and audience is 'middle_school' or 'beginner'."
            ),
        )
