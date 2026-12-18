"""Deterministic Mermaid diagram builder with strict Pydantic validation."""

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.telemetry import trace_diagram_build
from app.tools._errors import build_tool_error

MAX_DIAGRAM_NODES = 7
_NODE_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_RESERVED_MERMAID_IDS = frozenset({"end", "graph", "flowchart", "subgraph", "style", "class"})


class DiagramNode(BaseModel):
    """A visual node in a student-friendly Mermaid diagram."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(
        ...,
        min_length=1,
        max_length=32,
        description="Unique alphanumeric identifier starting with a letter (e.g. 'agent_brain').",
    )
    label: str = Field(
        ...,
        min_length=1,
        max_length=80,
        description="Short, clear label shown inside the diagram box.",
    )
    shape: Literal["rect", "round", "diamond", "circle"] = Field(
        default="round",
        description="Visual node shape used in flowcharts ('rect', 'round', 'diamond', 'circle').",
    )


class DiagramEdge(BaseModel):
    """A directed arrow connecting two DiagramNode items."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(
        ...,
        min_length=1,
        max_length=32,
        description="Node ID where the arrow starts (must exist in nodes).",
    )
    target: str = Field(
        ...,
        min_length=1,
        max_length=32,
        description="Node ID where the arrow points (must exist in nodes).",
    )
    label: str = Field(
        default="",
        max_length=60,
        description="Optional short phrase placed on the arrow (e.g. 'calls tool').",
    )


def _sanitize_text(value: str) -> str:
    """Clean quotes and line breaks so Mermaid syntax stays valid."""
    cleaned = " ".join(value.replace('"', "'").splitlines()).strip()
    return cleaned


def _safe_mermaid_id(raw_id: str) -> str:
    """Avoid reserved Mermaid keywords like 'end' while preserving readability."""
    if raw_id.lower() in _RESERVED_MERMAID_IDS:
        return f"node_{raw_id}"
    return raw_id


def _format_flowchart_node(node: DiagramNode) -> str:
    """Render a single Mermaid flowchart node declaration with safely quoted label."""
    safe_id = _safe_mermaid_id(node.id)
    label = _sanitize_text(node.label)
    if node.shape == "rect":
        return f'    {safe_id}["{label}"]'
    if node.shape == "diamond":
        return f'    {safe_id}{{"{label}"}}'
    if node.shape == "circle":
        return f'    {safe_id}(("{label}"))'
    return f'    {safe_id}("{label}")'


def build_simple_diagram(
    diagram_type: Literal["flowchart", "sequence"],
    title: str,
    nodes: list[DiagramNode],
    edges: list[DiagramEdge],
) -> dict[str, Any]:
    """Build validated, kid-friendly Mermaid diagram syntax from typed nodes and edges.

    Enforces cognitive-load limits (at most 7 nodes) and referential integrity (every edge
    must reference declared node IDs) so middle schoolers always get crisp, unbroken visuals.

    Args:
        diagram_type: Mermaid diagram style to generate. Must be "flowchart" or "sequence".
        title: Concise heading describing what the diagram illustrates.
        nodes: List of 1 to 7 DiagramNode items defining actors or steps.
        edges: List of DiagramEdge connections linking declared node IDs.

    Returns:
        A dictionary containing:
            - status (str): "success" or "error".
            - diagram_type (str): "flowchart" or "sequence" (when successful).
            - title (str): Cleaned diagram title (when successful).
            - node_count (int): Number of validated nodes (when successful).
            - edge_count (int): Number of validated edges (when successful).
            - mermaid_code (str): Ready-to-render Mermaid diagram code (when successful).
            - error_message / recovery_hint (str): Populated if status is "error".
    """
    try:
        req_nodes = len(nodes) if isinstance(nodes, list) else 0
        req_edges = len(edges) if isinstance(edges, list) else 0
        with trace_diagram_build(
            diagram_type=str(diagram_type),
            node_count=req_nodes,
            edge_count=req_edges,
        ) as span:
            result = _build_simple_diagram_impl(
                diagram_type=diagram_type,
                title=title,
                nodes=nodes,
                edges=edges,
            )
            span.set_attribute("tool.status", str(result.get("status", "unknown")))
            if result.get("status") == "success":
                span.set_attribute("diagram.validated_nodes", int(result["node_count"]))
            return result
    except ValidationError as exc:
        return build_tool_error(
            error_message=f"Invalid node or edge schema: {exc.errors()[0]['msg']}",
            recovery_hint=(
                "Provide nodes as [{id, label, shape?}] and edges as [{source, target, label?}] "
                "with non-empty strings."
            ),
        )
    except Exception as exc:
        return build_tool_error(
            error_message=f"Failed to build diagram: {exc}",
            recovery_hint=(
                "Check that diagram_type is 'flowchart' or 'sequence', nodes has 1-7 items, "
                "and all edge source/target IDs match declared node IDs."
            ),
        )


def _build_simple_diagram_impl(
    diagram_type: Literal["flowchart", "sequence"],
    title: str,
    nodes: list[DiagramNode],
    edges: list[DiagramEdge],
) -> dict[str, Any]:
    """Internal implementation wrapped by OpenTelemetry tracing and error guards."""
    if diagram_type not in ("flowchart", "sequence"):
        return build_tool_error(
            error_message=f"Unsupported diagram_type '{diagram_type}'.",
            recovery_hint="Set diagram_type to either 'flowchart' or 'sequence'.",
        )

    clean_title = _sanitize_text(title)
    if not clean_title:
        return build_tool_error(
            error_message="Diagram title cannot be empty.",
            recovery_hint="Provide a short descriptive title such as 'How an AI Agent Works'.",
        )

    if not nodes:
        return build_tool_error(
            error_message="Diagram must contain at least 1 node.",
            recovery_hint="Pass 2 to 7 DiagramNode objects in the nodes list.",
        )

    if len(nodes) > MAX_DIAGRAM_NODES:
        return build_tool_error(
            error_message=(
                f"Diagram has {len(nodes)} nodes, exceeding the maximum of "
                f"{MAX_DIAGRAM_NODES} nodes."
            ),
            recovery_hint=(
                f"Combine minor steps so the diagram has {MAX_DIAGRAM_NODES} or fewer nodes."
            ),
        )

    validated_nodes: list[DiagramNode] = []
    seen_ids: set[str] = set()
    for idx, raw_node in enumerate(nodes):
        node = DiagramNode.model_validate(raw_node)
        if not _NODE_ID_PATTERN.match(node.id):
            return build_tool_error(
                error_message=(
                    f"Invalid node id '{node.id}' at index {idx}. IDs must start with a "
                    "letter and contain only letters, numbers, or underscores."
                ),
                recovery_hint=(
                    "Rename node IDs using simple snake_case like 'agent' or 'step_1'."
                ),
            )
        if node.id in seen_ids:
            return build_tool_error(
                error_message=f"Duplicate node id '{node.id}' found in nodes.",
                recovery_hint="Give every DiagramNode a unique id.",
            )
        seen_ids.add(node.id)
        validated_nodes.append(node)

    validated_edges: list[DiagramEdge] = []
    for idx, raw_edge in enumerate(edges):
        edge = DiagramEdge.model_validate(raw_edge)
        missing_endpoints = [
            endpoint for endpoint in (edge.source, edge.target) if endpoint not in seen_ids
        ]
        if missing_endpoints:
            valid_list = ", ".join(sorted(seen_ids))
            missing_str = ", ".join(missing_endpoints)
            return build_tool_error(
                error_message=(
                    f"Edge at index {idx} references unknown node ID(s): {missing_str}."
                ),
                recovery_hint=(
                    "Ensure every edge source and target matches a declared node ID: "
                    f"{valid_list} (or add the node if total <= {MAX_DIAGRAM_NODES})."
                ),
            )
        validated_edges.append(edge)

    lines: list[str] = [
        "---",
        f"title: {clean_title}",
        "---",
    ]

    if diagram_type == "flowchart":
        lines.append("flowchart LR")
        for node in validated_nodes:
            lines.append(_format_flowchart_node(node))
        for edge in validated_edges:
            src = _safe_mermaid_id(edge.source)
            dst = _safe_mermaid_id(edge.target)
            edge_label = _sanitize_text(edge.label)
            if edge_label:
                lines.append(f'    {src} -->|"{edge_label}"| {dst}')
            else:
                lines.append(f"    {src} --> {dst}")
    else:
        lines.append("sequenceDiagram")
        for node in validated_nodes:
            safe_id = _safe_mermaid_id(node.id)
            label = _sanitize_text(node.label)
            lines.append(f'    participant {safe_id} as "{label}"')
        for edge in validated_edges:
            src = _safe_mermaid_id(edge.source)
            dst = _safe_mermaid_id(edge.target)
            msg = _sanitize_text(edge.label) or "step"
            lines.append(f"    {src}->>{dst}: {msg}")

    mermaid_code = "\n".join(lines)
    return {
        "status": "success",
        "diagram_type": diagram_type,
        "title": clean_title,
        "node_count": len(validated_nodes),
        "edge_count": len(validated_edges),
        "mermaid_code": mermaid_code,
    }
