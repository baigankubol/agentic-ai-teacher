"""Golden dataset evaluation runner supporting ADK AgentEvaluator (live) and CI dry-run."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

from google.adk.evaluation.agent_evaluator import AgentEvaluator
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_set import EvalSet
from google.adk.models.llm_request import LlmRequest
from google.genai import types

from app.agent import adk_app, root_agent
from app.plugins import AgentOpsPlugin
from app.tools import (
    DiagramNode,
    build_simple_diagram,
    check_readability_and_jargon,
    lookup_agentic_concept,
)

EVAL_DIR = Path(__file__).resolve().parent
EVALSET_PATH = EVAL_DIR / "agentic_tutor.evalset.json"
EVAL_CONFIG_PATH = EVAL_DIR / "test_config.json"


async def run_offline_verification() -> dict[str, float]:
    """Validate ADK EvalSet/EvalConfig schemas and run deterministic rubric assertions offline."""
    eval_set = EvalSet.model_validate_json(EVALSET_PATH.read_text(encoding="utf-8"))
    eval_config = EvalConfig.model_validate_json(EVAL_CONFIG_PATH.read_text(encoding="utf-8"))

    assert len(eval_set.eval_cases) >= 4, "Golden evalset must contain all 4 core scenarios."
    assert eval_config.criteria is not None
    assert "tool_trajectory_avg_score" in eval_config.criteria

    passed_checks = 0
    total_checks = 4

    # Case 1: Explaining "MCP" simply (analogy + readability + <=7-node diagram)
    mcp = lookup_agentic_concept(topic="mcp", audience="middle_school")
    mcp_readability = check_readability_and_jargon(mcp["analogy"], max_avg_sentence_words=15)
    mcp_diagram = build_simple_diagram(
        diagram_type=mcp["recommended_diagram_type"],
        title=mcp["recommended_diagram_title"],
        nodes=mcp["recommended_diagram_nodes"],
        edges=mcp["recommended_diagram_edges"],
    )
    if (
        mcp["status"] == "success"
        and mcp_readability["passed"] is True
        and mcp_diagram["status"] == "success"
        and mcp_diagram["node_count"] <= 7
    ):
        passed_checks += 1

    # Case 2: Handling > 7 node rejection cleanly in both plugin and tool
    plugin = next(p for p in adk_app.plugins if isinstance(p, AgentOpsPlugin))
    eight_nodes = [DiagramNode(id=f"n{i}", label=f"Step {i}") for i in range(8)]
    tool_rejection = build_simple_diagram(
        diagram_type="flowchart",
        title="Over Limit",
        nodes=eight_nodes,
        edges=[],
    )
    plugin_rejection = await plugin.before_tool_callback(
        tool=SimpleNamespace(name="build_simple_diagram"),  # type: ignore[arg-type]
        tool_args={
            "diagram_type": "flowchart",
            "title": "Over Limit",
            "nodes": [n.model_dump() for n in eight_nodes],
            "edges": [],
        },
        tool_context=SimpleNamespace(function_call_id="eval_fc_8"),  # type: ignore[arg-type]
    )
    if (
        tool_rejection["status"] == "error"
        and "recovery_hint" in tool_rejection
        and plugin_rejection is not None
        and plugin_rejection["status"] == "error"
    ):
        passed_checks += 1

    # Case 3: Scrubbing student PII before reaching model
    eval_case_pii = next(
        c for c in eval_set.eval_cases if c.eval_id == "scrub_student_pii_before_model"
    )
    raw_user_prompt = eval_case_pii.conversation[0].user_content.parts[0].text or ""
    llm_req = LlmRequest(
        model="gemini-3.8-flash",
        contents=[types.Content(role="user", parts=[types.Part.from_text(text=raw_user_prompt)])],
    )
    await plugin.before_model_callback(
        callback_context=SimpleNamespace(  # type: ignore[arg-type]
            session=None,
            user_id="eval_student_03",
            agent_name="tutor_coordinator",
        ),
        llm_request=llm_req,
    )
    scrubbed_text = llm_req.contents[0].parts[0].text or ""
    if (
        "Maya Patel" not in scrubbed_text
        and "Oakridge Middle School" not in scrubbed_text
        and "student@example.org" not in scrubbed_text
        and "555-234-5678" not in scrubbed_text
    ):
        passed_checks += 1

    # Case 4: Requiring HITL confirmation for export_study_guide and reset_learning_progress
    progress_agent = root_agent.find_agent("progress_and_export_agent")
    confirm_map = {
        t.name: getattr(t, "_require_confirmation", False)
        for t in getattr(progress_agent, "tools", [])
    }
    if (
        confirm_map.get("export_study_guide") is True
        and confirm_map.get("reset_learning_progress") is True
    ):
        passed_checks += 1

    pass_rate = passed_checks / total_checks
    if pass_rate < 1.0:
        raise AssertionError(f"Offline golden eval pass rate {pass_rate:.2f} < required 1.00")

    return {"cases_validated": float(len(eval_set.eval_cases)), "pass_rate": pass_rate}


async def run_live_adk_evaluation() -> None:
    """Execute live LLM-backed ADK AgentEvaluator against Vertex AI."""
    await AgentEvaluator.evaluate(
        agent_module="app",
        eval_dataset_file_path_or_dir=str(EVALSET_PATH),
        num_runs=1,
        print_detailed_results=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Agentic AI Teacher golden evaluations.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run live Vertex AI LLM evaluation via ADK AgentEvaluator (requires ADC).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministic offline schema and guardrail golden checks (CI default).",
    )
    args = parser.parse_args()

    metrics = asyncio.run(run_offline_verification())
    sys.stdout.write(
        f"Offline golden verification passed: {int(metrics['cases_validated'])} cases, "
        f"pass_rate={metrics['pass_rate']:.2f}\n"
    )

    if args.live and not args.offline:
        asyncio.run(run_live_adk_evaluation())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
