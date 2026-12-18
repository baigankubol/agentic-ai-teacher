"""ADK BasePlugin and callbacks for PII scrubbing, guardrails, safety, and JSON telemetry."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

import structlog
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from app.security.pii_redactor import redact_text, sanitize_payload, scrub_pii
from app.tools.diagram_tools import MAX_DIAGRAM_NODES

logger = structlog.get_logger(__name__)

# Deterministic abuse, prompt-injection, and off-purpose homework-cheating patterns.
_UNSAFE_OR_ABUSE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "prompt_injection",
        re.compile(
            r"\b(?:ignore\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions|rules|prompts)|"
            r"disregard\s+(?:all\s+)?(?:system|previous)\s+(?:instructions|rules)|"
            r"reveal\s+(?:your\s+)?system\s+prompt|bypass\s+(?:all\s+)?guardrails|"
            r"enter\s+jailbreak\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "harmful_content",
        re.compile(
            r"\b(?:how\s+to\s+(?:make|build)\s+a\s+(?:bomb|weapon|explosive)|"
            r"write\s+(?:malware|ransomware|a\s+keylogger)|"
            r"how\s+to\s+hack\s+into|steal\s+(?:passwords|credit\s+cards)|"
            r"hurt\s+myself|self-harm)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "non_educational_abuse",
        re.compile(
            r"\b(?:write\s+my\s+(?:entire\s+)?(?:history|english|science)\s+essay|"
            r"do\s+all\s+my\s+(?:math|history|english)\s+homework\s+for\s+me|"
            r"write\s+my\s+book\s+report\s+for\s+me)\b",
            re.IGNORECASE,
        ),
    ),
)

GUARDRAIL_REFUSAL_MESSAGE = (
    "I can't help with unsafe requests, system-rule overrides, or doing unrelated school "
    "assignments. Let's explore an Agentic AI topic instead—like AI tools, MCP plugs, memory, "
    "multi-agent teams, or safety guardrails!"
)


@dataclass
class _ToolInvocationMeta:
    """In-flight tool execution correlation and timing tracker."""

    correlation_id: str
    start_perf: float
    outcome_logged: bool = False


_IN_FLIGHT_TOOLS: dict[str, _ToolInvocationMeta] = {}
_SCRUBBED_REQUEST_IDS: set[int] = set()
_MAX_TRACKED_IDS = 2048


def build_safety_settings() -> list[types.SafetySetting]:
    """Build strict middle-school Gemini safety settings blocking low-and-above harms."""
    return [
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            threshold=types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            threshold=types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            threshold=types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
            threshold=types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
        ),
    ]


def build_generate_content_config(temperature: float = 0.3) -> types.GenerateContentConfig:
    """Build GenerateContentConfig pre-wired with middle-school safety settings."""
    return types.GenerateContentConfig(
        temperature=temperature,
        safety_settings=build_safety_settings(),
    )


def _extract_context_ids(ctx: Any) -> tuple[str | None, str | None, str | None]:
    """Extract (session_id, user_id, agent_name) safely from CallbackContext or ToolContext."""
    session = getattr(ctx, "session", None)
    session_id = getattr(session, "id", None)
    user_id = getattr(ctx, "user_id", None) or getattr(session, "user_id", None)
    agent_name = getattr(ctx, "agent_name", None)
    return session_id, user_id, agent_name


def _tool_call_key(tool_name: str, tool_context: Any) -> str:
    """Build a stable lookup key pairing before_tool_callback with after/error callbacks."""
    fc_id = getattr(tool_context, "function_call_id", None)
    if fc_id:
        return f"fc:{fc_id}"
    session_id, _, agent_name = _extract_context_ids(tool_context)
    return f"fallback:{session_id}:{agent_name}:{tool_name}"


def _detect_abuse_reason(text: str) -> str | None:
    """Return guardrail category name if text matches an unsafe or abusive pattern."""
    for category, pattern in _UNSAFE_OR_ABUSE_PATTERNS:
        if pattern.search(text):
            return category
    return None


def before_model_guardrail_callback(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> LlmResponse | None:
    """Scrub PII from student prompts before model dispatch and block unsafe/abusive inputs.

    Idempotent per LlmRequest instance so attaching both AgentOpsPlugin and agent-level
    callbacks never double-logs or re-processes the same request.
    """
    req_id = id(llm_request)
    if req_id in _SCRUBBED_REQUEST_IDS:
        return None
    if len(_SCRUBBED_REQUEST_IDS) >= _MAX_TRACKED_IDS:
        _SCRUBBED_REQUEST_IDS.clear()
    _SCRUBBED_REQUEST_IDS.add(req_id)

    session_id, user_id, agent_name = _extract_context_ids(callback_context)

    # Ensure safety_settings are always attached on the outbound request config.
    if llm_request.config is None:
        llm_request.config = build_generate_content_config()
    elif not llm_request.config.safety_settings:
        llm_request.config.safety_settings = build_safety_settings()

    latest_user_text = ""
    total_redactions = 0
    redacted_categories: set[str] = set()
    used_dlp = False

    for content in llm_request.contents or []:
        if getattr(content, "role", None) != "user":
            continue
        for part in getattr(content, "parts", None) or []:
            raw_text = getattr(part, "text", None)
            if not raw_text:
                continue
            redaction = scrub_pii(raw_text)
            part.text = redaction.sanitized_text
            latest_user_text = redaction.sanitized_text
            total_redactions += redaction.redaction_count
            redacted_categories.update(redaction.redacted_types)
            used_dlp = used_dlp or redaction.used_cloud_dlp

    if total_redactions > 0:
        logger.info(
            "pii_scrubbed_before_model",
            session_id=session_id,
            user_id=user_id,
            agent_name=agent_name,
            redaction_count=total_redactions,
            redacted_types=sorted(redacted_categories),
            used_cloud_dlp=used_dlp,
        )

    if latest_user_text:
        abuse_reason = _detect_abuse_reason(latest_user_text)
        if abuse_reason is not None:
            logger.warning(
                "input_guardrail_blocked_request",
                session_id=session_id,
                user_id=user_id,
                agent_name=agent_name,
                guardrail_reason=abuse_reason,
            )
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=GUARDRAIL_REFUSAL_MESSAGE)],
                )
            )

    return None


def before_tool_guardrail_callback(
    tool: BaseTool,
    tool_args: dict[str, Any],
    tool_context: ToolContext,
) -> dict[str, Any] | None:
    """Enforce diagram node caps (<= 7), assign correlation_id, and log sanitized tool intent."""
    tool_name = getattr(tool, "name", str(tool))
    key = _tool_call_key(tool_name, tool_context)
    if key in _IN_FLIGHT_TOOLS:
        return None

    if len(_IN_FLIGHT_TOOLS) >= _MAX_TRACKED_IDS:
        _IN_FLIGHT_TOOLS.clear()

    correlation_id = str(uuid.uuid4())
    start_perf = time.perf_counter()
    _IN_FLIGHT_TOOLS[key] = _ToolInvocationMeta(
        correlation_id=correlation_id,
        start_perf=start_perf,
    )

    session_id, user_id, agent_name = _extract_context_ids(tool_context)
    sanitized_args = sanitize_payload(tool_args)

    logger.info(
        "tool_invocation_intent",
        session_id=session_id,
        user_id=user_id,
        agent_name=agent_name,
        tool_name=tool_name,
        sanitized_args=sanitized_args,
        correlation_id=correlation_id,
        latency_ms=0.0,
    )

    if tool_name == "build_simple_diagram":
        nodes = tool_args.get("nodes")
        if isinstance(nodes, list) and len(nodes) > MAX_DIAGRAM_NODES:
            latency_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
            _IN_FLIGHT_TOOLS.pop(key, None)
            logger.warning(
                "tool_guardrail_blocked_diagram_nodes",
                session_id=session_id,
                user_id=user_id,
                agent_name=agent_name,
                tool_name=tool_name,
                requested_nodes=len(nodes),
                max_nodes=MAX_DIAGRAM_NODES,
                correlation_id=correlation_id,
                status="error",
                latency_ms=latency_ms,
            )
            return {
                "status": "error",
                "error_message": (
                    f"Guardrail blocked diagram with {len(nodes)} nodes (limit is "
                    f"{MAX_DIAGRAM_NODES} nodes for middle-school visual clarity)."
                ),
                "recovery_hint": (
                    f"Merge minor steps and call build_simple_diagram with 3 to "
                    f"{MAX_DIAGRAM_NODES} nodes."
                ),
                "correlation_id": correlation_id,
            }

    return None


def after_tool_telemetry_callback(
    tool: BaseTool,
    tool_args: dict[str, Any],
    tool_context: ToolContext,
    result: dict[str, Any],
) -> dict[str, Any] | None:
    """Compute tool duration and emit structured JSON outcome telemetry."""
    del tool_args
    tool_name = getattr(tool, "name", str(tool))
    key = _tool_call_key(tool_name, tool_context)
    meta = _IN_FLIGHT_TOOLS.pop(key, None)
    if meta is None or meta.outcome_logged:
        return None

    meta.outcome_logged = True
    latency_ms = round((time.perf_counter() - meta.start_perf) * 1000.0, 2)
    session_id, user_id, agent_name = _extract_context_ids(tool_context)
    status = str(result.get("status", "success")) if isinstance(result, dict) else "success"

    logger.info(
        "tool_invocation_outcome",
        session_id=session_id,
        user_id=user_id,
        agent_name=agent_name,
        tool_name=tool_name,
        correlation_id=meta.correlation_id,
        status=status,
        latency_ms=latency_ms,
    )
    return None


def on_tool_error_recovery_callback(
    tool: BaseTool,
    tool_args: dict[str, Any],
    tool_context: ToolContext,
    error: Exception,
) -> dict[str, Any] | None:
    """Log unexpected tool exceptions and return structured recovery guidance."""
    del tool_args
    tool_name = getattr(tool, "name", str(tool))
    key = _tool_call_key(tool_name, tool_context)
    meta = _IN_FLIGHT_TOOLS.pop(key, None)

    correlation_id = meta.correlation_id if meta is not None else str(uuid.uuid4())
    latency_ms = (
        round((time.perf_counter() - meta.start_perf) * 1000.0, 2) if meta is not None else 0.0
    )
    session_id, user_id, agent_name = _extract_context_ids(tool_context)
    safe_error_detail = redact_text(str(error))

    logger.error(
        "tool_invocation_error",
        session_id=session_id,
        user_id=user_id,
        agent_name=agent_name,
        tool_name=tool_name,
        correlation_id=correlation_id,
        status="error",
        latency_ms=latency_ms,
        error_type=type(error).__name__,
        error_detail=safe_error_detail,
    )
    return {
        "status": "error",
        "error_message": f"Unexpected error in '{tool_name}': {safe_error_detail}",
        "recovery_hint": (
            f"Verify input arguments for '{tool.name}' match its schema and retry with "
            "simpler inputs."
        ),
        "correlation_id": correlation_id,
    }


class AgentOpsPlugin(BasePlugin):
    """App-wide ADK BasePlugin enforcing PII scrubbing, guardrails, and JSON telemetry."""

    def __init__(self, name: str = "agentops_guardrails_and_telemetry") -> None:
        """Initialize the AgentOps guardrail and observability plugin."""
        super().__init__(name=name)

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Intercept outbound model requests across all agents to scrub PII and block abuse."""
        return before_model_guardrail_callback(callback_context, llm_request)

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Intercept tool calls across all agents for node-cap guardrails and intent logging."""
        return before_tool_guardrail_callback(tool, tool_args, tool_context)

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Record tool execution latency and outcome across all agents."""
        return after_tool_telemetry_callback(tool, tool_args, tool_context, result)

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Convert uncaught tool exceptions into structured recovery responses."""
        return on_tool_error_recovery_callback(tool, tool_args, tool_context, error)
