"""Shared structured error helper for deterministic agent tools."""

from typing import Any


def build_tool_error(error_message: str, recovery_hint: str) -> dict[str, Any]:
    """Construct a standardized guided error payload for LLM self-correction.

    Args:
        error_message: Clear explanation of what went wrong during tool execution.
        recovery_hint: Actionable guidance telling the agent how to fix its next call.

    Returns:
        Dictionary with status="error", error_message, and recovery_hint.
    """
    return {
        "status": "error",
        "error_message": error_message,
        "recovery_hint": recovery_hint,
    }
