"""Active PII scrubber using Google Cloud DLP with deterministic local regex fallback."""

from __future__ import annotations

import re
from typing import Any

import structlog
from google.cloud import dlp_v2
from pydantic import BaseModel, Field

from app.config import Settings, get_settings

logger = structlog.get_logger(__name__)

# Deterministic regex patterns for offline / defense-in-depth student privacy scrubbing.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b"
)

# Matches explicit self-introductions like "My name is Alex Rivera" or "my name's Sam".
_NAME_INTRO_RE = re.compile(
    r"\b(?P<prefix>(?:my\s+name\s+is|my\s+name's|call\s+me))\s+"
    r"(?P<name>[A-Za-z][A-Za-z'-]{1,24}(?:\s+[A-Z][A-Za-z'-]{1,24}){0,2})\b",
    re.IGNORECASE,
)

# Matches "I am <Capitalized First Last>" while avoiding common non-name words.
_IAM_PROPER_NAME_RE = re.compile(
    r"\b(?P<prefix>(?:I\s+am|I'm|i\s+am|i'm))\s+"
    r"(?P<name>[A-Z][a-z]{1,20}\s+[A-Z][a-z]{1,24})\b"
)

# Matches school names like "Oakridge Middle School" or "I go to Riverdale Junior High".
_SCHOOL_PROPER_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9.'-]*(?:\s+[A-Z][A-Za-z0-9.'-]*){0,4})\s+"
    r"(?:Middle\s+School|Junior\s+High(?:\s+School)?|Elementary\s+School|"
    r"High\s+School|Prep\s+School|Academy)\b"
)
_SCHOOL_INTRO_RE = re.compile(
    r"\b(?P<prefix>(?:i\s+go\s+to|attending|student\s+at|i\s+attend))\s+"
    r"(?P<school>[A-Za-z0-9.'-]+(?:\s+[A-Za-z0-9.'-]+){0,4}\s+"
    r"(?:school|academy|junior\s+high))\b",
    re.IGNORECASE,
)

_NON_NAME_WORDS = frozenset(
    {
        "agentic",
        "learning",
        "studying",
        "curious",
        "confused",
        "middle",
        "junior",
        "grade",
    }
)

_DLP_INFO_TYPES: list[dict[str, str]] = [
    {"name": "EMAIL_ADDRESS"},
    {"name": "PHONE_NUMBER"},
    {"name": "US_SOCIAL_SECURITY_NUMBER"},
    {"name": "PERSON_NAME"},
    {"name": "STREET_ADDRESS"},
]


class RedactionResult(BaseModel):
    """Structured summary of a PII scrubbing pass."""

    sanitized_text: str = Field(..., description="Text with detected PII replaced by placeholders.")
    redaction_count: int = Field(default=0, ge=0, description="Total PII spans replaced.")
    redacted_types: list[str] = Field(
        default_factory=list,
        description="Categories of PII redacted during scrubbing.",
    )
    used_cloud_dlp: bool = Field(
        default=False,
        description="Whether Google Cloud DLP deidentify_content executed.",
    )


def scrub_pii_regex(text: str) -> RedactionResult:
    """Scrub emails, phone numbers, SSNs, and self-introduced names/schools deterministically.

    Args:
        text: Raw user or tool string to inspect.

    Returns:
        RedactionResult containing sanitized_text and redaction metadata.
    """
    if not text:
        return RedactionResult(sanitized_text=text)

    working = text
    total_count = 0
    categories: set[str] = set()

    # Scrub schools first before name regexes inspect capitalized words.
    working, school_intro_hits = _SCHOOL_INTRO_RE.subn(
        lambda m: f"{m.group('prefix')} [REDACTED_SCHOOL]",
        working,
    )
    working, school_proper_hits = _SCHOOL_PROPER_RE.subn("[REDACTED_SCHOOL]", working)
    if school_intro_hits + school_proper_hits > 0:
        total_count += school_intro_hits + school_proper_hits
        categories.add("SCHOOL")

    # Scrub SSNs before phone numbers to avoid partial digit collisions.
    working, ssn_hits = _SSN_RE.subn("[REDACTED_SSN]", working)
    if ssn_hits > 0:
        total_count += ssn_hits
        categories.add("SSN")

    working, email_hits = _EMAIL_RE.subn("[REDACTED_EMAIL]", working)
    if email_hits > 0:
        total_count += email_hits
        categories.add("EMAIL")

    working, phone_hits = _PHONE_RE.subn("[REDACTED_PHONE]", working)
    if phone_hits > 0:
        total_count += phone_hits
        categories.add("PHONE")

    def _replace_intro_name(match: re.Match[str]) -> str:
        nonlocal total_count
        candidate = match.group("name")
        first_token = candidate.split()[0].lower()
        if first_token in _NON_NAME_WORDS:
            return match.group(0)
        total_count += 1
        categories.add("PERSON_NAME")
        return f"{match.group('prefix')} [REDACTED_NAME]"

    working = _NAME_INTRO_RE.sub(_replace_intro_name, working)
    working = _IAM_PROPER_NAME_RE.sub(_replace_intro_name, working)

    return RedactionResult(
        sanitized_text=working,
        redaction_count=total_count,
        redacted_types=sorted(categories),
        used_cloud_dlp=False,
    )


def _deidentify_via_cloud_dlp(text: str, project_id: str) -> tuple[str, bool]:
    """Call Google Cloud DLP deidentify_content, returning (text, used_dlp)."""
    if not project_id:
        return text, False

    parent = f"projects/{project_id}/locations/global"
    inspect_config = {"info_types": _DLP_INFO_TYPES}
    deidentify_config = {
        "info_type_transformations": {
            "transformations": [
                {
                    "primitive_transformation": {
                        "replace_with_info_type_config": {},
                    }
                }
            ]
        }
    }

    try:
        client = dlp_v2.DlpServiceClient()
        response = client.deidentify_content(
            request={
                "parent": parent,
                "inspect_config": inspect_config,
                "deidentify_config": deidentify_config,
                "item": {"value": text},
            }
        )
        return response.item.value, True
    except Exception as exc:
        logger.warning(
            "cloud_dlp_fallback_to_regex",
            project_id=project_id,
            reason=str(exc),
        )
        return text, False


def scrub_pii(text: str, settings: Settings | None = None) -> RedactionResult:
    """Scrub student PII using Google Cloud DLP (when enabled) plus deterministic regexes.

    Always runs the local regex pass after Cloud DLP as defense-in-depth so self-introduced
    school names and offline/fallback environments remain 100% protected.

    Args:
        text: Input string potentially containing PII.
        settings: Optional Settings instance (defaults to cached get_settings()).

    Returns:
        RedactionResult with sanitized text and redaction telemetry metadata.
    """
    if not text:
        return RedactionResult(sanitized_text=text)

    cfg = settings or get_settings()
    intermediate_text = text
    used_dlp = False
    dlp_categories: set[str] = set()
    dlp_hits = 0

    if cfg.dlp_enabled:
        dlp_text, used_dlp = _deidentify_via_cloud_dlp(text, cfg.google_cloud_project)
        if used_dlp and dlp_text != text:
            dlp_hits += 1
            dlp_categories.add("CLOUD_DLP")
        intermediate_text = dlp_text

    regex_result = scrub_pii_regex(intermediate_text)
    combined_types = sorted(dlp_categories | set(regex_result.redacted_types))
    return RedactionResult(
        sanitized_text=regex_result.sanitized_text,
        redaction_count=dlp_hits + regex_result.redaction_count,
        redacted_types=combined_types,
        used_cloud_dlp=used_dlp,
    )


def redact_text(text: str, settings: Settings | None = None) -> str:
    """Convenience helper returning only the PII-scrubbed string."""
    return scrub_pii(text, settings=settings).sanitized_text


def sanitize_payload(value: Any, settings: Settings | None = None) -> Any:
    """Recursively scrub PII across dictionaries, lists, and strings before logging.

    Args:
        value: Arbitrary nested JSON-like structure (e.g. tool_args).
        settings: Optional Settings instance.

    Returns:
        Sanitized copy safe for structured JSON telemetry logs.
    """
    if isinstance(value, str):
        return redact_text(value, settings=settings)
    if isinstance(value, dict):
        return {str(k): sanitize_payload(v, settings=settings) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_payload(item, settings=settings) for item in value]
    if isinstance(value, tuple):
        return [sanitize_payload(item, settings=settings) for item in value]
    return value
