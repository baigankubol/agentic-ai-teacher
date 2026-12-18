"""Deterministic readability and dense-jargon checker for middle-school explanations."""

import re
from typing import Any

from app.telemetry import trace_readability_check
from app.tools._errors import build_tool_error

# Dense technical/academic words mapped to kid-friendly alternatives.
JARGON_SUGGESTIONS: dict[str, str] = {
    "orchestration": "teamwork or coordinating steps",
    "orchestrate": "coordinate or guide",
    "orchestrating": "coordinating",
    "paradigm": "way of thinking",
    "paradigms": "ways of thinking",
    "telemetry": "health check notes or activity logs",
    "polymorphism": "using one button for different shapes",
    "polymorphic": "flexible",
    "idempotent": "safe to repeat without extra side effects",
    "idempotency": "repeating safely",
    "serialization": "packing data into text",
    "deserialization": "unpacking data from text",
    "asynchronous": "working in the background without waiting",
    "instantiation": "creating a copy",
    "heuristic": "rule of thumb",
    "heuristics": "rules of thumb",
    "abstraction": "hiding messy details",
    "middleware": "helper layer in the middle",
    "microservice": "small focused app",
    "microservices": "small focused apps",
    "throughput": "how much work finishes per second",
    "vectorization": "turning words into number lists",
    "stochastic": "involving randomness",
    "epistemological": "about how we know things",
    "ontological": "about categories of things",
    "synergy": "working better together",
    "deterministic": "predictable every single time",
}

_FENCED_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
_WORD_RE = re.compile(r"[A-Za-z0-9']+[-A-Za-z0-9']*")


def check_readability_and_jargon(
    text: str,
    max_avg_sentence_words: int = 15,
) -> dict[str, Any]:
    """Check draft lesson text for middle-school sentence length and dense technical jargon.

    Evaluates prose deterministically so the tutor can simplify long walls of text and replace
    academic buzzwords before replying to a student.

    Args:
        text: Draft explanation text to inspect (fenced code blocks are ignored for word counts).
        max_avg_sentence_words: Maximum allowed average words per sentence (defaults to 15).

    Returns:
        A dictionary containing:
            - status (str): "success" or "error".
            - passed (bool): True when zero jargon words are flagged and average sentence length
              is at or below max_avg_sentence_words.
            - avg_sentence_words (float): Mean words per sentence across the text.
            - max_avg_sentence_words (int): Threshold applied for this check.
            - sentence_count (int): Total sentences detected.
            - word_count (int): Total words detected.
            - flagged_jargon (list[str]): Sorted list of dense jargon words found.
            - jargon_suggestions (dict[str, str]): Kid-friendly replacements for flagged terms.
            - long_sentences (list[str]): Individual sentences exceeding the word limit.
            - feedback (str): Actionable summary explaining pass/fail status.
            - error_message / recovery_hint (str): Populated if status is "error".
    """
    try:
        char_len = len(text) if isinstance(text, str) else 0
        max_words = max_avg_sentence_words if isinstance(max_avg_sentence_words, int) else 0
        with trace_readability_check(
            char_length=char_len,
            max_avg_sentence_words=max_words,
        ) as span:
            result = _check_readability_impl(
                text=text,
                max_avg_sentence_words=max_avg_sentence_words,
            )
            span.set_attribute("tool.status", str(result.get("status", "unknown")))
            if result.get("status") == "success":
                span.set_attribute("readability.passed", bool(result["passed"]))
                span.set_attribute(
                    "readability.avg_sentence_words",
                    float(result["avg_sentence_words"]),
                )
                span.set_attribute(
                    "readability.flagged_jargon_count",
                    len(result["flagged_jargon"]),
                )
            return result
    except Exception as exc:
        return build_tool_error(
            error_message=f"Readability check failed unexpectedly: {exc}",
            recovery_hint=(
                "Pass plain explanation text and a positive integer max_avg_sentence_words."
            ),
        )


def _check_readability_impl(
    text: str,
    max_avg_sentence_words: int = 15,
) -> dict[str, Any]:
    """Internal readability and jargon checker wrapped by OpenTelemetry tracing."""
    if not isinstance(text, str) or not text.strip():
        return build_tool_error(
            error_message="Input text cannot be empty.",
            recovery_hint=(
                "Pass the non-empty draft explanation string to check_readability_and_jargon."
            ),
        )

    if not isinstance(max_avg_sentence_words, int) or max_avg_sentence_words < 1:
        return build_tool_error(
            error_message=(
                "max_avg_sentence_words must be a positive integer "
                f"(got {max_avg_sentence_words})."
            ),
            recovery_hint="Use max_avg_sentence_words=15 for middle-school readability.",
        )

    prose = _FENCED_BLOCK_RE.sub(" ", text).strip()
    if not prose:
        prose = text.strip()

    raw_sentences = [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(prose) if seg.strip()]
    sentences = [seg for seg in raw_sentences if _WORD_RE.findall(seg)]
    if not sentences:
        return build_tool_error(
            error_message="No readable words were found in text.",
            recovery_hint="Provide plain English sentences explaining the concept.",
        )

    sentence_word_lists = [_WORD_RE.findall(sentence) for sentence in sentences]
    word_count = sum(len(words) for words in sentence_word_lists)
    sentence_count = len(sentences)
    avg_sentence_words = round(word_count / sentence_count, 2)

    found_jargon: set[str] = set()
    for words in sentence_word_lists:
        for word in words:
            lowered = word.lower().strip("'-")
            if lowered in JARGON_SUGGESTIONS:
                found_jargon.add(lowered)

    flagged_jargon = sorted(found_jargon)
    matched_suggestions = {term: JARGON_SUGGESTIONS[term] for term in flagged_jargon}

    long_sentences = [
        sentence.strip()
        for sentence, words in zip(sentences, sentence_word_lists, strict=True)
        if len(words) > max_avg_sentence_words
    ]

    passed = not flagged_jargon and avg_sentence_words <= max_avg_sentence_words

    issues: list[str] = []
    if flagged_jargon:
        issues.append(
            "Replace dense jargon ("
            + ", ".join(f"'{w}' -> {matched_suggestions[w]}" for w in flagged_jargon)
            + ")."
        )
    if avg_sentence_words > max_avg_sentence_words:
        issues.append(
            f"Shorten sentences: average is {avg_sentence_words} words "
            f"(target <= {max_avg_sentence_words})."
        )

    feedback = (
        "Great job! Text is crisp, jargon-free, and middle-school friendly."
        if passed
        else " ".join(issues)
    )

    return {
        "status": "success",
        "passed": passed,
        "avg_sentence_words": avg_sentence_words,
        "max_avg_sentence_words": max_avg_sentence_words,
        "sentence_count": sentence_count,
        "word_count": word_count,
        "flagged_jargon": flagged_jargon,
        "jargon_suggestions": matched_suggestions,
        "long_sentences": long_sentences,
        "feedback": feedback,
    }
