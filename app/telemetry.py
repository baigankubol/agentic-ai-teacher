"""Structured JSON logging (structlog + Cloud Logging) and OpenTelemetry Cloud Trace setup."""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from typing import Any

import structlog
from google.cloud import logging as cloud_logging
from google.cloud.logging.handlers import CloudLoggingHandler
from opentelemetry import trace
from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter

from app.config import Settings, get_settings

REQUIRED_TELEMETRY_FIELDS: tuple[str, ...] = (
    "session_id",
    "user_id",
    "agent_name",
    "tool_name",
    "latency_ms",
    "correlation_id",
)

_LOGGING_CONFIGURED = False
_TRACER_PROVIDER: TracerProvider | None = None


def _ensure_agentops_fields(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Guarantee consistent AgentOps telemetry keys on every structured JSON log line."""
    for key in REQUIRED_TELEMETRY_FIELDS:
        event_dict.setdefault(key, None)
    return event_dict


def configure_logging(
    settings: Settings | None = None,
    *,
    force: bool = False,
) -> None:
    """Configure structlog JSON output with optional Google Cloud Logging handler.

    Args:
        settings: Optional Settings instance (defaults to get_settings()).
        force: Reconfigure handlers even if already initialized (useful for tests).
    """
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED and not force:
        return

    cfg = settings or get_settings()

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _ensure_agentops_fields,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(),
        ],
        foreign_pre_chain=shared_processors,
    )

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(formatter)

    app_root_logger = logging.getLogger("app")
    app_root_logger.handlers.clear()
    app_root_logger.addHandler(stream_handler)
    app_root_logger.setLevel(logging.INFO)
    app_root_logger.propagate = False

    if cfg.cloud_logging_enabled:
        try:
            gcp_client = cloud_logging.Client(project=cfg.google_cloud_project)
            cloud_handler = CloudLoggingHandler(gcp_client, name=cfg.app_name)
            cloud_handler.setFormatter(formatter)
            app_root_logger.addHandler(cloud_handler)
        except Exception as exc:
            # Emit structured fallback notice via stderr handler without failing startup.
            app_root_logger.warning(
                "cloud_logging_handler_unavailable: %s",
                exc,
            )

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )
    _LOGGING_CONFIGURED = True


def configure_tracing(
    settings: Settings | None = None,
    *,
    extra_exporter: SpanExporter | None = None,
    force: bool = False,
) -> TracerProvider:
    """Configure OpenTelemetry TracerProvider and optional CloudTraceSpanExporter.

    Args:
        settings: Optional Settings instance (defaults to get_settings()).
        extra_exporter: Optional synchronous SpanExporter (e.g. for unit test assertions).
        force: Rebuild the module TracerProvider even if already initialized.

    Returns:
        Configured OpenTelemetry TracerProvider.
    """
    global _TRACER_PROVIDER
    if _TRACER_PROVIDER is not None and not force and extra_exporter is None:
        return _TRACER_PROVIDER

    cfg = settings or get_settings()
    logger = structlog.get_logger(__name__)

    resource = Resource.create(
        {
            "service.name": cfg.app_name,
            "service.version": "0.1.0",
        }
    )
    provider = TracerProvider(resource=resource)

    if cfg.cloud_trace_enabled:
        try:
            cloud_exporter = CloudTraceSpanExporter(project_id=cfg.google_cloud_project)
            provider.add_span_processor(BatchSpanProcessor(cloud_exporter))
            logger.info(
                "cloud_trace_exporter_enabled",
                project_id=cfg.google_cloud_project,
            )
        except Exception as exc:
            logger.warning(
                "cloud_trace_exporter_unavailable",
                project_id=cfg.google_cloud_project,
                reason=str(exc),
            )

    if extra_exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(extra_exporter))

    # Set global OpenTelemetry TracerProvider once if still using the default proxy.
    current_provider = trace.get_tracer_provider()
    if not isinstance(current_provider, TracerProvider):
        trace.set_tracer_provider(provider)

    _TRACER_PROVIDER = provider
    return provider


def get_tracer(instrumenting_module_name: str = "app.telemetry") -> trace.Tracer:
    """Return an OpenTelemetry Tracer backed by the configured TracerProvider."""
    provider = _TRACER_PROVIDER or configure_tracing()
    return provider.get_tracer(instrumenting_module_name)


def configure_telemetry(settings: Settings | None = None) -> trace.Tracer:
    """Initialize both structured JSON logging and OpenTelemetry distributed tracing."""
    configure_logging(settings=settings)
    configure_tracing(settings=settings)
    return get_tracer()


@contextmanager
def trace_diagram_build(
    diagram_type: str,
    node_count: int,
    edge_count: int,
) -> Iterator[trace.Span]:
    """Create an OpenTelemetry span around deterministic Mermaid diagram validation/building."""
    tracer = get_tracer("app.tools.diagram_tools")
    with tracer.start_as_current_span("tool.build_simple_diagram") as span:
        span.set_attribute("tool.name", "build_simple_diagram")
        span.set_attribute("diagram.type", str(diagram_type))
        span.set_attribute("diagram.requested_nodes", node_count)
        span.set_attribute("diagram.requested_edges", edge_count)
        yield span


@contextmanager
def trace_readability_check(
    char_length: int,
    max_avg_sentence_words: int,
) -> Iterator[trace.Span]:
    """Create an OpenTelemetry span around deterministic readability and jargon analysis."""
    tracer = get_tracer("app.tools.readability_tools")
    with tracer.start_as_current_span("tool.check_readability_and_jargon") as span:
        span.set_attribute("tool.name", "check_readability_and_jargon")
        span.set_attribute("readability.input_chars", char_length)
        span.set_attribute("readability.max_avg_sentence_words", max_avg_sentence_words)
        yield span
