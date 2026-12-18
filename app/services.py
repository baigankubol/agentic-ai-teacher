"""Persistent session service, memory service, and shared ADK Runner factory."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import structlog
from google.adk.memory import BaseMemoryService
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.memory.vertex_ai_memory_bank_service import VertexAiMemoryBankService
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService, DatabaseSessionService, VertexAiSessionService

from app.config import Settings, get_settings

if TYPE_CHECKING:
    from google.adk.apps import App

logger = structlog.get_logger(__name__)


def normalize_async_database_url(database_url: str) -> str:
    """Ensure SQLAlchemy database URLs specify an async driver for DatabaseSessionService.

    Args:
        database_url: Raw database connection string from environment or Secret Manager.

    Returns:
        Database URL guaranteed to use an async driver (aiosqlite or asyncpg).
    """
    url = database_url.strip()
    if url.startswith("postgres://"):
        return "postgresql+asyncpg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+asyncpg://" + url[len("postgresql://") :]
    if url.startswith("sqlite:///"):
        return "sqlite+aiosqlite:///" + url[len("sqlite:///") :]
    return url


def build_session_service(settings: Settings | None = None) -> BaseSessionService:
    """Create a persistent ADK session service for cloud or local environments.

    Uses VertexAiSessionService when AGENT_ENGINE_ID is configured, and falls back to
    DatabaseSessionService backed by DATABASE_URL (Cloud SQL Postgres or local SQLite).
    Never uses InMemorySessionService in application paths.

    Args:
        settings: Optional Settings override (defaults to cached get_settings()).

    Returns:
        Configured persistent BaseSessionService instance.
    """
    cfg = settings or get_settings()
    if cfg.agent_engine_id:
        logger.info(
            "initializing_vertex_ai_session_service",
            project=cfg.google_cloud_project,
            location=cfg.google_cloud_location,
            agent_engine_id=cfg.agent_engine_id,
        )
        return VertexAiSessionService(
            project=cfg.google_cloud_project,
            location=cfg.google_cloud_location,
            agent_engine_id=cfg.agent_engine_id,
        )

    db_url = normalize_async_database_url(cfg.database_url)
    if db_url.startswith("sqlite+aiosqlite:///"):
        sqlite_path = cfg.resolve_sqlite_path()
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("initializing_database_session_service", backend=db_url.split(":", 1)[0])
    return DatabaseSessionService(db_url=db_url)


def build_memory_service(settings: Settings | None = None) -> BaseMemoryService:
    """Create a long-term memory service matching the deployment environment.

    Uses VertexAiMemoryBankService when AGENT_ENGINE_ID is configured, otherwise uses
    SQLite-backed persistent memory locally (falling back to InMemoryMemoryService only if
    SqliteMemoryService is unavailable).

    Args:
        settings: Optional Settings override (defaults to cached get_settings()).

    Returns:
        Configured BaseMemoryService instance.
    """
    cfg = settings or get_settings()
    if cfg.agent_engine_id:
        logger.info(
            "initializing_vertex_ai_memory_bank_service",
            project=cfg.google_cloud_project,
            location=cfg.google_cloud_location,
            agent_engine_id=cfg.agent_engine_id,
        )
        return VertexAiMemoryBankService(
            project=cfg.google_cloud_project,
            location=cfg.google_cloud_location,
            agent_engine_id=cfg.agent_engine_id,
        )

    base_db = cfg.resolve_sqlite_path()
    memory_db_path: Path = base_db.with_name(f"{base_db.stem}_memory.db")
    memory_db_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from google.adk.memory._sqlite_memory_service import SqliteMemoryService

        logger.info("initializing_sqlite_memory_service", path=str(memory_db_path))
        return SqliteMemoryService(db_path=memory_db_path)
    except Exception as exc:
        logger.warning("sqlite_memory_unavailable_fallback", reason=str(exc))
        return InMemoryMemoryService()


@lru_cache(maxsize=1)
def get_session_service() -> BaseSessionService:
    """Return the shared singleton persistent session service."""
    return build_session_service()


@lru_cache(maxsize=1)
def get_memory_service() -> BaseMemoryService:
    """Return the shared singleton memory service."""
    return build_memory_service()


# Module-level shared service handles for convenient import by agent callbacks and FastAPI.
session_service: BaseSessionService = get_session_service()
memory_service: BaseMemoryService = get_memory_service()


def create_runner(
    app: App | None = None,
    *,
    session_service: BaseSessionService | None = None,
    memory_service: BaseMemoryService | None = None,
    auto_create_session: bool = True,
) -> Runner:
    """Construct a shared ADK Runner wired with persistent sessions and long-term memory.

    Args:
        app: Optional ADK App instance (defaults to `app.agent.adk_app`).
        session_service: Optional override for the persistent session service.
        memory_service: Optional override for the memory service.
        auto_create_session: Automatically create a session if missing on first turn.

    Returns:
        Configured ADK Runner ready for FastAPI or CLI/Web execution.
    """
    resolved_app = app
    if resolved_app is None:
        from app.agent import adk_app

        resolved_app = adk_app

    return Runner(
        app=resolved_app,
        session_service=session_service or get_session_service(),
        memory_service=memory_service or get_memory_service(),
        auto_create_session=auto_create_session,
    )
