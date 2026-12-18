"""Application configuration, model routing, and Google Cloud Secret Manager integration."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import structlog
from google.cloud import secretmanager
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = structlog.get_logger(__name__)

ModelTier = Literal["fast", "reasoning"]

# Secret IDs in Google Cloud Secret Manager mapped to Settings attribute names.
SECRET_MANAGED_FIELDS: dict[str, str] = {
    "DATABASE_URL": "agentic-ai-teacher-database-url",
}


def access_secret_version(
    project_id: str,
    secret_id: str,
    version_id: str = "latest",
) -> str | None:
    """Fetch a secret payload from Google Cloud Secret Manager.

    Args:
        project_id: Google Cloud project ID hosting the secret.
        secret_id: Identifier of the secret in Secret Manager.
        version_id: Secret version to read (defaults to "latest").

    Returns:
        Decoded secret string if found and accessible, otherwise None.
    """
    if not project_id:
        return None
    name = f"projects/{project_id}/secrets/{secret_id}/versions/{version_id}"
    try:
        client = secretmanager.SecretManagerServiceClient()
        response = client.access_secret_version(request={"name": name})
        return response.payload.data.decode("utf-8").strip()
    except Exception as exc:
        logger.warning(
            "secret_manager_fallback_to_env",
            secret_id=secret_id,
            project_id=project_id,
            reason=str(exc),
        )
        return None


class Settings(BaseSettings):
    """Strongly typed runtime settings supporting Vertex AI ADC and Secret Manager."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    APP_NAME: str = Field(default="agentic_ai_teacher")
    GOOGLE_GENAI_USE_VERTEXAI: bool = Field(default=True)
    GOOGLE_CLOUD_PROJECT: str = Field(default="your-gcp-project-id")
    GOOGLE_CLOUD_LOCATION: str = Field(default="global")

    FAST_MODEL: str = Field(default="gemini-3.8-flash")
    REASONING_MODEL: str = Field(default="gemini-4-neon")

    DATABASE_URL: str = Field(default="sqlite+aiosqlite:///./agentic_ai_teacher.db")
    AGENT_ENGINE_ID: str = Field(default="")
    EXPORTS_DIR: Path = Field(default=Path("exports"))

    COMPACTION_INTERVAL: int = Field(default=6, gt=0)
    COMPACTION_OVERLAP_SIZE: int = Field(default=2, ge=0)

    USE_SECRET_MANAGER: bool = Field(default=False)
    CLOUD_TRACE_ENABLED: bool = Field(default=False)
    CLOUD_LOGGING_ENABLED: bool = Field(default=False)
    DLP_ENABLED: bool = Field(default=False)

    @model_validator(mode="after")
    def inject_secrets_when_enabled(self) -> Settings:
        """Populate secret-backed settings from Secret Manager when enabled."""
        if not self.USE_SECRET_MANAGER:
            return self

        for attr_name, secret_id in SECRET_MANAGED_FIELDS.items():
            secret_value = access_secret_version(
                project_id=self.GOOGLE_CLOUD_PROJECT,
                secret_id=secret_id,
            )
            if secret_value:
                object.__setattr__(self, attr_name, secret_value)
        return self

    @property
    def app_name(self) -> str:
        """Lowercase convenience accessor for APP_NAME."""
        return self.APP_NAME

    @property
    def fast_model(self) -> str:
        """Lowercase convenience accessor for FAST_MODEL."""
        return self.FAST_MODEL

    @property
    def reasoning_model(self) -> str:
        """Lowercase convenience accessor for REASONING_MODEL."""
        return self.REASONING_MODEL

    @property
    def database_url(self) -> str:
        """Lowercase convenience accessor for DATABASE_URL."""
        return self.DATABASE_URL

    @property
    def agent_engine_id(self) -> str:
        """Cleaned convenience accessor for AGENT_ENGINE_ID."""
        return self.AGENT_ENGINE_ID.strip()

    @property
    def google_cloud_project(self) -> str:
        """Lowercase convenience accessor for GOOGLE_CLOUD_PROJECT."""
        return self.GOOGLE_CLOUD_PROJECT

    @property
    def google_cloud_location(self) -> str:
        """Lowercase convenience accessor for GOOGLE_CLOUD_LOCATION."""
        return self.GOOGLE_CLOUD_LOCATION

    @property
    def use_secret_manager(self) -> bool:
        """Lowercase convenience accessor for USE_SECRET_MANAGER."""
        return self.USE_SECRET_MANAGER

    @property
    def cloud_trace_enabled(self) -> bool:
        """Lowercase convenience accessor for CLOUD_TRACE_ENABLED."""
        return self.CLOUD_TRACE_ENABLED

    @property
    def cloud_logging_enabled(self) -> bool:
        """Lowercase convenience accessor for CLOUD_LOGGING_ENABLED."""
        return self.CLOUD_LOGGING_ENABLED

    @property
    def dlp_enabled(self) -> bool:
        """Lowercase convenience accessor for DLP_ENABLED."""
        return self.DLP_ENABLED

    def get_secret(self, secret_id: str, env_var: str | None = None, default: str = "") -> str:
        """Retrieve a secret from Secret Manager when enabled, falling back to env vars.

        Args:
            secret_id: Secret Manager secret identifier.
            env_var: Optional environment variable name for local fallback.
            default: Default value if neither Secret Manager nor env var provides one.

        Returns:
            Resolved secret string or fallback value.
        """
        if self.USE_SECRET_MANAGER:
            secret_val = access_secret_version(
                project_id=self.GOOGLE_CLOUD_PROJECT,
                secret_id=secret_id,
            )
            if secret_val is not None:
                return secret_val

        lookup_key = env_var or secret_id.upper().replace("-", "_")
        return os.getenv(lookup_key, default)

    def get_model(self, tier: ModelTier = "fast") -> str:
        """Select the configured Gemini model name for a routing tier.

        Args:
            tier: Either "fast" for low-latency turns or "reasoning" for complex planning.

        Returns:
            Public Gemini model identifier string.
        """
        if tier == "reasoning":
            return self.REASONING_MODEL
        return self.FAST_MODEL

    def resolve_sqlite_path(self) -> Path:
        """Extract a local filesystem path from a SQLite DATABASE_URL.

        Returns:
            Path to the SQLite database file (defaults to ./agentic_ai_teacher.db).
        """
        prefixes = ("sqlite+aiosqlite:///", "sqlite:///")
        for prefix in prefixes:
            if self.DATABASE_URL.startswith(prefix):
                raw_path = self.DATABASE_URL[len(prefix) :]
                if raw_path and raw_path != ":memory:":
                    return Path(raw_path)
        return Path("./agentic_ai_teacher.db")

    def export_vertex_env(self) -> None:
        """Ensure Vertex AI ADC environment variables match Settings for Google GenAI / ADK."""
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = (
            "True" if self.GOOGLE_GENAI_USE_VERTEXAI else "False"
        )
        if self.GOOGLE_CLOUD_PROJECT and self.GOOGLE_CLOUD_PROJECT != "your-gcp-project-id":
            os.environ["GOOGLE_CLOUD_PROJECT"] = self.GOOGLE_CLOUD_PROJECT
        else:
            os.environ.setdefault("GOOGLE_CLOUD_PROJECT", self.GOOGLE_CLOUD_PROJECT)
        os.environ["GOOGLE_CLOUD_LOCATION"] = self.GOOGLE_CLOUD_LOCATION


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
