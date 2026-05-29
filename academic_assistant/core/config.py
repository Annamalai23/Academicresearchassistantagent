"""Configuration system for the Academic Research Assistant.

Uses pydantic-settings to load configuration from:
1. Environment variables (prefix: ACAD_)
2. YAML config file (~/.academic_assistant/config.yaml)
3. CLI overrides

Supports production-grade configuration including middleware,
model routing, and export settings.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

from academic_assistant.core.models import AppConfig, LLMProviderConfig


def get_default_storage_path() -> Path:
    """Get the default storage path, expanding ~ to home directory."""
    return Path.home() / ".academic_assistant"


def get_default_export_path() -> Path:
    """Get the default export path."""
    return Path.home() / ".academic_assistant" / "exports"


class AcademicSettings(BaseSettings):
    """Global settings loaded from environment / config file."""

    model_config = SettingsConfigDict(
        env_prefix="ACAD_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage
    storage_path: str = str(get_default_storage_path())

    # LLM provider defaults
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o"
    llm_api_key: Optional[str] = None
    llm_temperature: float = 0.3
    llm_max_tokens: int = 4096
    llm_timeout: int = 60

    # Embedding
    embedding_model: str = "text-embedding-3-small"

    # Processing
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Middleware / Observability
    log_dir: Optional[str] = None
    json_logging: bool = False
    enable_tracing: bool = False

    # Model routing overrides (JSON string or YAML dict)
    model_routes: Optional[str] = None  # JSON string of {"simple":"gpt-4o-mini",...}

    # Export
    export_dir: str = str(get_default_export_path())
    latex_compiler: str = "latexmk"

    # Production Hardening: Deterministic Behavior
    deterministic_seed: Optional[int] = None
    deterministic_llm_temperature: Optional[float] = None
    deterministic_chunking: bool = True
    reproducible_search: bool = False

    # Production Hardening: PII
    pii_enabled: bool = True
    pii_redact_strategy: str = "mask"
    pii_redact_in_logs: bool = True
    pii_redact_in_exports: bool = True

    # Production Hardening: Security
    security_path_sanitization: bool = True
    security_injection_detection: bool = True
    security_max_upload_mb: int = 100

    # Misc
    verbose: bool = False

    def to_app_config(self) -> AppConfig:
        """Convert to the canonical AppConfig model."""
        parsed_routes: dict[str, str] = {}
        if self.model_routes:
            try:
                parsed_routes = json.loads(self.model_routes)
            except (json.JSONDecodeError, TypeError):
                pass

        from academic_assistant.core.models import (
            DeterministicConfig,
            PIIConfig,
            SecurityConfig,
        )

        return AppConfig(
            default_provider=LLMProviderConfig(
                provider=self.llm_provider,
                model=self.llm_model,
                api_key=self.llm_api_key or os.getenv("OPENAI_API_KEY"),
                temperature=self.llm_temperature,
                max_tokens=self.llm_max_tokens,
                timeout_seconds=self.llm_timeout,
            ),
            storage_path=self.storage_path,
            embedding_model=self.embedding_model,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            verbose=self.verbose,
            log_dir=self.log_dir,
            json_logging=self.json_logging,
            enable_tracing=self.enable_tracing,
            model_routes=parsed_routes,
            export_dir=self.export_dir,
            deterministic=DeterministicConfig(
                seed=self.deterministic_seed,
                llm_temperature=self.deterministic_llm_temperature,
                deterministic_chunking=self.deterministic_chunking,
                reproducible_search=self.reproducible_search,
            ),
            pii=PIIConfig(
                enabled=self.pii_enabled,
                redact_strategy=self.pii_redact_strategy,
                redact_in_logs=self.pii_redact_in_logs,
                redact_in_exports=self.pii_redact_in_exports,
            ),
            security=SecurityConfig(
                enable_path_sanitization=self.security_path_sanitization,
                enable_injection_detection=self.security_injection_detection,
                max_upload_size_mb=self.security_max_upload_mb,
            ),
        )


def load_config(config_path: Optional[Path] = None) -> AppConfig:
    """Load configuration from file + environment.

    Priority: CLI overrides > env vars > config file > defaults.
    """
    # Start with env-based settings
    settings = AcademicSettings()

    # Try loading YAML config file if it exists
    config_file = config_path or (get_default_storage_path() / "config.yaml")
    if config_file.exists():
        with open(config_file) as f:
            yaml_data = yaml.safe_load(f) or {}
        for key, val in yaml_data.items():
            if hasattr(settings, key) and val is not None:
                setattr(settings, key, val)

    return settings.to_app_config()


def ensure_storage_dir(config: AppConfig) -> Path:
    """Ensure the storage directory exists and return the path."""
    path = Path(config.storage_path).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_export_dir(config: AppConfig) -> Path:
    """Ensure the export directory exists and return the path."""
    path = Path(config.export_dir).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path
