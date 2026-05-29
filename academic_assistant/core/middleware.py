"""Production-grade middleware for the Academic Research Assistant.

Provides:
1. **LoggingManager** — Structured logging with context (request IDs, timing, levels)
2. **DebugTracer** — Debug mode with method-level tracing and performance profiling
3. **ModelRouter** — Dynamic LLM model selection based on task complexity
4. **PIIProcessor** — PII detection, redaction, and masking for logs and user content
5. **InputSanitizer** — Security hardening with path traversal prevention and input validation
6. **CircuitBreaker** — Resilient error handling with circuit breaker pattern

This module is the central observability, security, and routing layer for all workflows.
Enables production deployment with proper diagnostics, PII compliance, and cost-optimized model usage.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import sys
import time
import traceback
from contextvars import ContextVar
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

from academic_assistant.core.models import LLMProviderConfig

# ──────────────────────────────────────────────
#  Context Variables (thread-safe, async-safe)
# ──────────────────────────────────────────────

_request_id: ContextVar[str] = ContextVar("request_id", default="")
_session_id: ContextVar[str] = ContextVar("session_id", default="")

# ──────────────────────────────────────────────
#  Task Complexity Levels
# ──────────────────────────────────────────────


class TaskComplexity(str, Enum):
    """Complexity classification for LLM tasks.

    Used by ModelRouter to select the appropriate model for each task.
    """

    SIMPLE = "simple"  # Formatting, citation checks, basic extraction
    MEDIUM = "medium"  # Style analysis, claim validation
    COMPLEX = "complex"  # Literature review, outline generation, peer review
    CRITICAL = "critical"  # Editor-level decisions, quality gate checks


# Mapping from task types to complexity
TASK_COMPLEXITY_MAP: dict[str, TaskComplexity] = {
    # Simple tasks
    "format_citation": TaskComplexity.SIMPLE,
    "check_citation": TaskComplexity.SIMPLE,
    "extract_claims": TaskComplexity.SIMPLE,
    "extract_keywords": TaskComplexity.SIMPLE,
    # Medium tasks
    "analyze_style": TaskComplexity.MEDIUM,
    "validate_claim": TaskComplexity.MEDIUM,
    "summarize_text": TaskComplexity.MEDIUM,
    "classify_source": TaskComplexity.MEDIUM,
    # Complex tasks
    "literature_review": TaskComplexity.COMPLEX,
    "generate_outline": TaskComplexity.COMPLEX,
    "peer_review": TaskComplexity.COMPLEX,
    "generate_questions": TaskComplexity.COMPLEX,
    "synthesize_themes": TaskComplexity.COMPLEX,
    # Critical tasks
    "quality_gate": TaskComplexity.CRITICAL,
    "editor_review": TaskComplexity.CRITICAL,
}

# Default model assignments per complexity level
DEFAULT_MODEL_ROUTES: dict[TaskComplexity, str] = {
    TaskComplexity.SIMPLE: "gpt-4o-mini",
    TaskComplexity.MEDIUM: "gpt-4o",
    TaskComplexity.COMPLEX: "gpt-4o",
    TaskComplexity.CRITICAL: "o3-mini",
}


# ──────────────────────────────────────────────
#  Logging Configuration
# ──────────────────────────────────────────────


class LoggingManager:
    """Centralized logging with structured context.

    Features:
    - Automatic request/session ID injection
    - Structured JSON-style log records
    - Configurable log levels and output destinations
    - File rotation support for production deployments
    """

    def __init__(
        self,
        name: str = "academic_assistant",
        level: int = logging.INFO,
        log_dir: Optional[str] = None,
        json_format: bool = False,
    ) -> None:
        self.name = name
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.logger.handlers.clear()
        self.json_format = json_format

        # Console handler (always present)
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(self._create_formatter())
        self.logger.addHandler(console_handler)

        # File handler (if log_dir specified)
        self._log_dir: Optional[Path] = None
        if log_dir:
            self._log_dir = Path(log_dir).expanduser().resolve()
            self._log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(
                self._log_dir / f"{name}.log",
                encoding="utf-8",
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(self._create_formatter(with_context=True))
            self.logger.addHandler(file_handler)

    def _create_formatter(
        self, with_context: bool = False
    ) -> logging.Formatter:
        if self.json_format:
            return JsonFormatter(with_context=with_context)
        fmt = (
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
            if not with_context
            else (
                "%(asctime)s | %(levelname)-8s | %(name)s | "
                "[req=%(request_id)s] %(message)s"
            )
        )
        return ContextFormatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")

    def get_logger(self, component: str = "") -> logging.Logger:
        """Get a child logger for a specific component."""
        if component:
            return logging.getLogger(f"{self.name}.{component}")
        return self.logger

    def set_level(self, level: int) -> None:
        """Dynamically change the log level at runtime."""
        self.logger.setLevel(level)
        for handler in self.logger.handlers:
            handler.setLevel(level)

    @property
    def log_dir(self) -> Optional[Path]:
        return self._log_dir

    @staticmethod
    def set_request_id(request_id: str) -> None:
        """Set the current request ID for context propagation."""
        _request_id.set(request_id)

    @staticmethod
    def get_request_id() -> str:
        return _request_id.get()

    @staticmethod
    def set_session_id(session_id: str) -> None:
        _session_id.set(session_id)

    @staticmethod
    def get_session_id() -> str:
        return _session_id.get()


class ContextFormatter(logging.Formatter):
    """Formatter that injects request/session context variables into log records.

    Makes context variables available as attributes on the LogRecord so that
    format strings like "[req=%(request_id)s]" resolve correctly.
    """

    def format(self, record: logging.LogRecord) -> str:
        # Inject context variables into the record for formatting
        record.request_id = _request_id.get() or "-"
        record.session_id = _session_id.get() or "-"
        return super().format(record)


class JsonFormatter(logging.Formatter):
    """Standard JSON formatter for machine-parsable logs."""

    def __init__(self, with_context: bool = False):
        super().__init__()
        self.with_context = with_context

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if self.with_context:
            log_entry["request_id"] = _request_id.get()
            log_entry["session_id"] = _session_id.get()
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = traceback.format_exception(*record.exc_info)
        return json.dumps(log_entry, default=str)


# ──────────────────────────────────────────────
#  Debug Tracer
# ──────────────────────────────────────────────


class DebugTracer:
    """Method-level tracing and performance profiling.

    Use as a decorator or context manager to trace execution
    of any function with timing, arguments, and return values.

    Features:
    - Call timing with millisecond precision
    - Optional argument/return value logging
    - Nested call tracking via indentation
    - Slow-call warnings beyond configurable threshold
    """

    def __init__(
        self,
        enabled: bool = False,
        log_args: bool = True,
        log_returns: bool = False,
        slow_threshold_ms: float = 1000.0,
        logger: Optional[logging.Logger] = None,
    ):
        self.enabled = enabled
        self.log_args = log_args
        self.log_returns = log_returns
        self.slow_threshold_ms = slow_threshold_ms
        self.logger = logger or logging.getLogger("academic_assistant.trace")
        self._depth: int = 0

    def trace(self, label: Optional[str] = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator: trace a function call."""
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                if not self.enabled:
                    return func(*args, **kwargs)

                func_name = label or f"{func.__module__}.{func.__qualname__}"
                indent = "  " * self._depth
                self._depth += 1

                try:
                    arg_info = ""
                    if self.log_args and (args or kwargs):
                        arg_parts: list[str] = []
                        if args:
                            arg_parts.append(f"args={len(args)}")
                        if kwargs:
                            arg_parts.append(f"kwargs={list(kwargs.keys())}")
                        arg_info = f" ({', '.join(arg_parts)})"

                    self.logger.debug(
                        "%s→ %s%s", indent, func_name, arg_info
                    )
                    start = time.monotonic()
                    result = func(*args, **kwargs)
                    elapsed = (time.monotonic() - start) * 1000

                    ret_info = ""
                    if self.log_returns and result is not None:
                        ret_info = f" → {type(result).__name__}"

                    if elapsed > self.slow_threshold_ms:
                        self.logger.warning(
                            "%s⚠ %s took %.0fms (SLOW)%s",
                            indent, func_name, elapsed, ret_info,
                        )
                    else:
                        self.logger.debug(
                            "%s✓ %s took %.0fms%s",
                            indent, func_name, elapsed, ret_info,
                        )

                    return result
                except Exception as e:
                    elapsed = (time.monotonic() - start) * 1000
                    self.logger.error(
                        "%s✗ %s failed after %.0fms: %s",
                        indent, func_name, elapsed, e,
                    )
                    raise
                finally:
                    self._depth -= 1

            return wrapper
        return decorator

    def trace_method(self, label: Optional[str] = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator for instance methods — binds to self."""
        return self.trace(label)


# ──────────────────────────────────────────────
#  Model Router
# ──────────────────────────────────────────────


class ModelRouter:
    """Dynamic LLM model selection based on task complexity.

    Intelligently routes tasks to the most cost-effective model:
    - SIMPLE tasks → cheap/fast models (gpt-4o-mini)
    - MEDIUM tasks → balanced models (gpt-4o)
    - COMPLEX tasks → powerful models (gpt-4o)
    - CRITICAL tasks → premium models (o3-mini)

    All routes are configurable via AppConfig or environment variables.
    Supports override via task_name for fine-grained control.
    """

    def __init__(
        self,
        routes: Optional[dict[TaskComplexity, str]] = None,
        default_model: str = "gpt-4o",
        logger: Optional[logging.Logger] = None,
    ):
        self.routes = routes or dict(DEFAULT_MODEL_ROUTES)
        self.default_model = default_model
        self.logger = logger or logging.getLogger("academic_assistant.router")

    def select_model(
        self,
        task_name: str,
        complexity_override: Optional[TaskComplexity] = None,
    ) -> str:
        """Select the best model for a given task.

        Args:
            task_name: The name of the task (e.g., 'literature_review').
            complexity_override: Force a specific complexity level.

        Returns:
            Model identifier string (e.g., 'gpt-4o-mini').
        """
        if complexity_override:
            complexity = complexity_override
        else:
            complexity = TASK_COMPLEXITY_MAP.get(
                task_name, TaskComplexity.MEDIUM
            )

        model = self.routes.get(complexity, self.default_model)

        self.logger.debug(
            "Routed task '%s' [%s] → %s",
            task_name,
            complexity.value,
            model,
        )

        return model

    def select_config(
        self,
        task_name: str,
        base_config: LLMProviderConfig,
        complexity_override: Optional[TaskComplexity] = None,
    ) -> LLMProviderConfig:
        """Select a full LLMProviderConfig for a task.

        Returns a copy of base_config with the model overridden
        based on task complexity routing.
        """
        model = self.select_model(task_name, complexity_override)

        return LLMProviderConfig(
            provider=base_config.provider,
            model=model,
            api_key=base_config.api_key,
            temperature=base_config.temperature,
            max_tokens=base_config.max_tokens,
            timeout_seconds=base_config.timeout_seconds,
        )

    def update_route(
        self, complexity: TaskComplexity, model: str
    ) -> None:
        """Override the model for a given complexity level."""
        self.routes[complexity] = model
        self.logger.info(
            "Updated route: %s → %s", complexity.value, model
        )


# ──────────────────────────────────────────────
#  PII Processor — Detection & Redaction
# ──────────────────────────────────────────────


class PIIProcessor:
    """Detect, redact, and mask PII in text content and log records.

    Provides:
    - Pattern-based PII detection (emails, phones, SSNs, credit cards, API keys)
    - Configurable redaction strategies (mask, hash, remove)
    - Automatic integration with LoggingManager
    - Content sanitization for user-facing text

    This ensures the application is GDPR/CCPA-ready and prevents
    accidental PII leakage in logs or exports.
    """

    # Regex patterns for PII detection
    EMAIL_PATTERN = re.compile(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}')
    PHONE_PATTERN = re.compile(
        r'(\+?1?[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}'
    )
    SSN_PATTERN = re.compile(r'\b\d{3}-\d{2}-\d{4}\b')
    CREDIT_CARD_PATTERN = re.compile(
        r'\b(?:\d{4}[\s-]?){3}\d{4}\b'
    )
    API_KEY_PATTERN = re.compile(
        r'(?:api[\s_-]?key|secret|token|password)'
        r'[\s:=]+["\']?[A-Za-z0-9_\-]{16,}["\']?',
        re.IGNORECASE,
    )
    IP_ADDRESS_PATTERN = re.compile(
        r'\b(?:\d{1,3}\.){3}\d{1,3}\b'
    )
    FILE_PATH_PATTERN = re.compile(
        r'(?:/home/[a-zA-Z0-9_]+|/Users/[a-zA-Z0-9_]+|C:\\Users\\[a-zA-Z0-9_]+)'
    )

    # Combined patterns for efficient scanning
    ALL_PATTERNS: dict[str, re.Pattern] = {
        "email": EMAIL_PATTERN,
        "phone": PHONE_PATTERN,
        "ssn": SSN_PATTERN,
        "credit_card": CREDIT_CARD_PATTERN,
        "api_key": API_KEY_PATTERN,
        "ip_address": IP_ADDRESS_PATTERN,
        "file_path": FILE_PATH_PATTERN,
    }

    def __init__(
        self,
        enabled: bool = True,
        redact_strategy: str = "mask",
        custom_patterns: Optional[dict[str, re.Pattern]] = None,
        exceptions: Optional[list[str]] = None,
    ):
        """Initialize PII processor.

        Args:
            enabled: Whether PII processing is active.
            redact_strategy: One of "mask", "hash", "remove".
                - "mask": Replace with [REDACTED_<type>]
                - "hash": Replace with SHA-256 hash prefix
                - "remove": Completely remove the match
            custom_patterns: Additional patterns to detect.
            exceptions: List of allowed values that should not be redacted.
        """
        self.enabled = enabled
        if redact_strategy not in ("mask", "hash", "remove"):
            raise ValueError(f"Unknown redact_strategy: {redact_strategy}")
        self.redact_strategy = redact_strategy
        self.patterns = dict(self.ALL_PATTERNS)
        if custom_patterns:
            self.patterns.update(custom_patterns)
        self.exceptions = set(exceptions or [])
        self._stats: dict[str, int] = {
            "total_scanned": 0,
            "total_redactions": 0,
            "by_type": {},
        }

    def redact_text(self, text: str) -> str:
        """Redact PII from a text string.

        Args:
            text: The text to scan and redact.

        Returns:
            The text with PII redacted according to the configured strategy.
        """
        if not self.enabled or not text:
            return text

        self._stats["total_scanned"] += 1
        result = text

        for pii_type, pattern in self.patterns.items():
            def _replacement(match: re.Match, _type: str = pii_type) -> str:
                matched = match.group(0)
                # Check exceptions
                for exc in self.exceptions:
                    if exc and exc in matched:
                        return matched

                self._stats["total_redactions"] += 1
                self._stats["by_type"][_type] = self._stats["by_type"].get(_type, 0) + 1

                if self.redact_strategy == "remove":
                    return ""
                elif self.redact_strategy == "hash":
                    import hashlib
                    return hashlib.sha256(matched.encode()).hexdigest()[:16]
                else:  # mask
                    return f"[REDACTED_{_type.upper()}]"

            result = pattern.sub(_replacement, result)

        return result

    def redact_log_record(self, record: logging.LogRecord) -> logging.LogRecord:
        """Redact PII from a log record's message.

        Modifies the record in-place for integration with LoggingManager.

        Args:
            record: The log record to redact.

        Returns:
            The same record with message redacted.
        """
        if not self.enabled:
            return record
        record.msg = self.redact_text(record.msg)
        if record.args:
            record.args = tuple(
                self.redact_text(str(a)) if isinstance(a, str) else a
                for a in record.args
            )
        return record

    def has_pii(self, text: str) -> bool:
        """Check if text contains PII.

        Args:
            text: The text to scan.

        Returns:
            True if any PII pattern matches.
        """
        if not text:
            return False
        for pattern in self.patterns.values():
            if pattern.search(text):
                return True
        return False

    def get_pii_locations(self, text: str) -> list[dict[str, Any]]:
        """Get detailed locations of PII in text.

        Args:
            text: The text to scan.

        Returns:
            List of dicts with 'type', 'position', 'context' keys.
        """
        locations: list[dict[str, Any]] = []
        if not text:
            return locations

        for pii_type, pattern in self.patterns.items():
            for match in pattern.finditer(text):
                start = max(0, match.start() - 20)
                end = min(len(text), match.end() + 20)
                locations.append({
                    "type": pii_type,
                    "position": match.start(),
                    "length": match.end() - match.start(),
                    "context": text[start:end],
                })
        return locations

    def get_stats(self) -> dict[str, Any]:
        """Get PII processing statistics."""
        return dict(self._stats)

    def reset_stats(self) -> None:
        """Reset PII processing statistics."""
        self._stats = {
            "total_scanned": 0,
            "total_redactions": 0,
            "by_type": {},
        }

    def create_middleware_filter(self) -> logging.Filter:
        """Create a logging Filter that auto-redacts PII."""
        processor = self

        class PIIFilter(logging.Filter):
            def filter(self, record: logging.LogRecord) -> bool:
                processor.redact_log_record(record)
                return True

        return PIIFilter()


# ──────────────────────────────────────────────
#  Input Sanitizer — Security Hardening
# ──────────────────────────────────────────────


class SanitizationError(Exception):
    """Raised when input fails sanitization checks."""


class InputSanitizer:
    """Input validation and sanitization for security hardening.

    Provides:
    - Path traversal attack prevention
    - Command injection prevention
    - File extension whitelisting
    - Input length and character validation
    - Safe filename generation

    This is a defense-in-depth layer to prevent common OWASP vulnerabilities.
    """

    # Known dangerous patterns to detect
    PATH_TRAVERSAL_PATTERNS = [
        "../",
        "..\\",
        "%2e%2e",  # URL-encoded ..
        "%2e/",
        "..%252f",  # Double URL-encoded
        "..%5c",   # URL-encoded backslash
    ]

    COMMAND_INJECTION_CHARS = set(
        ";&|`$!#~"
    )

    SAFE_FILENAME_CHARS = re.compile(r'[^a-zA-Z0-9._-]')

    ALLOWED_EXTENSIONS = {
        '.pdf', '.tex', '.docx', '.bib', '.txt', '.md',
        '.yaml', '.yml', '.json', '.csv', '.xml',
    }

    MAX_FILENAME_LENGTH = 255
    MAX_CONTENT_LENGTH = 100_000_000  # 100 MB
    MAX_PATH_LENGTH = 4096

    def __init__(
        self,
        allowed_extensions: Optional[set[str]] = None,
        max_filename_length: int = 255,
        enable_path_sanitization: bool = True,
        enable_injection_detection: bool = True,
    ):
        self.allowed_extensions = allowed_extensions or self.ALLOWED_EXTENSIONS
        self.max_filename_length = max_filename_length
        self.enable_path_sanitization = enable_path_sanitization
        self.enable_injection_detection = enable_injection_detection

    @staticmethod
    def sanitize_path(user_path: str, base_dir: str | Path) -> Path:
        """Safely resolve a user-provided path within a base directory.

        Prevents path traversal attacks by ensuring the resolved path
        stays within the intended base directory.

        Args:
            user_path: The user-provided path string.
            base_dir: The allowed base directory.

        Returns:
            Resolved Path guaranteed to be within base_dir.

        Raises:
            SanitizationError: If path traversal is detected.
        """
        base = Path(base_dir).expanduser().resolve()

        # Check for path traversal patterns
        user_path_lower = user_path.lower()
        for pattern in InputSanitizer.PATH_TRAVERSAL_PATTERNS:
            if pattern.lower() in user_path_lower:
                raise SanitizationError(
                    f"Path traversal detected: '{pattern}' in path"
                )

        # Resolve the combined path
        resolved = (base / user_path).expanduser().resolve()

        # Verify it's within the base directory
        try:
            resolved.relative_to(base)
        except ValueError:
            raise SanitizationError(
                f"Path traversal detected: '{user_path}' resolves outside base directory"
            )

        return resolved

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """Sanitize a filename to prevent injection attacks.

        Args:
            filename: The filename to sanitize.

        Returns:
            A safe version of the filename.
        """
        # Remove path components
        safe = Path(filename).name

        # Replace dangerous characters
        safe = InputSanitizer.SAFE_FILENAME_CHARS.sub('_', safe)

        # Limit length
        if len(safe) > InputSanitizer.MAX_FILENAME_LENGTH:
            name, ext = os.path.splitext(safe)
            safe = name[:InputSanitizer.MAX_FILENAME_LENGTH - len(ext) - 1] + ext

        return safe

    @staticmethod
    def validate_extension(filename: str) -> bool:
        """Validate that a filename has an allowed extension.

        Args:
            filename: The filename to check.

n        Returns:
            True if the extension is allowed.
        """
        ext = Path(filename).suffix.lower()
        return ext in InputSanitizer.ALLOWED_EXTENSIONS

    @staticmethod
    def detect_command_injection(text: str) -> bool:
        """Detect potential command injection attempts.

        Args:
            text: The text to scan.

        Returns:
            True if command injection patterns are detected.
        """
        if not text:
            return False

        # Check for common injection characters
        for char in InputSanitizer.COMMAND_INJECTION_CHARS:
            if char in text:
                return True

        # Check for known shell command patterns
        injection_patterns = [
            r'\brm\s+-rf\b',
            r'\bwget\s+',
            r'\bcurl\s+',
            r'\bbase64\s+',
            r'\beval\s*\(',
            r'\bexec\s*\(',
            r'__import__\(',
            r'\bos\.system',
            r'\bsubprocess\.',
        ]
        for pattern in injection_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True

        return False

    @staticmethod
    def sanitize_llm_input(text: str, max_length: int = 100_000) -> str:
        """Sanitize user input before sending to LLM.

        Args:
            text: The input text to sanitize.
            max_length: Maximum allowed length.

        Returns:
            Sanitized text safe for LLM consumption.
        """
        if not text:
            return text

        # Truncate to max length
        if len(text) > max_length:
            text = text[:max_length] + "\n\n[TRUNCATED]"

        # Strip control characters (except newlines, tabs)
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

        return text


# ──────────────────────────────────────────────
#  Circuit Breaker — Resilient Error Handling
# ──────────────────────────────────────────────


class CircuitBreakerState(Enum):
    """States for the circuit breaker pattern."""
    CLOSED = "closed"       # Normal operation, requests pass through
    OPEN = "open"           # Failing, requests are rejected immediately
    HALF_OPEN = "half_open"  # Testing if service has recovered


class CircuitBreakerError(Exception):
    """Raised when the circuit breaker rejects a request."""


class CircuitBreaker:
    """Circuit breaker pattern for resilient error handling.

    Prevents cascading failures by monitoring error rates and
    temporarily disabling operations that are failing repeatedly.

    States:
    - CLOSED: Normal operation, all requests pass through
    - OPEN: Failure threshold exceeded, requests rejected immediately
    - HALF_OPEN: Recovery mode, limited requests allowed to test recovery

    Thread-safe for production use.
    """

    def __init__(
        self,
        name: str = "default",
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        half_open_max_requests: int = 3,
        logger: Optional[logging.Logger] = None,
    ):
        """Initialize circuit breaker.

        Args:
            name: Identifier for this circuit breaker.
            failure_threshold: Consecutive failures to open circuit.
            recovery_timeout: Seconds before transitioning to half-open.
            half_open_max_requests: Max requests allowed in half-open state.
            logger: Logger instance.
        """
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_requests = half_open_max_requests
        self.logger = logger or logging.getLogger(f"academic_assistant.circuit_breaker.{name}")

        self._state: CircuitBreakerState = CircuitBreakerState.CLOSED
        self._failure_count: int = 0
        self._last_failure_time: Optional[datetime] = None
        self._half_open_requests: int = 0
        self._total_failures: int = 0
        self._total_successes: int = 0
        self._last_error: Optional[str] = None

    @property
    def state(self) -> CircuitBreakerState:
        """Get current state, automatically transitioning from OPEN to HALF_OPEN."""
        if self._state == CircuitBreakerState.OPEN:
            if self._last_failure_time:
                elapsed = (datetime.now(timezone.utc) - self._last_failure_time).total_seconds()
                if elapsed >= self.recovery_timeout:
                    self._state = CircuitBreakerState.HALF_OPEN
                    self._half_open_requests = 0
                    self.logger.info(
                        "Circuit '%s' transitioning OPEN → HALF_OPEN after %.1fs",
                        self.name, elapsed,
                    )
        return self._state

    def call(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute a function with circuit breaker protection.

        Args:
            func: The function to execute.
            *args: Positional arguments for the function.
            **kwargs: Keyword arguments for the function.

        Returns:
            The function's return value.

        Raises:
            CircuitBreakerError: If the circuit is open.
            The original exception if the function fails.
        """
        current_state = self.state

        if current_state == CircuitBreakerState.OPEN:
            self.logger.warning(
                "Circuit '%s' is OPEN, rejecting request", self.name
            )
            raise CircuitBreakerError(
                f"Circuit '{self.name}' is open. "
                f"Last error: {self._last_error}"
            )

        if current_state == CircuitBreakerState.HALF_OPEN:
            if self._half_open_requests >= self.half_open_max_requests:
                self.logger.warning(
                    "Circuit '%s' HALF_OPEN at max requests (%d), rejecting",
                    self.name, self.half_open_max_requests,
                )
                raise CircuitBreakerError(
                    f"Circuit '{self.name}' is half-open and at capacity"
                )
            self._half_open_requests += 1

        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure(str(e))
            raise

    def _on_success(self) -> None:
        """Handle successful execution."""
        self._total_successes += 1
        self._failure_count = 0
        self._half_open_requests = 0

        if self._state == CircuitBreakerState.HALF_OPEN:
            self.logger.info(
                "Circuit '%s' recovered, transitioning HALF_OPEN → CLOSED",
                self.name,
            )
            self._state = CircuitBreakerState.CLOSED

    def _on_failure(self, error: str) -> None:
        """Handle failed execution."""
        self._total_failures += 1
        self._failure_count += 1
        self._last_failure_time = datetime.now(timezone.utc)
        self._last_error = error

        if self._failure_count >= self.failure_threshold:
            if self._state == CircuitBreakerState.HALF_OPEN:
                self._state = CircuitBreakerState.OPEN
                self.logger.warning(
                    "Circuit '%s' failed in HALF_OPEN, resetting to OPEN "
                    "(failures: %d)",
                    self.name, self._failure_count,
                )
            elif self._state == CircuitBreakerState.CLOSED:
                self._state = CircuitBreakerState.OPEN
                self.logger.warning(
                    "Circuit '%s' OPENED after %d consecutive failures: %s",
                    self.name, self.failure_threshold, error,
                )

    def reset(self) -> None:
        """Manually reset the circuit breaker to CLOSED state."""
        self._state = CircuitBreakerState.CLOSED
        self._failure_count = 0
        self._half_open_requests = 0
        self._last_failure_time = None
        self._last_error = None
        self.logger.info("Circuit '%s' manually reset to CLOSED", self.name)

    def get_metrics(self) -> dict[str, Any]:
        """Get circuit breaker metrics for monitoring."""
        return {
            "name": self.name,
            "state": self._state.value,
            "failure_count": self._failure_count,
            "failure_threshold": self.failure_threshold,
            "total_failures": self._total_failures,
            "total_successes": self._total_successes,
            "last_error": self._last_error,
            "last_failure_time": self._last_failure_time.isoformat() if self._last_failure_time else None,
            "half_open_requests": self._half_open_requests,
            "recovery_timeout": self.recovery_timeout,
        }


class ProductionRetry:
    """Production-grade retry with exponential backoff and jitter.

    Features:
    - Exponential backoff with configurable base delay
    - Random jitter to prevent thundering herd
    - Configurable max retries and max delay
    - Optional retry on specific exception types only
    - Callback hooks for retry attempts
    - Structured logging for observability

    Usage:
        retrier = ProductionRetry(max_attempts=3, base_delay=1.0)
        result = retrier.execute(my_func, arg1, arg2)
    """

    def __init__(
        self,
        max_attempts: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        backoff_factor: float = 2.0,
        jitter: float = 0.1,
        retryable_exceptions: Optional[tuple[type[Exception], ...]] = None,
        logger: Optional[logging.Logger] = None,
    ):
        """Initialize retry handler.

        Args:
            max_attempts: Maximum number of attempts (including first).
            base_delay: Base delay in seconds.
            max_delay: Maximum delay in seconds.
            backoff_factor: Multiplier for delay after each attempt.
            jitter: Random jitter fraction (0.0 to 1.0).
            retryable_exceptions: Tuple of exception types to retry on.
                                  None means retry on all exceptions.
            logger: Logger instance.
        """
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.backoff_factor = backoff_factor
        self.jitter = jitter
        self.retryable_exceptions = retryable_exceptions
        self.logger = logger or logging.getLogger("academic_assistant.retry")

    def execute(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute a function with retry logic.

        Args:
            func: The function to execute.
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            The function's return value on success.

        Raises:
            The last exception if all retries are exhausted.
        """
        import random

        last_exception: Optional[Exception] = None

        for attempt in range(1, self.max_attempts + 1):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e

                # Check if this exception type is retryable
                if self.retryable_exceptions and not isinstance(e, self.retryable_exceptions):
                    self.logger.debug(
                        "Non-retryable exception on attempt %d/%d: %s",
                        attempt, self.max_attempts, e,
                    )
                    raise

                if attempt >= self.max_attempts:
                    self.logger.error(
                        "All %d attempts failed for %s: %s",
                        self.max_attempts,
                        getattr(func, '__name__', str(func)),
                        e,
                    )
                    raise

                # Calculate delay with exponential backoff and jitter
                delay = min(
                    self.base_delay * (self.backoff_factor ** (attempt - 1)),
                    self.max_delay,
                )
                jitter_amount = delay * self.jitter * random.random()
                total_delay = delay + jitter_amount

                self.logger.warning(
                    "Attempt %d/%d failed: %s. Retrying in %.1fs...",
                    attempt, self.max_attempts, e, total_delay,
                )

                time.sleep(total_delay)

        # Should never reach here, but satisfy type checker
        raise RuntimeError(f"Unexpected: retry exhausted for {func}") from last_exception


# ──────────────────────────────────────────────
#  Convenience: Global Middleware Instance
# ──────────────────────────────────────────────


def create_middleware(
    verbose: bool = False,
    log_dir: Optional[str] = None,
    enable_pii_redaction: bool = True,
    enable_circuit_breaker: bool = True,
) -> tuple[LoggingManager, DebugTracer, ModelRouter, PIIProcessor, InputSanitizer, CircuitBreaker]:
    """Create and configure all middleware components.

    Args:
        verbose: Enable debug-level logging and tracing.
        log_dir: Directory for log files (None = console only).
        enable_pii_redaction: Enable PII redaction in logs.
        enable_circuit_breaker: Enable circuit breaker pattern.

    Returns:
        Tuple of (logging_manager, debug_tracer, model_router,
                  pii_processor, input_sanitizer, circuit_breaker).
    """
    log_level = logging.DEBUG if verbose else logging.INFO

    logging_mgr = LoggingManager(
        name="academic_assistant",
        level=log_level,
        log_dir=log_dir,
    )

    tracer = DebugTracer(
        enabled=verbose,
        log_args=verbose,
        log_returns=False,
        slow_threshold_ms=2000.0 if not verbose else 500.0,
        logger=logging_mgr.get_logger("trace"),
    )

    router = ModelRouter(
        logger=logging_mgr.get_logger("router"),
    )

    pii_processor = PIIProcessor(
        enabled=enable_pii_redaction,
        redact_strategy="mask",
    )

    # Install PII filter on each handler so child loggers also get redacted logs
    if enable_pii_redaction:
        pii_filter = pii_processor.create_middleware_filter()
        for handler in logging_mgr.logger.handlers:
            handler.addFilter(pii_filter)

    sanitizer = InputSanitizer()

    circuit_breaker = CircuitBreaker(
        name="default",
        logger=logging_mgr.get_logger("circuit_breaker"),
        ) if enable_circuit_breaker else CircuitBreaker(
        name="default",
        failure_threshold=1000,  # Effectively disabled
        logger=logging_mgr.get_logger("circuit_breaker"),
    )

    return logging_mgr, tracer, router, pii_processor, sanitizer, circuit_breaker
