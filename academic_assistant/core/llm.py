"""LLM abstraction layer for the Academic Research Assistant.

Provides a clean interface for:
1. Structured generation using LiteLLM + Instructor
2. Provider-agnostic model calls
3. Dynamic model routing via ModelRouter
4. Prompt management
5. Retry and error handling
6. Integration with LoggingManager and DebugTracer for production observability
"""

from __future__ import annotations

import logging
from typing import Any, Optional, TypeVar, cast

from instructor import Mode, from_litellm
from litellm import acompletion, completion
from pydantic import BaseModel

from academic_assistant.core.config import load_config
from academic_assistant.core.middleware import (
    ModelRouter,
    TaskComplexity,
    create_middleware,
)
from academic_assistant.core.models import LLMProviderConfig

T = TypeVar("T", bound=BaseModel)

# Default system prompt for academic context
ACADEMIC_SYSTEM_PROMPT = (
    "You are an expert academic research assistant. Your role is to support "
    "and improve research quality, not to generate entire drafts independently. "
    "Always: 1. Base responses on verified sources and acknowledged research trends. "
    "2. Maintain a professional, precise, and neutral tone. "
    "3. Structure outputs clearly with evidence links where possible. "
    "4. Flag uncertainty explicitly rather than fabricating information. "
    "5. Prioritize clarity, rigor, and constructive partnership."
)


class LLMError(Exception):
    """Base exception for LLM-related errors."""


class LLMClient:
    """Lightweight LLM client wrapping LiteLLM + Instructor.

    Provides both structured and unstructured generation with
    configurable models, retries, and error handling.

    Integrates with:
    - ModelRouter for dynamic model selection by task complexity
    - LoggingManager for structured logging
    - DebugTracer for method-level tracing
    - Deterministic mode for reproducible outputs
    - PIIProcessor for input sanitization before API calls
    """

    def __init__(
        self,
        config: Optional[LLMProviderConfig] = None,
        model_router: Optional[ModelRouter] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config or load_config().default_provider
        self.app_config = load_config()

        # Set up middleware (unpack all components)
        log_mgr, _tracer, self.model_router, self.pii_processor, self.sanitizer, _circuit_breaker = create_middleware(
            verbose=self.app_config.verbose,
            log_dir=self.app_config.log_dir,
        )
        if model_router:
            self.model_router = model_router

        # Apply any custom model routes from config
        for complexity_str, model in self.app_config.model_routes.items():
            try:
                complexity = TaskComplexity(complexity_str)
                self.model_router.update_route(complexity, model)
            except ValueError:
                pass

        self.logger = logger or log_mgr.get_logger("llm")

        # Apply deterministic settings
        det_config = self.app_config.deterministic
        if det_config.seed is not None:
            import random
            random.seed(det_config.seed)
            self.logger.debug("Set global random seed to %d", det_config.seed)

        # Override temperature if deterministic config specifies it
        self._deterministic_temp = det_config.llm_temperature

    @property
    def instructor_client(self) -> Any:
        """Get or create an Instructor client for structured outputs."""
        return from_litellm(completion, mode=Mode.TOOLS)

    @property
    def async_instructor_client(self) -> Any:
        """Get or create an async Instructor client."""
        return from_litellm(acompletion, mode=Mode.TOOLS)

    def generate_structured(
        self,
        response_model: type[T],
        system_prompt: str = ACADEMIC_SYSTEM_PROMPT,
        user_prompt: str = "",
        messages: Optional[list[dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_retries: int = 2,
        task_name: str = "",
        complexity_override: Optional[TaskComplexity] = None,
    ) -> T:
        """Generate a structured output conforming to the given Pydantic model.

        Uses ModelRouter to select the most cost-effective model based on
        task complexity when a task_name is provided.

        Args:
            response_model: The Pydantic model class to structure output.
            system_prompt: System prompt for the LLM.
            user_prompt: User message content (alternative to messages).
            messages: Full message list (alternative to system + user prompts).
            temperature: Override temperature setting.
            max_retries: Number of retries on failure.
            task_name: Name of the task for model routing (e.g., 'literature_review').
            complexity_override: Force a specific complexity level.

        Returns:
            An instance of the response_model.
        """
        if messages is None:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

        # Apply deterministic temperature override first
        if temperature is None and self._deterministic_temp is not None:
            temperature = self._deterministic_temp

        # Dynamic model selection
        model = self.config.model
        if task_name:
            routed_config = self.model_router.select_config(
                task_name=task_name,
                base_config=self.config,
                complexity_override=complexity_override,
            )
            model = routed_config.model
            if temperature is None:
                temperature = routed_config.temperature
            self.logger.debug(
                "Routing task '%s' to model %s", task_name, model
            )

        client = self.instructor_client
        for attempt in range(max_retries + 1):
            try:
                result = client.chat.completions.create(
                    model=model,
                    response_model=response_model,
                    messages=messages,
                    temperature=temperature or self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    timeout=self.config.timeout_seconds,
                )
                return cast(T, result)
            except Exception as e:
                if attempt < max_retries:
                    self.logger.warning(
                        "LLM call attempt %d/%d failed: %s",
                        attempt + 1, max_retries + 1, e,
                    )
                    continue
                raise LLMError(f"LLM call failed after {max_retries + 1} attempts: {e}") from e

        raise LLMError("Unexpected error in generate_structured")

    async def generate_structured_async(
        self,
        response_model: type[T],
        system_prompt: str = ACADEMIC_SYSTEM_PROMPT,
        user_prompt: str = "",
        messages: Optional[list[dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_retries: int = 2,
        task_name: str = "",
        complexity_override: Optional[TaskComplexity] = None,
    ) -> T:
        """Async version of generate_structured."""
        if messages is None:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

        # Apply deterministic temperature override first
        if temperature is None and self._deterministic_temp is not None:
            temperature = self._deterministic_temp

        # Dynamic model selection
        model = self.config.model
        if task_name:
            routed_config = self.model_router.select_config(
                task_name=task_name,
                base_config=self.config,
                complexity_override=complexity_override,
            )
            model = routed_config.model
            if temperature is None:
                temperature = routed_config.temperature

        client = self.async_instructor_client
        for attempt in range(max_retries + 1):
            try:
                result = await client.chat.completions.create(
                    model=model,
                    response_model=response_model,
                    messages=messages,
                    temperature=temperature or self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    timeout=self.config.timeout_seconds,
                )
                return cast(T, result)
            except Exception as e:
                if attempt < max_retries:
                    continue
                raise LLMError(f"LLM call failed after {max_retries + 1} attempts: {e}") from e

        raise LLMError("Unexpected error in generate_structured_async")

    def generate_text(
        self,
        system_prompt: str = ACADEMIC_SYSTEM_PROMPT,
        user_prompt: str = "",
        messages: Optional[list[dict[str, str]]] = None,
        temperature: Optional[float] = None,
        task_name: str = "",
        complexity_override: Optional[TaskComplexity] = None,
    ) -> str:
        """Generate freeform text without structural constraints.

        Uses ModelRouter to select the most cost-effective model when
        a task_name is provided.
        """
        if messages is None:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

        # Apply deterministic temperature override first
        if temperature is None and self._deterministic_temp is not None:
            temperature = self._deterministic_temp

        model = self.config.model
        if task_name:
            routed_config = self.model_router.select_config(
                task_name=task_name,
                base_config=self.config,
                complexity_override=complexity_override,
            )
            model = routed_config.model
            if temperature is None:
                temperature = routed_config.temperature

        try:
            response = completion(
                model=model,
                messages=messages,
                temperature=temperature or self.config.temperature,
                max_tokens=self.config.max_tokens,
                timeout=self.config.timeout_seconds,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            raise LLMError(f"Text generation failed: {e}") from e

    def summarize_config(self) -> dict[str, Any]:
        """Return current LLM configuration summary."""
        return {
            "provider": self.config.provider,
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "routes": {
                k.value: v for k, v in self.model_router.routes.items()
            },
        }
