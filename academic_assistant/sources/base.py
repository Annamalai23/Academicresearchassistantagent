"""Base classes and utilities for source API connectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import httpx

from academic_assistant.core.models import SearchResult


class SourceAPIClient(ABC):
    """Abstract base class for academic source API clients."""

    BASE_URL: str = ""
    SOURCE_NAME: str = ""

    def __init__(self, timeout_seconds: int = 30, max_retries: int = 2) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    @abstractmethod
    def search(self, query: str, limit: int = 10) -> list[SearchResult]:
        """Search for academic sources matching the query."""
        ...

    @abstractmethod
    def fetch_by_doi(self, doi: str) -> Optional[SearchResult]:
        """Fetch a specific work by its DOI."""
        ...

    def _build_client(self) -> httpx.Client:
        """Create an HTTPX client with sensible defaults."""
        return httpx.Client(
            base_url=self.BASE_URL,
            timeout=self.timeout_seconds,
            headers=self._default_headers(),
        )

    async def _build_async_client(self) -> httpx.AsyncClient:
        """Create an async HTTPX client."""
        return httpx.AsyncClient(
            base_url=self.BASE_URL,
            timeout=self.timeout_seconds,
            headers=self._default_headers(),
        )

    def _default_headers(self) -> dict[str, str]:
        """Default HTTP headers for API requests."""
        return {
            "User-Agent": "AcademicResearchAssistant/0.1.0 (mailto:research@example.com)",
            "Accept": "application/json",
        }

    def _request(self, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Make a GET request with retry logic."""
        last_error: Exception | None = None
        with self._build_client() as client:
            for attempt in range(self.max_retries + 1):
                try:
                    response = client.get(endpoint, params=params)
                    response.raise_for_status()
                    data: dict[str, Any] = response.json()
                    return data
                except httpx.HTTPStatusError as e:
                    if e.response.status_code == 429 and attempt < self.max_retries:
                        # Rate limited - wait and retry
                        import time
                        time.sleep(1.0 * (attempt + 1))
                        continue
                    raise
                except Exception as e:
                    last_error = e
                    if attempt < self.max_retries:
                        continue
        msg = f"API request failed after {self.max_retries + 1} attempts"
        raise RuntimeError(msg) from last_error
