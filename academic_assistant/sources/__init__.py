"""Academic source API connectors for literature search.

Provides connectors to OpenAlex, Crossref, and Semantic Scholar APIs.
"""

from academic_assistant.sources.crossref import CrossrefClient
from academic_assistant.sources.openalex import OpenAlexClient
from academic_assistant.sources.semantic_scholar import SemanticScholarClient

__all__ = ["OpenAlexClient", "CrossrefClient", "SemanticScholarClient"]
