"""Reference formatting for academic citations.

Implements proper formatting for APA, Chicago, MLA, IEEE, and Vancouver
citation styles using the canonical SourceRecord model.

Supports:
- In-text citations (author-year, numeric)
- Bibliography/reference list entries
- CSL-JSON compatible data model
"""

from __future__ import annotations

from typing import Callable, Optional

from academic_assistant.core.models import (
    Author,
    CitationStyle,
    SourceRecord,
    SourceType,
)

# ──────────────────────────────────────────────
#  Core Formatter
# ──────────────────────────────────────────────


class ReferenceFormatter:
    """Format academic citations in various styles.

    Provides both inline citation formatting and full bibliography entries
    for APA, Chicago, MLA, IEEE, and Vancouver styles.
    """

    STYLE_NAMES: dict[CitationStyle, str] = {
        CitationStyle.APA: "APA (7th ed.)",
        CitationStyle.CHICAGO: "Chicago (17th ed.)",
        CitationStyle.MLA: "MLA (9th ed.)",
        CitationStyle.IEEE: "IEEE",
        CitationStyle.VANCOUVER: "Vancouver",
    }

    def format_citation(
        self,
        source: SourceRecord,
        style: CitationStyle = CitationStyle.APA,
    ) -> str:
        """Format a single source as a bibliography entry in the given style.

        Args:
            source: The source record to format.
            style: The citation style to use.

        Returns:
            Formatted citation string.
        """
        formatter = self._get_formatter(style)
        return formatter(source)

    def format_inline(
        self,
        source: SourceRecord,
        style: CitationStyle = CitationStyle.APA,
        page: Optional[str] = None,
    ) -> str:
        """Format an in-text citation.

        Args:
            source: The source record to cite.
            style: The citation style to use.
            page: Optional page number for direct quotes.

        Returns:
            Formatted inline citation string.
        """
        if style == CitationStyle.APA:
            return self._inline_apa(source, page)
        elif style == CitationStyle.CHICAGO:
            return self._inline_chicago(source, page)
        elif style == CitationStyle.MLA:
            return self._inline_mla(source, page)
        elif style == CitationStyle.IEEE:
            return self._inline_numeric(source, "[", "]")
        elif style == CitationStyle.VANCOUVER:
            return self._inline_numeric(source, "(", ")")
        return self._inline_apa(source, page)

    def format_bibliography(
        self,
        sources: list[SourceRecord],
        style: CitationStyle = CitationStyle.APA,
    ) -> str:
        """Format a complete bibliography/references section.

        Args:
            sources: List of source records to include.
            style: The citation style to use.

        Returns:
            Formatted bibliography as a single string.
        """
        formatter = self._get_formatter(style)
        entries = [formatter(s) for s in sources]

        # Sort alphabetically for author-year styles
        if style in (CitationStyle.APA, CitationStyle.CHICAGO, CitationStyle.MLA):
            entries.sort(
                key=lambda e: e.lower().lstrip("0123456789").strip(". ").lower()
            )

        return "\n\n".join(entries)

    def _get_formatter(
        self, style: CitationStyle
    ) -> Callable[[SourceRecord], str]:
        """Get the formatter function for a given style."""
        formatters = {
            CitationStyle.APA: self._format_apa,
            CitationStyle.CHICAGO: self._format_chicago,
            CitationStyle.MLA: self._format_mla,
            CitationStyle.IEEE: self._format_ieee,
            CitationStyle.VANCOUVER: self._format_vancouver,
        }
        return formatters.get(style, self._format_apa)

    # ── Author formatting helpers ──

    @staticmethod
    def _format_authors_apa(authors: list[Author], max_authors: int = 20) -> str:
        """Format authors in APA style: Last, F. M., & Last, F. M."""
        if not authors:
            return "Unknown"
        formatted = []
        for a in authors:
            if a.family_name:
                initials = ""
                if a.given_name:
                    parts = a.given_name.split()
                    initials = " " + "".join(
                        f"{p[0]}." for p in parts if p
                    )
                formatted.append(f"{a.family_name}{initials}")
            else:
                formatted.append(a.full_name)
        if len(formatted) == 1:
            return formatted[0]
        elif len(formatted) == 2:
            return f"{formatted[0]} & {formatted[1]}"
        elif len(formatted) <= max_authors:
            return f"{', '.join(formatted[:-1])}, & {formatted[-1]}"
        else:
            return f"{formatted[0]} et al."

    @staticmethod
    def _format_authors_chicago(authors: list[Author]) -> str:
        """Format authors in Chicago style: Last, First M., and First M. Last."""
        if not authors:
            return "Unknown"
        formatted = []
        for a in authors:
            if a.family_name and a.given_name:
                formatted.append(f"{a.family_name}, {a.given_name}")
            elif a.family_name:
                formatted.append(a.family_name)
            else:
                formatted.append(a.full_name)
        if len(formatted) <= 2:
            return f"{formatted[0]} and {formatted[1]}" if len(formatted) == 2 else formatted[0]
        return f"{', '.join(formatted[:-1])}, and {formatted[-1]}"

    @staticmethod
    def _format_authors_mla(authors: list[Author]) -> str:
        """Format authors in MLA style: Last, First M., and First M. Last."""
        if not authors:
            return "Unknown"
        formatted = []
        for a in authors:
            if a.family_name and a.given_name:
                formatted.append(f"{a.family_name}, {a.given_name}")
            elif a.family_name:
                formatted.append(a.family_name)
            else:
                formatted.append(a.full_name)
        if len(formatted) == 1:
            return formatted[0]
        elif len(formatted) == 2:
            return f"{formatted[0]}, and {formatted[1]}"
        else:
            return f"{formatted[0]}, et al."

    @staticmethod
    def _format_authors_ieee(authors: list[Author]) -> str:
        """Format authors in IEEE style: F. M. Last, F. M. Last, and F. M. Last."""
        if not authors:
            return "Unknown"
        formatted = []
        for a in authors:
            initials = ""
            if a.given_name:
                initials = " " + "".join(
                    f"{p[0]}." for p in a.given_name.split() if p
                )
            last = a.family_name or a.full_name
            formatted.append(f"{initials.strip() if initials else ''}{' ' if initials else ''}{last}".strip())
        if len(formatted) == 1:
            return formatted[0]
        elif len(formatted) == 2:
            return f"{formatted[0]} and {formatted[1]}"
        return f"{', '.join(formatted[:-1])}, and {formatted[-1]}"

    # ── Style-specific formatters ──

    def _format_apa(self, source: SourceRecord) -> str:
        """Format a full APA 7th edition reference entry."""
        authors = self._format_authors_apa(source.authors)
        year = f"({source.year})" if source.year else "(n.d.)"

        title = source.title
        if source.source_type in (
            SourceType.BOOK, SourceType.THESIS,
        ):
            title = f"<i>{title}</i>"  # Italic for books
        else:
            title = title  # Plain for articles

        # Journal article
        if source.source_type == SourceType.JOURNAL_ARTICLE:
            journal = f"<i>{source.journal}</i>" if source.journal else ""
            volume = source.volume or ""
            issue = f"({source.issue})" if source.issue else ""
            pages = source.pages or ""
            doi = f"https://doi.org/{source.doi}" if source.doi else ""

            parts = [f"{authors} {year}.", title, journal]
            if volume:
                vol_issue = f"{volume}{issue}, {pages}" if pages else f"{volume}{issue}"
                parts.append(vol_issue)
            if doi:
                parts.append(doi)
            return " ".join(parts)

        # Book
        if source.source_type == SourceType.BOOK:
            publisher = source.publisher or ""
            doi = f"https://doi.org/{source.doi}" if source.doi else ""
            parts = [f"{authors} {year}.", title, publisher]
            if doi:
                parts.append(doi)
            return " ".join(p for p in parts if p)

        # Default
        doi = f"https://doi.org/{source.doi}" if source.doi else ""
        journal = source.journal or ""
        publisher = source.publisher or ""
        parts = [
            f"{authors} {year}.", title,
            journal or publisher,
        ]
        if doi:
            parts.append(doi)
        return " ".join(p for p in parts if p)

    def _format_chicago(self, source: SourceRecord) -> str:
        """Format a full Chicago 17th edition bibliography entry."""
        authors = self._format_authors_chicago(source.authors)
        year = str(source.year) if source.year else "n.d."

        title = source.title

        if source.source_type == SourceType.JOURNAL_ARTICLE:
            journal = source.journal or ""
            volume = source.volume or ""
            issue = source.issue or ""
            pages = source.pages or ""
            doi = f"https://doi.org/{source.doi}" if source.doi else ""

            parts = [f"{authors}.", title]
            journal_part = journal
            if volume:
                journal_part += f" {volume}"
                if issue:
                    journal_part += f", no. {issue}"
                if pages:
                    journal_part += f" ({year}): {pages}"
            else:
                journal_part += f" ({year})"
            parts.append(journal_part)
            if doi:
                parts.append(doi)
            return ". ".join(parts)

        # Book
        if source.source_type == SourceType.BOOK:
            publisher = source.publisher or ""
            doi = f"https://doi.org/{source.doi}" if source.doi else ""
            parts = [f"{authors}.", title, f"{publisher}, {year}."]
            if doi:
                parts.append(doi)
            return " ".join(parts)

        # Default
        return f"{authors}. {title}. {source.journal or source.publisher or ''}, {year}."

    def _format_mla(self, source: SourceRecord) -> str:
        """Format a full MLA 9th edition works cited entry."""
        authors = self._format_authors_mla(source.authors)
        year = str(source.year) if source.year else "n.d."

        title = f"\"{source.title}\""
        if source.source_type == SourceType.BOOK:
            title = f"<i>{source.title}</i>"

        if source.source_type == SourceType.JOURNAL_ARTICLE:
            journal = f"<i>{source.journal}</i>" if source.journal else ""
            volume = source.volume or ""
            issue = source.issue or ""
            pages = source.pages or ""
            doi = f"doi:{source.doi}" if source.doi else ""

            parts = [f"{authors}.", title, journal]
            vol_issue = f"vol. {volume}" if volume else ""
            if issue:
                vol_issue += f", no. {issue}" if vol_issue else f"no. {issue}"
            if vol_issue:
                parts.append(vol_issue)
            if year:
                parts.append(year)
            if pages:
                parts.append(f"pp. {pages}")
            if doi:
                parts.append(doi)
            return ", ".join(parts)

        # Book
        if source.source_type == SourceType.BOOK:
            publisher = source.publisher or ""
            parts = [f"{authors}.", title, publisher, year]
            return ", ".join(parts)

        # Default
        return f"{authors}. {title}. {source.journal or source.publisher or ''}, {year}."

    def _format_ieee(self, source: SourceRecord) -> str:
        """Format a full IEEE reference entry."""
        authors = self._format_authors_ieee(source.authors)
        year = str(source.year) if source.year else "n.d."

        if source.source_type == SourceType.JOURNAL_ARTICLE:
            title = f"\"{source.title},\""
            journal = f"<i>{source.journal}</i>" if source.journal else ""
            volume = source.volume or ""
            issue = source.issue or ""
            pages = source.pages or ""
            doi = f"doi: {source.doi}" if source.doi else ""

            parts = [authors, title, journal]
            if volume:
                vol_part = f"vol. {volume}"
                if issue:
                    vol_part += f", no. {issue}"
                parts.append(vol_part)
            if pages:
                parts.append(f"pp. {pages}")
            if year:
                parts.append(year)
            if doi:
                parts.append(doi)
            return ", ".join(parts)

        # Book
        if source.source_type == SourceType.BOOK:
            title = f"<i>{source.title}</i>"
            publisher = source.publisher or ""
            doi = f"doi: {source.doi}" if source.doi else ""
            parts = [authors, title, publisher, year]
            if doi:
                parts.append(doi)
            return ", ".join(parts)

        # Default
        return f"{authors}, \"{source.title},\" {source.journal or source.publisher or ''}, {year}."

    def _format_vancouver(self, source: SourceRecord) -> str:
        """Format a full Vancouver reference entry."""
        authors = self._format_authors_vancouver(source.authors)
        year = str(source.year) if source.year else "n.d."

        if source.source_type == SourceType.JOURNAL_ARTICLE:
            title = source.title
            journal = source.journal or ""
            abbreviation = self._abbreviate_journal(journal)
            volume = source.volume or ""
            issue = source.issue or ""
            pages = source.pages or ""
            doi = f"doi: {source.doi}" if source.doi else ""

            parts = [f"{authors}.", title, abbreviation]
            date_part = year
            vol_part = volume
            if issue:
                vol_part += f"({issue})"
            if vol_part:
                date_part += f";{vol_part}"
            if pages:
                date_part += f":{pages}"
            parts.append(date_part + ".")
            if doi:
                parts.append(doi)
            return " ".join(parts)

        # Book
        if source.source_type == SourceType.BOOK:
            publisher = source.publisher or ""
            parts = [f"{authors}.", source.title + ".", publisher + ";", year + "."]
            return " ".join(parts)

        # Default
        return f"{authors}. {source.title}. {source.journal or source.publisher or ''}. {year}."

    @staticmethod
    def _format_authors_vancouver(authors: list[Author]) -> str:
        """Format authors in Vancouver style: Last FM, Last FM, Last FM."""
        if not authors:
            return "Unknown"
        formatted = []
        for a in authors:
            if a.family_name:
                initials = ""
                if a.given_name:
                    initials = " " + "".join(
                        p[0] for p in a.given_name.split() if p
                    )
                formatted.append(f"{a.family_name}{initials}")
            else:
                formatted.append(a.full_name)
        if len(formatted) <= 6:
            return ", ".join(formatted)
        return f"{formatted[0]} et al."

    @staticmethod
    def _abbreviate_journal(name: str) -> str:
        """Simple journal abbreviation (basic implementation).

        In production, this would use the NLM/PubMed journal abbreviation
        database. For now, we do a simple heuristic.
        """
        # Remove common words for abbreviation
        skip_words = {"the", "of", "and", "in", "for", "on", "a", "an"}
        words = name.split()
        abbreviated = []
        for word in words:
            w = word.strip(".,")
            if w.lower() not in skip_words:
                # Take first 4 characters for common words, full for short
                if len(w) > 4:
                    abbreviated.append(w[:4] + ".")
                else:
                    abbreviated.append(w)
            else:
                abbreviated.append(w[0].upper() if w else "")
        return " ".join(abbreviated)

    # ── Inline citation formatters ──

    @staticmethod
    def _inline_apa(source: SourceRecord, page: Optional[str] = None) -> str:
        """Format an APA in-text citation: (Author, year) or (Author, year, p. 123)."""
        author_text = ReferenceFormatter._format_authors_apa(
            source.authors, max_authors=3
        )
        year = source.year or "n.d."
        if page:
            return f"({author_text}, {year}, p. {page})"
        return f"({author_text}, {year})"

    @staticmethod
    def _inline_chicago(source: SourceRecord, page: Optional[str] = None) -> str:
        """Format a Chicago in-text citation: (Author year) or (Author year, 123)."""
        author_text = ReferenceFormatter._format_authors_chicago(source.authors)
        year = source.year or "n.d."
        if page:
            return f"({author_text} {year}, {page})"
        return f"({author_text} {year})"

    @staticmethod
    def _inline_mla(source: SourceRecord, page: Optional[str] = None) -> str:
        """Format an MLA in-text citation: (Author page) or (Author page)."""
        author_text = ReferenceFormatter._format_authors_mla(source.authors)
        if page:
            return f"({author_text} {page})"
        return f"({author_text} {source.year or 'n.d.'})"

    @staticmethod
    def _inline_numeric(
        source: SourceRecord, open_bracket: str, close_bracket: str
    ) -> str:
        """Format a numeric in-text citation: [1] or (1)."""
        # Numeric citations need a sequential number; we use DOI hash as stand-in
        doi = source.doi or str(source.id)
        idx = abs(hash(doi)) % 100 + 1
        return f"{open_bracket}{idx}{close_bracket}"
