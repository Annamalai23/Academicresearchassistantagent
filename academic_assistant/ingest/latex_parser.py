"""LaTeX document parser.

Extracts sections, text content, and citations from .tex files.
Uses regex-based parsing rather than a full LaTeX parser,
providing good-enough extraction for academic workflow support.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


class LatexParser:
    """Parse LaTeX documents, extracting structure and text."""

    SUPPORTED_EXTENSIONS = {".tex"}

    # Regex patterns
    SECTION_PATTERN = re.compile(
        r"\\(section|subsection|subsubsection|chapter|part)\*?\s*\{(.*?)\}"
    )
    CITE_PATTERN = re.compile(r"\\(cite|citep|citet)\{([^}]*)\}")
    LABEL_PATTERN = re.compile(r"\\label\{(.*?)\}")
    REF_PATTERN = re.compile(r"\\ref\{(.*?)\}")
    EQUATION_PATTERN = re.compile(
        r"\\begin\{equation\}.*?\\end\{equation\}", re.DOTALL
    )
    FIGURE_PATTERN = re.compile(r"\\begin\{figure\}.*?\\end\{figure\}", re.DOTALL)
    TABLE_PATTERN = re.compile(r"\\begin\{table\}.*?\\end\{table\}", re.DOTALL)
    COMMENT_PATTERN = re.compile(r"(?<!\\)%.*$", re.MULTILINE)
    INCLUDEGRAPHICS_PATTERN = re.compile(r"\\includegraphics(?:\[.*?\])?\s*\{(.*?)\}")
    BIBLIOGRAPHY_PATTERN = re.compile(r"\\bibliography\{(.*?)\}")
    BIBLIOGRAPHYPATH_PATTERN = re.compile(r"\\addbibresource\{(.*?)\}")
    DOCUMENTCLASS_PATTERN = re.compile(r"\\documentclass(?:\[.*?\])?\s*\{(.*?)\}")
    TITLE_PATTERN = re.compile(r"\\title\{(.*?)\}")
    AUTHOR_PATTERN = re.compile(r"\\author\{(.*?)\}")

    def parse(self, path: str | Path) -> tuple[str, list[dict[str, Any]]]:
        """Parse a LaTeX file and extract text and structure.

        Args:
            path: Path to the .tex file.

        Returns:
            Tuple of (full_text, sections).
            Sections is a list of dicts with title, level, and text.

        Raises:
            FileNotFoundError: If the file doesn't exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"LaTeX file not found: {path}")

        raw_text = path.read_text(encoding="utf-8")

        # Remove comments
        clean_text = self.COMMENT_PATTERN.sub("", raw_text)

        # Extract sections
        sections: list[dict[str, Any]] = []
        current_section: dict[str, Any] = {"title": "preamble", "level": 0, "text": ""}

        level_map = {"part": 0, "chapter": 1, "section": 2,
                     "subsection": 3, "subsubsection": 4}

        for line in clean_text.split("\n"):
            section_match = self.SECTION_PATTERN.search(line)
            if section_match:
                if str(current_section.get("text", "")).strip():
                    sections.append(dict(current_section))
                level = level_map.get(section_match.group(1), 2)
                current_section = {
                    "title": str(section_match.group(2)),
                    "level": level,
                    "text": "",
                }
            else:
                current_section["text"] = str(current_section.get("text", "")) + line + "\n"

        if str(current_section.get("text", "")).strip():
            sections.append(dict(current_section))

        # Build readable text by stripping LaTeX commands
        readable = self._clean_latex(clean_text)

        return readable, sections

    def extract_citations(self, path: str | Path) -> list[str]:
        """Extract all citation keys from a LaTeX file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"LaTeX file not found: {path}")

        raw_text = path.read_text(encoding="utf-8")
        clean_text = self.COMMENT_PATTERN.sub("", raw_text)

        citations: list[str] = []
        for match in self.CITE_PATTERN.finditer(clean_text):
            keys = [k.strip() for k in match.group(2).split(",")]
            citations.extend(k for k in keys if k)

        return list(dict.fromkeys(citations))  # Deduplicate preserving order

    def extract_bibliography_files(self, path: str | Path) -> list[str]:
        """Extract referenced bibliography file paths from a LaTeX file."""
        path = Path(path)
        raw_text = path.read_text(encoding="utf-8")

        bib_files: list[str] = []
        for match in self.BIBLIOGRAPHY_PATTERN.finditer(raw_text):
            bib_files.extend(f.strip() for f in match.group(1).split(","))
        for match in self.BIBLIOGRAPHYPATH_PATTERN.finditer(raw_text):
            bib_files.append(match.group(1))

        return bib_files

    def extract_metadata(self, path: str | Path) -> dict[str, str | None]:
        """Extract basic metadata from a LaTeX file."""
        path = Path(path)
        raw_text = path.read_text(encoding="utf-8")

        title_match = self.TITLE_PATTERN.search(raw_text)
        author_match = self.AUTHOR_PATTERN.search(raw_text)
        docclass_match = self.DOCUMENTCLASS_PATTERN.search(raw_text)

        return {
            "title": title_match.group(1) if title_match else None,
            "author": author_match.group(1) if author_match else None,
            "document_class": docclass_match.group(1) if docclass_match else None,
        }

    def _clean_latex(self, text: str) -> str:
        """Remove LaTeX commands and produce readable text."""
        # Remove equation environments
        text = self.EQUATION_PATTERN.sub("[equation]", text)
        text = self.FIGURE_PATTERN.sub("[figure]", text)
        text = self.TABLE_PATTERN.sub("[table]", text)

        # Remove in-line math
        text = re.sub(r"\$[^$]*\$", "", text)
        text = re.sub(r"\\\[.*?\\\]", "", text, flags=re.DOTALL)

        # Remove citations and refs
        text = self.CITE_PATTERN.sub("[citation]", text)
        text = self.REF_PATTERN.sub("[ref]", text)
        text = self.LABEL_PATTERN.sub("", text)

        # Remove specific commands with arguments
        text = re.sub(r"\\(textbf|textit|emph|underline)\{(.*?)\}", r"\2", text)
        text = re.sub(r"\\(url|href)\{([^}]*)\}", r"\2", text)
        text = re.sub(r"\\(footnote|todo|note)\{(.*?)\}", r"(\2)", text)

        # Remove includegraphics
        text = self.INCLUDEGRAPHICS_PATTERN.sub("[image: \1]", text)

        # Remove remaining control sequences
        text = re.sub(r"\\[a-zA-Z]+(\[.*?\])?(\{.*?\})?", "", text)

        # Clean up whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" {2,}", " ", text)

        return text.strip()
