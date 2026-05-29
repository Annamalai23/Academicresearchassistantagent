"""PDF compilation for LaTeX projects.

Provides tools to compile LaTeX projects into PDF using latexmk,
with graceful error handling and progress reporting.

Supports:
- latexmk compilation with configurable arguments
- Error parsing and reporting
- Compilation status callbacks
- Cross-platform support (macOS, Linux, Windows)
"""

from __future__ import annotations

import logging
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from academic_assistant.core.config import load_config

logger = logging.getLogger("academic_assistant.export.compiler")


class PdfCompiler:
    """Compile LaTeX projects to PDF using latexmk.

    Provides compilation, error handling, and progress reporting
    for LaTeX document generation.

    Example:
        compiler = PdfCompiler()
        result = compiler.compile("/path/to/latex/project")
        if result["success"]:
            print(f"PDF generated: {result['pdf_path']}")
    """

    def __init__(
        self,
        compiler: str = "latexmk",
        compiler_args: Optional[list[str]] = None,
        timeout_seconds: int = 300,
    ) -> None:
        self.config = load_config()

        self.compiler = compiler or self._detect_compiler()
        self.compiler_args = compiler_args or [
            "-pdf",
            "-interaction=nonstopmode",
            "-halt-on-error",
        ]
        self.timeout_seconds = timeout_seconds

    def compile(
        self,
        project_dir: str | Path,
        file_name: str = "main.tex",
        clean_after: bool = False,
        open_pdf: bool = False,
    ) -> dict[str, Any]:
        """Compile a LaTeX project to PDF.

        Args:
            project_dir: Path to the LaTeX project directory.
            file_name: The main .tex file name.
            clean_after: Whether to clean auxiliary files after compilation.
            open_pdf: Whether to open the PDF after compilation.

        Returns:
            Dict with keys:
                - success (bool): Whether compilation succeeded.
                - pdf_path (str | None): Path to the generated PDF.
                - log (str): Full compilation log.
                - errors (list[str]): Parsed error messages.
                - warnings (list[str]): Parsed warning messages.
        """
        project_path = Path(project_dir).expanduser().resolve()
        tex_path = project_path / file_name

        if not tex_path.exists():
            return {
                "success": False,
                "pdf_path": None,
                "log": f"File not found: {tex_path}",
                "errors": [f"File not found: {tex_path}"],
                "warnings": [],
            }

        # Build command
        cmd = [self.compiler, *self.compiler_args, file_name]

        logger.info(
            "Compiling LaTeX project: %s", project_path
        )

        try:
            result = subprocess.run(
                cmd,
                cwd=str(project_path),
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "pdf_path": None,
                "log": f"Compilation timed out after {self.timeout_seconds}s",
                "errors": ["Compilation timed out"],
                "warnings": [],
            }
        except FileNotFoundError:
            return {
                "success": False,
                "pdf_path": None,
                "log": (
                    f"Compiler '{self.compiler}' not found. "
                    "Install LaTeX (TeX Live/MiKTeX/MacTeX) and latexmk."
                ),
                "errors": [f"'{self.compiler}' not found on system PATH"],
                "warnings": [],
            }
        except Exception as e:
            return {
                "success": False,
                "pdf_path": None,
                "log": f"Compilation failed: {e}",
                "errors": [str(e)],
                "warnings": [],
            }

        # Parse the log
        full_log = result.stdout + "\n" + result.stderr
        errors = self._parse_errors(full_log)
        warnings = self._parse_warnings(full_log)

        # Find the generated PDF
        pdf_path = None
        if result.returncode == 0:
            pdf_file = project_path / (tex_path.stem + ".pdf")
            if pdf_file.exists():
                pdf_path = str(pdf_file)
                logger.info(
                    "PDF generated: %s (%.1f KB)",
                    pdf_path,
                    pdf_file.stat().st_size / 1024,
                )

        # Clean auxiliary files if requested
        if clean_after and result.returncode == 0:
            self._clean_aux(project_path, file_name)

        # Open PDF if requested
        if open_pdf and pdf_path:
            self._open_pdf(pdf_path)

        return {
            "success": result.returncode == 0,
            "pdf_path": pdf_path,
            "log": full_log[:5000],  # Truncate to avoid huge responses
            "errors": errors[:20],
            "warnings": warnings[:20],
        }

    def check_compiler(self) -> dict[str, Any]:
        """Check if the LaTeX compiler is available on the system.

        Returns:
            Dict with available (bool), path (str | None), version (str).
        """
        try:
            result = subprocess.run(
                [self.compiler, "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                version_line = result.stdout.split("\n")[0] if result.stdout else "Unknown"
                return {
                    "available": True,
                    "path": self._which(self.compiler),
                    "version": version_line,
                }
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        # Fall back: check for basic pdflatex
        for cmd in ["pdflatex", "xelatex", "lualatex"]:
            try:
                result = subprocess.run(
                    [cmd, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0:
                    version_line = result.stdout.split("\n")[0] if result.stdout else "Unknown"
                    return {
                        "available": True,
                        "path": self._which(cmd),
                        "version": version_line,
                    }
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue

        return {
            "available": False,
            "path": None,
            "version": "LaTeX compiler not found",
        }

    # ── Internal helpers ──

    @staticmethod
    def _detect_compiler() -> str:
        """Detect the best available LaTeX compiler."""
        for cmd in ["latexmk", "pdflatex", "xelatex", "lualatex"]:
            try:
                subprocess.run(
                    [cmd, "--version"],
                    capture_output=True,
                    timeout=5,
                )
                return cmd
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue
        return "latexmk"

    @staticmethod
    def _parse_errors(log: str) -> list[str]:
        """Parse LaTeX errors from the compilation log."""
        errors: list[str] = []
        # Common LaTeX error patterns
        patterns = [
            r"^! (.*)$",  # Standard LaTeX errors starting with !
            r"^Error: (.*)$",
            r"^latexmk: (.*error.*)$",
            r"^! LaTeX Error: (.*)$",
            r"^! Package .* Error: (.*)$",
        ]
        for line in log.split("\n"):
            for pattern in patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    errors.append(match.group(1).strip())
                    break
        return errors

    @staticmethod
    def _parse_warnings(log: str) -> list[str]:
        """Parse LaTeX warnings from the compilation log."""
        warnings: list[str] = []
        patterns = [
            r"^LaTeX Warning: (.*)$",
            r"^Package .* Warning: (.*)$",
            r"^Overfull \\hbox.*$",
            r"^Underfull \\hbox.*$",
        ]
        for line in log.split("\n"):
            for pattern in patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    msg = match.group(1).strip() if match.lastindex else line.strip()
                    warnings.append(msg)
                    break
        return warnings

    @staticmethod
    def _clean_aux(project_dir: Path, file_name: str) -> None:
        """Clean auxiliary LaTeX files."""
        stem = Path(file_name).stem
        extensions_to_remove = [
            ".aux", ".log", ".out", ".toc", ".lof", ".lot",
            ".bbl", ".blg", ".bcf", ".run.xml", ".fls", ".fdb_latexmk",
            ".synctex.gz", ".nav", ".snm", ".vrb",
        ]
        for ext in extensions_to_remove:
            aux_file = project_dir / f"{stem}{ext}"
            if aux_file.exists():
                aux_file.unlink()

    @staticmethod
    def _open_pdf(pdf_path: str) -> None:
        """Open a PDF file using the system's default viewer."""
        try:
            system = platform.system()
            if system == "Darwin":  # macOS
                subprocess.run(["open", pdf_path], check=False)
            elif system == "Linux":
                subprocess.run(["xdg-open", pdf_path], check=False)
            elif system == "Windows":
                os.startfile(pdf_path)  # type: ignore[attr-defined]
        except Exception as e:
            logger.warning("Failed to open PDF: %s", e)

    @staticmethod
    def _which(cmd: str) -> Optional[str]:
        """Find the path to an executable."""
        try:
            result = subprocess.run(
                ["which", cmd] if sys.platform != "win32" else ["where", cmd],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        return None
