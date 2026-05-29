"""Tests for the PDF compiler module."""

from __future__ import annotations

from pathlib import Path

from academic_assistant.export.compiler import PdfCompiler


class TestPdfCompiler:
    """Tests for PdfCompiler."""

    def test_init(self) -> None:
        compiler = PdfCompiler()
        assert compiler is not None

    def test_check_compiler(self) -> None:
        """Check compiler (may or may not be installed on CI)."""
        compiler = PdfCompiler()
        result = compiler.check_compiler()
        assert "available" in result
        assert isinstance(result["available"], bool)
        assert "path" in result
        assert "version" in result

    def test_compile_missing_directory(self) -> None:
        """Test compile with missing directory."""
        compiler = PdfCompiler()
        result = compiler.compile(
            project_dir=Path("/nonexistent/path"),
            file_name="main.tex",
        )
        assert isinstance(result, dict)
        assert result.get("success") is False

    def test_check_compiler_structure(self) -> None:
        """Verify the structure of the check result."""
        compiler = PdfCompiler()
        result = compiler.check_compiler()
        assert "available" in result
        assert "path" in result
        assert "version" in result

    def test_compile_empty_dir(self, tmp_path: Path) -> None:
        """Test compiling from an empty directory."""
        compiler = PdfCompiler()
        result = compiler.compile(
            project_dir=tmp_path,
            file_name="main.tex",
        )
        assert isinstance(result, dict)
        assert "success" in result
