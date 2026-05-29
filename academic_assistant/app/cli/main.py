"""CLI entry point for the Academic Research Assistant.

Uses Typer for command definitions and Rich for beautiful terminal output.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional
from uuid import UUID

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from academic_assistant import __version__
from academic_assistant.core.config import ensure_storage_dir, load_config
from academic_assistant.core.models import Section, TextChunk
from academic_assistant.core.storage import StorageManager
from academic_assistant.sources.base import SourceAPIClient

# ──────────────────────────────────────────────
#  App & Console
# ──────────────────────────────────────────────

app = typer.Typer(
    name="acad",
    help="Academic Research Assistant - AI-powered copilot for research and writing",
    rich_markup_mode="rich",
)

console = Console()
err_console = Console(stderr=True)


# ──────────────────────────────────────────────
#  Callbacks
# ──────────────────────────────────────────────


def _get_storage() -> StorageManager:
    """Get a configured StorageManager instance."""
    config = load_config()
    return StorageManager(config)


# ──────────────────────────────────────────────
#  Version
# ──────────────────────────────────────────────


def version_callback(value: bool) -> None:
    if value:
        console.print(f"Academic Research Assistant v{__version__}")
        raise typer.Exit()


# ──────────────────────────────────────────────
#  Commands
# ──────────────────────────────────────────────


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", "-V", help="Show version", callback=version_callback
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable verbose output"),
) -> None:
    """Academic Research Assistant - AI-powered copilot for research and writing."""
    if verbose:
        console.print("[dim]Verbose mode enabled[/dim]")


@app.command()
def init(
    name: str = typer.Argument(..., help="Project name"),
    description: str = typer.Option("", "--description", "-d", help="Project description"),
    journal: Optional[str] = typer.Option(None, "--journal", "-j", help="Target journal"),
) -> None:
    """Initialize a new research project."""
    storage = _get_storage()
    project = storage.create_project(name=name, description=description, target_journal=journal)

    console.print(
        Panel(
            f"[bold green]✓[/bold green] Project '[bold]{project.name}[/bold]' created\n"
            f"  [dim]ID:[/dim] {project.id}\n"
            f"  [dim]Created:[/dim] {project.created_at.strftime('%Y-%m-%d %H:%M')}",
            title="Project Created",
            border_style="green",
        )
    )


@app.command(name="list")
def list_projects() -> None:
    """List all research projects."""
    storage = _get_storage()
    projects = storage.list_projects()

    if not projects:
        console.print("[yellow]No projects found. Create one with 'acad init'.[/yellow]")
        return

    table = Table(title="Research Projects")
    table.add_column("Name", style="cyan")
    table.add_column("ID", style="dim")
    table.add_column("Sources", justify="right")
    table.add_column("Docs", justify="right")
    table.add_column("Updated", style="green")

    for p in projects:
        table.add_row(
            p.name,
            str(p.id)[:8] + "...",
            str(p.source_count),
            str(p.document_count),
            p.updated_at.strftime("%Y-%m-%d"),
        )

    console.print(table)


@app.command()
def info(
    project_id: str = typer.Argument(..., help="Project ID"),
) -> None:
    """Show detailed information about a project."""
    storage = _get_storage()
    project = storage.get_project(project_id)

    if project is None:
        err_console.print(f"[red]Project '{project_id}' not found.[/red]")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[bold]{project.name}[/bold]\n\n"
            f"[dim]Description:[/dim] {project.description or '(none)'}\n"
            f"[dim]Target Journal:[/dim] {project.target_journal or '(none)'}\n"
            f"[dim]Citation Style:[/dim] {project.citation_style.value}\n"
            f"[dim]Sources:[/dim] {project.source_count}\n"
            f"[dim]Documents:[/dim] {project.document_count}\n"
            f"[dim]Created:[/dim] {project.created_at.strftime('%Y-%m-%d %H:%M')}\n"
            f"[dim]Updated:[/dim] "
            f"{project.updated_at.strftime('%Y-%m-%d %H:%M')}",
            title="Project Info",
            border_style="blue",
        )
    )


@app.command()
def delete(
    project_id: str = typer.Argument(..., help="Project ID"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
) -> None:
    """Delete a project and all its data."""
    if not force:
        confirm = typer.confirm(f"Are you sure you want to delete project '{project_id}'?")
        if not confirm:
            console.print("[yellow]Deletion cancelled.[/yellow]")
            return

    storage = _get_storage()
    success = storage.delete_project(project_id)

    if success:
        console.print(f"[green]✓[/green] Project '{project_id}' deleted.")
    else:
        err_console.print(f"[red]Project '{project_id}' not found.[/red]")
        raise typer.Exit(code=1)


@app.command()
def config() -> None:
    """Display current configuration."""
    cfg = load_config()

    table = Table(title="Current Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value")

    table.add_row("Storage Path", cfg.storage_path)
    table.add_row("LLM Provider", cfg.default_provider.provider)
    table.add_row("LLM Model", cfg.default_provider.model)
    table.add_row("Temperature", str(cfg.default_provider.temperature))
    table.add_row("Max Tokens", str(cfg.default_provider.max_tokens))
    table.add_row("Chunk Size", str(cfg.chunk_size))
    table.add_row("Chunk Overlap", str(cfg.chunk_overlap))
    table.add_row("Verbose", str(cfg.verbose))

    console.print(table)


@app.command()
def status() -> None:
    """Show system status and storage info.

    Displays the health of the system including storage path,
    database status, project count, and LLM configuration.

    Examples:

      acad status
    """
    cfg = load_config()
    storage_dir = ensure_storage_dir(cfg)

    storage = _get_storage()
    projects = storage.list_projects()
    db_exists = (storage_dir / "academic_assistant.db").exists()
    db_status = "[green]✓[/green]" if db_exists else "[red]✗[/red]"

    # Check API keys
    api_key_configured = bool(cfg.default_provider.api_key)
    api_status = "[green]✓[/green]" if api_key_configured else "[yellow]⚠ Not set[/yellow]"

    total_docs = sum(p.document_count for p in projects)
    total_sources = sum(p.source_count for p in projects)

    console.print(
        Panel(
            f"[bold]Academic Research Assistant v{__version__}[/bold]\n\n"
            f"[dim]Storage:[/dim] {storage_dir}\n"
            f"[dim]Projects:[/dim] {len(projects)}\n"
            f"[dim]Documents:[/dim] {total_docs}\n"
            f"[dim]Sources:[/dim] {total_sources}\n"
            f"[dim]LLM:[/dim] {cfg.default_provider.provider}/{cfg.default_provider.model}\n"
            f"[dim]Database:[/dim] {db_status}\n"
            f"[dim]API Key:[/dim] {api_status}",
            title="System Status",
            border_style="green",
        )
    )


# ──────────────────────────────────────────────
#  Ingest Command
# ──────────────────────────────────────────────


@app.command()
def ingest(
    project_id: str = typer.Argument(
        ..., help="Project ID (use 'acad list' to find project IDs)",
        metavar="PROJECT_ID",
    ),
    file_path: str = typer.Argument(
        ..., help="Path to the file to ingest (supported: .pdf, .tex, .docx, .bib)",
        metavar="FILE_PATH",
    ),
    no_embed: bool = typer.Option(False, "--no-embed", help="Skip embedding generation"),
) -> None:
    """Ingest a document (PDF, LaTeX, DOCX, BibTeX) into a project.

    Examples:

      acad ingest <project_id> paper.pdf

      acad ingest <project_id> references.bib

      acad ingest <project_id> manuscript.tex --no-embed
    """
    storage = _get_storage()
    cfg = load_config()

    project = storage.get_project(project_id)
    if project is None:
        err_console.print(f"[red]Project '{project_id}' not found.[/red]")
        raise typer.Exit(code=1)

    path = Path(file_path)
    if not path.exists():
        err_console.print(f"[red]File not found: {path}[/red]")
        raise typer.Exit(code=1)

    ext = path.suffix.lower()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task(f"[cyan]Parsing {path.name}...", total=None)

        source_records: list[Any] = []
        text_content: str = ""
        file_type: str = ext.lstrip(".")
        title: str | None = path.stem
        page_info: list[dict[str, Any]] | None = None
        meta: dict[str, Any] = {}

        if ext == ".pdf":
            from academic_assistant.ingest import PDFParser
            pdf_parser = PDFParser()
            text_content, pages = pdf_parser.parse(path)
            page_info = pages
            meta = pdf_parser.extract_metadata(path)
            if meta.get("title"):
                title = str(meta["title"])

        elif ext == ".tex":
            from academic_assistant.ingest import LatexParser
            tex_parser = LatexParser()
            text_content, _sections = tex_parser.parse(path)
            meta = tex_parser.extract_metadata(path)
            if meta.get("title"):
                title = str(meta["title"])

        elif ext == ".docx":
            from academic_assistant.ingest import DocxParser
            docx_parser = DocxParser()
            text_content, _paras = docx_parser.parse(path)

        elif ext == ".bib":
            from academic_assistant.ingest import BibParser
            bib_parser = BibParser()
            source_records = bib_parser.parse(path)
            text_content = "\n\n".join(
                f"{s.formatted_citation()}" for s in source_records
            )
            title = f"BibTeX references from {path.name}"

        else:
            err_console.print(
                f"[red]Unsupported file type: {ext}. "
                f"Supported: .pdf, .tex, .docx, .bib[/red]"
            )
            raise typer.Exit(code=1)

        progress.remove_task(task)

        task = progress.add_task("[cyan]Saving document...", total=None)
        doc = storage.add_document(
            project_id=str(project.id),
            filename=path.name,
            file_type=file_type,
            title=title,
            text_content=text_content,
        )
        progress.remove_task(task)

        if source_records:
            task = progress.add_task("[cyan]Saving references...", total=None)
            for src in source_records:
                storage.add_source(str(project.id), src)
            progress.remove_task(task)

        chunk_count = 0
        if text_content.strip() and not no_embed:
            from academic_assistant.retrieval import TextChunker, VectorStore

            task = progress.add_task("[cyan]Chunking text...", total=None)
            chunker = TextChunker(
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
            )
            chunks_data = chunker.chunk_text(text_content, page_info)
            progress.remove_task(task)

            task = progress.add_task("[cyan]Storing chunks...", total=None)
            text_chunks = [
                TextChunk(
                    document_id=UUID(str(doc.id)),
                    project_id=UUID(str(doc.project_id)),
                    chunk_index=c["index"],
                    text=c["text"],
                    page_number=c.get("page"),
                )
                for c in chunks_data
            ]
            chunk_count = storage.add_chunks(text_chunks)
            progress.remove_task(task)

            try:
                task = progress.add_task("[cyan]Generating embeddings...", total=None)
                vec_store = VectorStore(cfg)
                db_chunks = storage.get_document_chunks(str(doc.id))
                embedded = vec_store.embed_chunks(db_chunks)
                storage.update_chunk_embeddings(
                    [(ec.id, ec.embedding) for ec in embedded if ec.embedding]
                )
                progress.remove_task(task)
            except Exception as e:
                console.print(f"[yellow]⚠ Embedding generation skipped: {e}[/yellow]")

    console.print(
        Panel(
            f"[bold green]✓[/bold green] Ingested '[bold]{path.name}[/bold]'\n"
            f"  [dim]Type:[/dim] {file_type}\n"
            f"  [dim]Text length:[/dim] {len(text_content):,} characters\n"
            f"  [dim]Chunks:[/dim] {chunk_count}\n"
            f"  [dim]References:[/dim] {len(source_records)}\n"
            f"  [dim]Document ID:[/dim] {doc.id}",
            title="Ingest Complete",
            border_style="green",
        )
    )


# ──────────────────────────────────────────────
#  Search Command
# ──────────────────────────────────────────────


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query", metavar="QUERY"),
    source: str = typer.Option(
        "openalex", "--source", "-s", help="Source API (openalex, crossref, semantic_scholar)"
    ),
    limit: int = typer.Option(10, "--limit", "-l", help="Number of results"),
    project_id: Optional[str] = typer.Option(
        None, "--project", "-p", help="Save results to project ID"
    ),
) -> None:
    """Search academic sources for literature.

    Examples:

      acad search "machine learning in education"

      acad search "deep learning" --source crossref --limit 20

      acad search "AI ethics" --source semantic_scholar --project <project_id>
    """

    source_api_map = {
        "openalex": "OpenAlexClient",
        "crossref": "CrossrefClient",
        "semantic_scholar": "SemanticScholarClient",
    }

    if source not in source_api_map:
        err_console.print(
            f"[red]Unknown source: {source}. "
            f"Choose from: {', '.join(source_api_map.keys())}[/red]"
        )
        raise typer.Exit(code=1)

    # Import the appropriate client
    search_client: SourceAPIClient
    if source == "openalex":
        from academic_assistant.sources import OpenAlexClient
        search_client = OpenAlexClient()
    elif source == "crossref":
        from academic_assistant.sources import CrossrefClient
        search_client = CrossrefClient()
    else:
        from academic_assistant.sources import SemanticScholarClient
        search_client = SemanticScholarClient()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task(
            f"[cyan]Searching {source} for '{query}'...", total=None
        )
        try:
            results = search_client.search(query, limit=limit)
        except Exception as e:
            progress.remove_task(task)
            err_console.print(f"[red]Search failed: {e}[/red]")
            raise typer.Exit(code=1)
        progress.remove_task(task)

    if not results:
        console.print("[yellow]No results found.[/yellow]")
        return

    # Display results
    table = Table(title=f"Search Results from {source} ({len(results)})")
    table.add_column("#", style="dim", width=3)
    table.add_column("Title", style="cyan")
    table.add_column("Year", width=5)
    table.add_column("Authors", width=30)
    table.add_column("Citations", justify="right", width=8)

    for i, result in enumerate(results, 1):
        authors_str = "; ".join(a.full_name for a in result.authors[:3])
        if len(result.authors) > 3:
            authors_str += " et al."
        table.add_row(
            str(i),
            result.title[:60] + "..." if len(result.title) > 60 else result.title,
            str(result.year or ""),
            authors_str[:30],
            str(result.citation_count or ""),
        )

    console.print(table)

    # Save to project if requested
    if project_id:
        storage = _get_storage()
        project = storage.get_project(project_id)
        if project is None:
            err_console.print(f"[red]Project '{project_id}' not found.[/red]")
            raise typer.Exit(code=1)

        saved = 0
        for result in results:
            source_record = result.to_source_record()
            storage.add_source(str(project.id), source_record)
            saved += 1

        console.print(f"[green]✓[/green] Saved {saved} results to project '{project.name}'")


# ──────────────────────────────────────────────
#  Doctor & Validate Config Commands
# ──────────────────────────────────────────────


@app.command()
def doctor() -> None:
    """Run system diagnostics to check configuration and prerequisites.

    Validates the environment, configuration, and detects common issues:
    - Checks storage directory and database
    - Verifies LLM API key configuration
    - Checks for available LaTeX compiler
    - Validates config.yaml if present
    - Reports on project count and health

    Examples:

      acad doctor
    """
    cfg = load_config()
    console.print("[bold]Running system diagnostics...[/bold]\n")

    issues: list[str] = []
    passes: list[str] = []

    # 1. Storage check
    try:
        storage_dir = ensure_storage_dir(cfg)
        db_path = storage_dir / "academic_assistant.db"
        if db_path.exists():
            db_size = db_path.stat().st_size
            passes.append(f"Storage: {storage_dir} ({db_size / 1024:.1f} KB database)")
        else:
            passes.append(f"Storage: {storage_dir} (no database yet — run 'acad init')")
    except Exception as e:
        issues.append(f"Storage error: {e}")

    # 2. LLM API key
    if cfg.default_provider.api_key:
        provider = cfg.default_provider.provider
        passes.append(f"LLM API key configured: {provider} ({cfg.default_provider.model})")
    else:
        issues.append(
            "No LLM API key found. Set OPENAI_API_KEY or configure in config.yaml"
        )

    # 3. LaTeX compiler
    try:
        from academic_assistant.export import PdfCompiler
        compiler = PdfCompiler()
        latex_status = compiler.check_compiler()
        if latex_status["available"]:
            passes.append(
                f"LaTeX compiler found: {latex_status.get('version', 'unknown')}"
            )
        else:
            passes.append("LaTeX compiler not found — PDF export disabled (optional)")
    except ImportError:
        passes.append("Export module unavailable")

    # 4. Config file check
    config_file = Path(cfg.storage_path).expanduser().resolve() / "config.yaml"
    if config_file.exists():
        passes.append(f"Config file: {config_file}")
    else:
        passes.append("No config file — using defaults and environment variables")

    # 5. Project health
    try:
        storage = _get_storage()
        projects = storage.list_projects()
        total_docs = sum(p.document_count for p in projects)
        total_src = sum(p.source_count for p in projects)
        passes.append(
            f"Projects: {len(projects)}, Documents: {total_docs}, Sources: {total_src}"
        )
    except Exception as e:
        issues.append(f"Storage access error: {e}")

    # 6. Vector store check
    try:
        import numpy as np
        passes.append(f"NumPy available: {np.__version__}")
    except ImportError:
        issues.append("NumPy not installed — vector search unavailable")

    # Display results
    for p in passes:
        console.print(f"  [green]✓[/green] {p}")
    for i in issues:
        console.print(f"  [red]✗[/red] {i}")

    if not issues:
        console.print("\n[bold green]All checks passed![/bold green]")
    else:
        console.print(
            f"\n[bold yellow]{len(issues)} issue(s) found. See above for details.[/bold yellow]"
        )


@app.command(name="validate-config")
def validate_config() -> None:
    """Validate the configuration file and environment settings.

    Checks the config.yaml file for correctness, validates environment
    variables, and reports any configuration issues.

    Examples:

      acad validate-config

      acad validate-config --verbose
    """
    cfg = load_config()
    console.print("[bold]Validating configuration...[/bold]\n")

    all_ok = True

    # 1. Validate storage path
    storage_path = Path(cfg.storage_path).expanduser().resolve()
    if storage_path.exists():
        console.print(f"  [green]✓[/green] Storage path: {storage_path}")
    else:
        try:
            storage_path.mkdir(parents=True, exist_ok=True)
            console.print(f"  [green]✓[/green] Storage path created: {storage_path}")
        except Exception as e:
            console.print(f"  [red]✗[/red] Storage path not accessible: {e}")
            all_ok = False

    # 2. Validate export path
    export_path = Path(cfg.export_dir).expanduser().resolve()
    if export_path.exists():
        console.print(f"  [green]✓[/green] Export path: {export_path}")
    else:
        try:
            export_path.mkdir(parents=True, exist_ok=True)
            console.print(f"  [green]✓[/green] Export path created: {export_path}")
        except Exception as e:
            console.print(f"  [red]✗[/red] Export path not accessible: {e}")
            all_ok = False

    # 3. Validate LLM provider config
    provider = cfg.default_provider
    if provider.provider in ("openai", "anthropic", "azure", "google", "cohere"):
        console.print(f"  [green]✓[/green] LLM provider: {provider.provider}")
    else:
        console.print(f"  [yellow]⚠[/yellow] Unknown LLM provider: {provider.provider}")

    if provider.model:
        console.print(f"  [green]✓[/green] LLM model: {provider.model}")
    else:
        console.print("  [red]✗[/red] No LLM model configured")
        all_ok = False

    if provider.api_key:
        key_preview = provider.api_key[:8] + "..." if len(provider.api_key) > 8 else "***"
        console.print(f"  [green]✓[/green] API key: {key_preview}")
    else:
        console.print(
            "  [yellow]⚠[/yellow] No API key found. "
            "Set OPENAI_API_KEY env var or add to config.yaml"
        )

    if 0 < provider.temperature <= 2:
        console.print(f"  [green]✓[/green] Temperature: {provider.temperature}")
    else:
        console.print(f"  [yellow]⚠[/yellow] Temperature out of range: {provider.temperature}")

    # 4. Validate chunk settings
    if cfg.chunk_size >= 100:
        console.print(f"  [green]✓[/green] Chunk size: {cfg.chunk_size}")
    else:
        console.print(f"  [yellow]⚠[/yellow] Very small chunk size: {cfg.chunk_size}")

    if cfg.chunk_overlap < cfg.chunk_size:
        console.print(f"  [green]✓[/green] Chunk overlap: {cfg.chunk_overlap}")
    else:
        console.print(
            f"  [red]✗[/red] Chunk overlap ({cfg.chunk_overlap}) must be less than "
            f"chunk size ({cfg.chunk_size})"
        )
        all_ok = False

    # 5. Validate embedding model
    if cfg.embedding_model:
        console.print(f"  [green]✓[/green] Embedding model: {cfg.embedding_model}")

    # 6. Validate model routes
    if cfg.model_routes:
        n_routes = len(cfg.model_routes)
        console.print(
            f"  [green]✓[/green] Model routing: {n_routes} route(s) configured"
        )
        for task, model in cfg.model_routes.items():
            console.print(f"       [dim]{task}[/dim] → {model}")
    else:
        console.print("  [green]✓[/green] Model routing: using default model for all tasks")

    # 7. Validate config file existence
    config_file = storage_path / "config.yaml"
    if config_file.exists():
        try:
            import yaml
            with open(config_file) as f:
                yaml.safe_load(f)
            console.print(f"  [green]✓[/green] Config file is valid YAML: {config_file}")
        except yaml.YAMLError as e:
            console.print(f"  [red]✗[/red] Config file has invalid YAML: {e}")
            all_ok = False
    else:
        console.print(
            "  [green]✓[/green] No config file found — using defaults and environment variables"
        )

    # Summary
    console.print()
    if all_ok:
        console.print("[bold green]✓ Configuration is valid[/bold green]")
    else:
        console.print(
            "[bold red]✗ Configuration has issues that need to be addressed[/bold red]"
        )


# ──────────────────────────────────────────────
#  Review Command Group
# ──────────────────────────────────────────────

review_app = typer.Typer(
    name="review",
    help="Literature review and analysis workflows",
    rich_markup_mode="rich",
)
app.add_typer(review_app)


@review_app.command(name="literature")
def review_literature(
    project_id: str = typer.Argument(..., help="Project ID"),
    topic: str = typer.Option(
        "", "--topic", "-t", help="Topic description to scope the review"
    ),
    top_k: int = typer.Option(
        30, "--top-k", help="Number of relevant chunks to include in LLM context"
    ),
    evidence: int = typer.Option(
        5, "--evidence", help="Number of evidence spans per theme"
    ),
) -> None:
    """Run a full literature review for a project.

    Loads all sources and document chunks, performs vector search for relevant
    text, then uses AI to identify themes, research gaps, and trends.
    """
    storage = _get_storage()
    project = storage.get_project(project_id)

    if project is None:
        err_console.print(f"[red]Project '{project_id}' not found.[/red]")
        raise typer.Exit(code=1)

    # Check for sources
    sources = storage.list_sources(project_id)
    if not sources:
        err_console.print(
            "[yellow]No sources found in this project. "
            "Add sources with 'acad search' or 'acad ingest' first.[/yellow]"
        )
        raise typer.Exit(code=1)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task(
            f"[cyan]Analyzing {len(sources)} sources with vector search...",
            total=None,
        )

        try:
            from academic_assistant.review import LiteratureReviewSynthesizer

            synthesizer = LiteratureReviewSynthesizer(storage)
            lit_map = synthesizer.run(
                project_id=project_id,
                topic=topic,
                top_k_chunks=top_k,
                evidence_per_theme=evidence,
            )
        except ValueError as e:
            err_console.print(f"[red]{e}[/red]")
            raise typer.Exit(code=1)
        except Exception as e:
            err_console.print(f"[red]Literature review failed: {e}[/red]")
            raise typer.Exit(code=1)

    # Display results
    console.print(
        Panel(
            f"[bold green]✓[/bold green] Literature review complete\n"
            f"  [dim]Topic:[/dim] {lit_map.topic}\n"
            f"  [dim]Sources considered:[/dim] {lit_map.sources_considered}\n"
            f"  [dim]Themes identified:[/dim] {len(lit_map.themes)}\n"
            f"  [dim]Gaps identified:[/dim] {len(lit_map.gaps)}\n"
            f"  [dim]Trends identified:[/dim] {len(lit_map.key_trends)}\n",
            title="Literature Review",
            border_style="green",
        )
    )

    # Display themes
    if lit_map.themes:
        console.print("\n[bold]Key Themes[/bold]")
        for theme in lit_map.themes:
            if theme.salience >= 0.7:
                salience_color = "green"
            elif theme.salience >= 0.4:
                salience_color = "yellow"
            else:
                salience_color = "dim"
            console.print(
                f"  [bold]{theme.name}[/bold] "
                f"[{salience_color}]salience: {theme.salience:.2f}[/{salience_color}]"
            )
            console.print(f"    {theme.description}")
            console.print(
                f"    [dim]Evidence: {len(theme.evidence_spans)} spans from "
                f"{len(theme.supporting_sources)} sources[/dim]"
            )
            console.print()

    # Display gaps
    if lit_map.gaps:
        console.print("[bold]Research Gaps[/bold]")
        for gap in lit_map.gaps:
            console.print(f"  [bold]•[/bold] {gap.description}")
            if gap.proposed_direction:
                console.print(
                    f"    [dim]Proposed direction:[/dim] {gap.proposed_direction}"
                )
            console.print()

    # Display trends
    if lit_map.key_trends:
        console.print("[bold]Key Trends[/bold]")
        for trend in lit_map.key_trends:
            console.print(f"  [bold]•[/bold] {trend}")


@review_app.command(name="draft")
def review_draft(
    project_id: str = typer.Argument(..., help="Project ID"),
    document_id: str = typer.Option(
        "", "--document", "-d", help="Specific document ID to review"
    ),
    roles: str = typer.Option(
        "",
        "--roles", "-r",
        help="Comma-separated reviewer roles: supportive,methods,writing,devils_advocate,general",
    ),
) -> None:
    """Run a multi-perspective peer review simulation on a draft.

    Analyzes a document from multiple reviewer personas (supportive,
    methods, writing, devil's advocate) to provide structured feedback.
    """
    storage = _get_storage()
    project = storage.get_project(project_id)

    if project is None:
        err_console.print(f"[red]Project '{project_id}' not found.[/red]")
        raise typer.Exit(code=1)

    from academic_assistant.core.models import ReviewRole

    parsed_roles: Optional[list[ReviewRole]] = None
    if roles:
        role_map = {
            "supportive": ReviewRole.SUPPORTIVE,
            "methods": ReviewRole.METHODS,
            "writing": ReviewRole.WRITING,
            "devils_advocate": ReviewRole.DEVILS_ADVOCATE,
            "general": ReviewRole.GENERAL,
        }
        parsed_roles = []
        for r in roles.split(","):
            r_clean = r.strip()
            if r_clean in role_map:
                parsed_roles.append(role_map[r_clean])
            else:
                err_console.print(
                    f"[yellow]Unknown role '{r_clean}'. "
                    f"Valid: {', '.join(role_map.keys())}[/yellow]"
                )

    doc_id: Optional[str] = document_id if document_id else None

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task("[cyan]Running peer review simulation...", total=None)

        try:
            from academic_assistant.critique import PeerReviewSimulator

            simulator = PeerReviewSimulator(storage)
            peer_review = simulator.review_draft(
                project_id=project_id,
                document_id=doc_id,
                roles=parsed_roles,
            )
        except ValueError as e:
            err_console.print(f"[red]{e}[/red]")
            raise typer.Exit(code=1)
        except Exception as e:
            err_console.print(f"[red]Peer review failed: {e}[/red]")
            raise typer.Exit(code=1)

    if not peer_review.reviews:
        console.print("[yellow]No reviews were generated.[/yellow]")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[bold green]✓[/bold green] Peer review complete\n"
            f"  [dim]Document:[/dim] {peer_review.paper_title}\n"
            f"  [dim]Reviewers:[/dim] {len(peer_review.reviews)}\n",
            title="Peer Review",
            border_style="green",
        )
    )

    for report in peer_review.reviews:
        severity_color = {
            "supportive": "green",
            "methods": "blue",
            "writing": "cyan",
            "devils_advocate": "red",
            "general": "yellow",
        }.get(report.reviewer_role.value, "white")

        console.print(
            Panel(
                f"[bold]{report.reviewer_name}[/bold]\n\n"
                f"[bold]Strengths:[/bold]\n"
                + "\n".join(f"  • {s}" for s in report.strengths)
                + "\n\n[bold]Weaknesses:[/bold]\n"
                + "\n".join(f"  • {w}" for w in report.weaknesses)
                + ("\n\n[bold]Blocking Concerns:[/bold]\n"
                   + "\n".join(f"  [red]• {c}[/red]" for c in report.blocking_concerns)
                   if report.blocking_concerns else "")
                + "\n\n[bold]Overall:[/bold]\n"
                + f"  {report.overall_assessment}",
                title=f"Review: {report.reviewer_name}",
                border_style=severity_color,
            )
        )

        if report.detailed_comments:
            console.print(f"  [dim]Detailed comments: {len(report.detailed_comments)}[/dim]")
        if report.revision_priorities:
            console.print("  [bold]Revision Priorities:[/bold]")
            for i, priority in enumerate(report.revision_priorities, 1):
                console.print(f"    {i}. {priority}")
        console.print()


# ──────────────────────────────────────────────
#  Questions Command Group
# ──────────────────────────────────────────────

questions_app = typer.Typer(
    name="questions",
    help="Research question generation workflows",
    rich_markup_mode="rich",
)
app.add_typer(questions_app)


@questions_app.command(name="suggest")
def questions_suggest(
    project_id: str = typer.Argument(..., help="Project ID"),
    num: int = typer.Option(5, "--num", "-n", help="Number of questions to generate"),
) -> None:
    """Generate research questions from the project's literature review."""
    storage = _get_storage()
    project = storage.get_project(project_id)

    if project is None:
        err_console.print(f"[red]Project '{project_id}' not found.[/red]")
        raise typer.Exit(code=1)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task("[cyan]Generating research questions...", total=None)

        try:
            from academic_assistant.review import ResearchQuestionGenerator

            generator = ResearchQuestionGenerator(storage)
            question_set = generator.suggest(
                project_id=project_id,
                num_questions=num,
            )
        except ValueError as e:
            err_console.print(f"[red]{e}[/red]")
            raise typer.Exit(code=1)
        except Exception as e:
            err_console.print(f"[red]Question generation failed: {e}[/red]")
            raise typer.Exit(code=1)

    summary = "[bold green]✓[/bold green] Generated "
    summary += f"{len(question_set.questions)} research questions\n"
    console.print(
        Panel(
            summary + f"  [dim]Topic:[/dim] {question_set.topic or 'N/A'}",
            title="Research Questions",
            border_style="green",
        )
    )

    for i, q in enumerate(question_set.questions, 1):
        feasibility_color = {
            "high": "green",
            "medium": "yellow",
            "low": "red",
            "unverified": "dim",
        }.get(q.feasibility.value, "dim")

        console.print(f"\n[bold]Q{i}:[/bold] {q.question}")
        console.print(f"  [dim]Rationale:[/dim] {q.rationale}")
        console.print(
            f"  [dim]Feasibility:[/dim] "
            f"[{feasibility_color}]{q.feasibility.value}[/{feasibility_color}]"
        )
        if q.novelty_assessment:
            console.print(f"  [dim]Novelty:[/dim] {q.novelty_assessment}")
        if q.hypothesis:
            console.print(f"  [dim]Hypothesis:[/dim] {q.hypothesis}")
        if q.methodology_suggestions:
            console.print("  [dim]Methodologies:[/dim]")
            for m in q.methodology_suggestions:
                console.print(f"    • {m}")
        if q.supporting_literature:
            console.print(
                f"  [dim]Supporting sources:[/dim] "
                f"{len(q.supporting_literature)} references"
            )


# ──────────────────────────────────────────────
#  Outline Command Group
# ──────────────────────────────────────────────

outline_app = typer.Typer(
    name="outline",
    help="Paper outline generation workflows",
    rich_markup_mode="rich",
)
app.add_typer(outline_app)


@outline_app.command(name="generate")
def outline_generate(
    project_id: str = typer.Argument(..., help="Project ID"),
    target_journal: str = typer.Option(
        "", "--journal", "-j", help="Target journal name for formatting guidance"
    ),
) -> None:
    """Generate a paper outline from the project's literature review.

    Uses the literature map and research questions to create a structured
    paper outline with sections, evidence needs, and word count estimates.
    """
    storage = _get_storage()
    project = storage.get_project(project_id)

    if project is None:
        err_console.print(f"[red]Project '{project_id}' not found.[/red]")
        raise typer.Exit(code=1)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task(
            "[cyan]Generating paper outline from literature review...", total=None
        )

        try:
            from academic_assistant.writing import OutlineGenerator

            generator = OutlineGenerator(storage)
            paper_outline = generator.generate(
                project_id=project_id,
                target_journal=target_journal,
            )
        except ValueError as e:
            err_console.print(f"[red]{e}[/red]")
            raise typer.Exit(code=1)
        except Exception as e:
            err_console.print(f"[red]Outline generation failed: {e}[/red]")
            raise typer.Exit(code=1)

    # Display outline
    total_words = (
        f"{paper_outline.total_estimated_words:,}"
        if paper_outline.total_estimated_words
        else "N/A"
    )
    console.print(
        Panel(
            f"[bold green]✓[/bold green] Outline generated\n"
            f"  [dim]Title:[/dim] {paper_outline.title}\n"
            f"  [dim]Sections:[/dim] {len(paper_outline.sections)}\n"
            f"  [dim]Estimated total words:[/dim] {total_words}\n"
            f"  [dim]Target journal:[/dim] {paper_outline.target_journal or 'Not specified'}\n",
            title="Paper Outline",
            border_style="green",
        )
    )

    # Display sections recursively
    def _display_sections(sections: list[Section], indent: int = 0) -> None:
        prefix = "  " * indent
        for section in sections:
            wc = section.estimated_word_count
            wc_str = f" ({wc} words)" if wc else ""
            spacer = "  " if indent > 0 else ""
            console.print(f"{prefix}[bold]{spacer}{section.title}[/bold]{wc_str}")
            if section.goal:
                console.print(f"{prefix}  [dim]Goal:[/dim] {section.goal}")
            if section.evidence_needed:
                console.print(f"{prefix}  [dim]Evidence needed:[/dim]")
                for ev in section.evidence_needed:
                    console.print(f"{prefix}    • {ev}")
            if section.subsections:
                _display_sections(section.subsections, indent + 1)

    console.print()
    _display_sections(paper_outline.sections)

    if paper_outline.abstract_goal:
        console.print()
        console.print(f"[dim]Abstract goal:[/dim] {paper_outline.abstract_goal}")


# ──────────────────────────────────────────────
#  Style Command Group
# ──────────────────────────────────────────────

style_app = typer.Typer(
    name="style",
    help="Writing style analysis and profiling workflows",
    rich_markup_mode="rich",
)
app.add_typer(style_app)


@style_app.command(name="learn")
def style_learn(
    project_id: str = typer.Argument(..., help="Project ID"),
) -> None:
    """Learn writing style from documents in a project.

    Analyzes uploaded papers to build a writing style profile including
    sentence length, vocabulary richness, hedging patterns, citation density,
    and qualitative voice analysis.
    """
    storage = _get_storage()
    project = storage.get_project(project_id)

    if project is None:
        err_console.print(f"[red]Project '{project_id}' not found.[/red]")
        raise typer.Exit(code=1)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task("[cyan]Analyzing writing style from documents...", total=None)

        doc_count = len(storage.list_documents(project_id))

        try:
            from academic_assistant.writing import StyleLearner

            learner = StyleLearner(storage)
            profile = learner.learn(project_id=project_id)
        except ValueError as e:
            err_console.print(f"[red]{e}[/red]")
            raise typer.Exit(code=1)
        except Exception as e:
            err_console.print(f"[red]Style learning failed: {e}[/red]")
            raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[bold green]✓[/bold green] Style profile learned\n"
            f"  [dim]Documents analyzed:[/dim] {doc_count}\n",
            title="Style Profile",
            border_style="green",
        )
    )

    if profile.average_sentence_length is not None:
        console.print("\n[bold]Quantitative Metrics[/bold]")
        avg = profile.average_sentence_length
        console.print(f"  [dim]Average sentence length:[/dim] {avg:.1f} words")
        if profile.sentence_length_std:
            console.print(
                f"  [dim]Sentence length std dev:[/dim] {profile.sentence_length_std:.1f}"
            )
        if profile.vocabulary_richness:
            console.print(
                f"  [dim]Vocabulary richness (TTR):[/dim] {profile.vocabulary_richness:.3f}"
            )
        if profile.hedging_frequency:
            console.print(
                f"  [dim]Hedging frequency:[/dim] {profile.hedging_frequency:.4f}"
            )
        if profile.citation_density:
            console.print(
                f"  [dim]Citation density:[/dim] {profile.citation_density:.2f} per sentence"
            )

    if profile.preferred_section_patterns:
        console.print("\n[bold]Section Patterns[/bold]")
        for pattern in profile.preferred_section_patterns:
            console.print(f"  • {pattern}")

    if profile.transition_patterns:
        console.print("\n[bold]Transition Patterns[/bold]")
        for pattern in profile.transition_patterns[:5]:
            console.print(f"  • {pattern}")

    if profile.voice_notes:
        console.print("\n[bold]Voice Analysis[/bold]")
        console.print(f"  {profile.voice_notes}")

    if profile.sample_sentences:
        console.print("\n[bold]Sample Sentences[/bold]")
        for i, sentence in enumerate(profile.sample_sentences[:5], 1):
            console.print(f"  {i}. \"{sentence}\"")


# ──────────────────────────────────────────────
#  Validate Command Group
# ──────────────────────────────────────────────

validate_app = typer.Typer(
    name="validate",
    help="Citation and claim validation workflows",
    rich_markup_mode="rich",
)
app.add_typer(validate_app)


@validate_app.command(name="citations")
def validate_citations(
    project_id: str = typer.Argument(..., help="Project ID"),
    document_id: str = typer.Option(
        "", "--document", "-d", help="Specific document ID to check"
    ),
) -> None:
    """Check citations in a document against project sources.

    Extracts citation markers and verifies they resolve to known sources
    in the project. Reports missing and unresolved citations.
    """
    storage = _get_storage()
    project = storage.get_project(project_id)

    if project is None:
        err_console.print(f"[red]Project '{project_id}' not found.[/red]")
        raise typer.Exit(code=1)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task("[cyan]Checking citations...", total=None)

        try:
            from academic_assistant.critique import CitationValidator

            validator = CitationValidator(storage)
            doc_id: Optional[str] = document_id if document_id else None
            report = validator.check_citations(
                project_id=project_id,
                document_id=doc_id,
            )
        except ValueError as e:
            err_console.print(f"[red]{e}[/red]")
            raise typer.Exit(code=1)
        except Exception as e:
            err_console.print(f"[red]Citation validation failed: {e}[/red]")
            raise typer.Exit(code=1)

    total = len(report.citations_checked)
    resolved = sum(1 for c in report.citations_checked if c.resolved)
    missing = len(report.missing_citations)

    console.print(
        Panel(
            f"[bold green]✓[/bold green] Citation check complete\n"
            f"  [dim]Citations found:[/dim] {total}\n"
            f"  [dim]Resolved:[/dim] [green]{resolved}[/green]\n"
            f"  [dim]Missing:[/dim] [red]{missing}[/red]"
            + (f"\n  [dim]Unresolved:[/dim] [yellow]{len(report.unresolved_citation_keys)}[/yellow]"
               if report.unresolved_citation_keys else ""),
            title="Citation Validation",
            border_style="green",
        )
    )

    if report.citations_checked:
        table = Table(title="Citation Details")
        table.add_column("Citation", style="cyan")
        table.add_column("Resolved", width=10)
        table.add_column("DOI", width=30)
        table.add_column("Confidence")

        for c in report.citations_checked:
            status = "[green]✓[/green]" if c.resolved else "[red]✗[/red]"
            doi = c.doi or "-"
            conf_color = "green" if c.confidence.value == "high" else "yellow"
            table.add_row(
                c.citation_key[:40],
                status,
                doi[:30],
                f"[{conf_color}]{c.confidence.value}[/{conf_color}]",
            )
        console.print(table)

    if report.missing_citations:
        console.print("\n[bold][red]Missing Citations[/red][/bold]")
        for key in report.missing_citations:
            console.print(f"  [red]•[/red] {key}")

    if report.unresolved_citation_keys:
        console.print("\n[bold][yellow]Unresolved Citations[/yellow][/bold]")
        for key in report.unresolved_citation_keys[:10]:
            console.print(f"  [yellow]•[/yellow] {key[:60]}")


# ──────────────────────────────────────────────
#  Export Command Group
# ──────────────────────────────────────────────

export_app = typer.Typer(
    name="export",
    help="Document export workflows (LaTeX, PDF)",
    rich_markup_mode="rich",
)
app.add_typer(export_app)


@export_app.command(name="latex")
def export_latex(
    project_id: str = typer.Argument(..., help="Project ID"),
    output_dir: str = typer.Option(
        "", "--output", "-o", help="Output directory for the LaTeX project"
    ),
    author: str = typer.Option(
        "Author", "--author", "-a", help="Author name for title page"
    ),
    style: str = typer.Option(
        "apa", "--style", "-s", help="Citation style: apa, chicago, mla, ieee, vancouver"
    ),
    paper: str = typer.Option(
        "letter", "--paper", help="Paper size: letter or a4"
    ),
    font: int = typer.Option(
        12, "--font-size", help="Base font size (10, 11, or 12)"
    ),
) -> None:
    """Generate a LaTeX project from a project's outline and sources.

    Creates a complete LaTeX project directory with:
    - main.tex with sections, abstract, and formatting
    - references.bib with formatted bibliography entries
    - Makefile for easy compilation
    """
    from academic_assistant.core.models import CitationStyle

    storage = _get_storage()
    project = storage.get_project(project_id)

    if project is None:
        err_console.print(f"[red]Project '{project_id}' not found.[/red]")
        raise typer.Exit(code=1)

    # Validate style
    style_map = {
        "apa": CitationStyle.APA,
        "chicago": CitationStyle.CHICAGO,
        "mla": CitationStyle.MLA,
        "ieee": CitationStyle.IEEE,
        "vancouver": CitationStyle.VANCOUVER,
    }
    citation_style = style_map.get(style.lower())
    if citation_style is None:
        err_console.print(
            f"[red]Unknown style '{style}'. "
            f"Choose from: {', '.join(style_map.keys())}[/red]"
        )
        raise typer.Exit(code=1)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task("[cyan]Generating LaTeX project...", total=None)

        try:
            from academic_assistant.export import LatexExporter

            exporter = LatexExporter(storage)
            out_path = exporter.generate(
                project_id=project_id,
                output_dir=output_dir if output_dir else None,
                author_name=author,
                citation_style=citation_style,
                paper_size=paper,
                font_size=font,
            )
        except ValueError as e:
            err_console.print(f"[red]{e}[/red]")
            raise typer.Exit(code=1)
        except Exception as e:
            err_console.print(f"[red]LaTeX export failed: {e}[/red]")
            raise typer.Exit(code=1)

    # Count files generated
    files = list(out_path.glob("*"))
    tex_size = sum(f.stat().st_size for f in files if f.suffix == ".tex")
    bib_sources = len(storage.list_sources(project_id))

    console.print(
        Panel(
            f"[bold green]✓[/bold green] LaTeX project generated\n"
            f"  [dim]Output:[/dim] {out_path}\n"
            f"  [dim]Files:[/dim] {len(files)} generated\n"
            f"  [dim]Bib sources:[/dim] {bib_sources}\n"
            f"  [dim]Citation style:[/dim] {style}\n"
            f"  [dim]TeX size:[/dim] {tex_size:,} bytes\n",
            title="LaTeX Export",
            border_style="green",
        )
    )

    console.print("\n[dim]Files created:[/dim]")
    for f in sorted(files):
        size = f.stat().st_size
        console.print(f"  [cyan]{f.name}[/cyan] ({size:,} bytes)")

    console.print(
        f"\nTo compile: [bold]cd {out_path} && make[/bold]"
    )


@export_app.command(name="pdf")
def export_pdf(
    project_id: str = typer.Argument(..., help="Project ID"),
    output_dir: str = typer.Option(
        "", "--output", "-o", help="Output directory for the LaTeX project"
    ),
    author: str = typer.Option(
        "Author", "--author", "-a", help="Author name for title page"
    ),
    style: str = typer.Option(
        "apa", "--style", "-s", help="Citation style: apa, chicago, mla, ieee, vancouver"
    ),
    paper: str = typer.Option(
        "letter", "--paper", help="Paper size: letter or a4"
    ),
    open: bool = typer.Option(
        False, "--open", help="Open the PDF after compilation"
    ),
) -> None:
    """Generate LaTeX and compile to PDF.

    Creates a LaTeX project from the outline and sources, then compiles
    it to PDF using latexmk. Requires LaTeX to be installed.
    """
    from academic_assistant.core.models import CitationStyle

    storage = _get_storage()
    project = storage.get_project(project_id)

    if project is None:
        err_console.print(f"[red]Project '{project_id}' not found.[/red]")
        raise typer.Exit(code=1)

    # Validate style
    style_map = {
        "apa": CitationStyle.APA,
        "chicago": CitationStyle.CHICAGO,
        "mla": CitationStyle.MLA,
        "ieee": CitationStyle.IEEE,
        "vancouver": CitationStyle.VANCOUVER,
    }
    citation_style = style_map.get(style.lower())
    if citation_style is None:
        err_console.print(
            f"[red]Unknown style '{style}'. "
            f"Choose from: {', '.join(style_map.keys())}[/red]"
        )
        raise typer.Exit(code=1)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        gen_task = progress.add_task("[cyan]Generating LaTeX project...", total=None)

        try:
            from academic_assistant.export import LatexExporter, PdfCompiler

            exporter = LatexExporter(storage)
            out_path = exporter.generate(
                project_id=project_id,
                output_dir=output_dir if output_dir else None,
                author_name=author,
                citation_style=citation_style,
                paper_size=paper,
            )
            progress.remove_task(gen_task)

            compile_task = progress.add_task(
                "[cyan]Compiling to PDF (this may take a moment)...", total=None
            )

            compiler = PdfCompiler()
            result = compiler.compile(
                project_dir=out_path,
                file_name="main.tex",
                open_pdf=open,
            )
            progress.remove_task(compile_task)
        except ValueError as e:
            err_console.print(f"[red]{e}[/red]")
            raise typer.Exit(code=1)
        except Exception as e:
            err_console.print(f"[red]PDF export failed: {e}[/red]")
            raise typer.Exit(code=1)

    if result["success"]:
        pdf_size = ""
        if result.get("pdf_path"):
            pdf_file = Path(result["pdf_path"])
            pdf_size = f" ({pdf_file.stat().st_size / 1024:.1f} KB)"

        console.print(
            Panel(
                f"[bold green]✓[/bold green] PDF generated successfully\n"
                f"  [dim]PDF:[/dim] {result['pdf_path']}{pdf_size}\n"
                f"  [dim]Output dir:[/dim] {out_path}",
                title="PDF Export",
                border_style="green",
            )
        )
    else:
        # Show compilation errors
        err_count = len(result.get("errors", []))
        warn_count = len(result.get("warnings", []))

        console.print(
            Panel(
                f"[red]✗[/red] PDF compilation failed\n"
                f"  [dim]Errors:[/dim] [red]{err_count}[/red]\n"
                f"  [dim]Warnings:[/dim] [yellow]{warn_count}[/yellow]\n"
                f"\n[yellow]Tips:[/yellow]\n"
                f"  1. Install LaTeX: [bold]brew install --cask mactex[/bold] (macOS)\n"
                f"  2. Compile manually: [bold]cd {out_path} && make[/bold]\n"
                f"  3. Check the LaTeX log for details\n",
                title="Compilation Failed",
                border_style="red",
            )
        )

        if result.get("errors"):
            console.print("\n[bold][red]Top Errors:[/red][/bold]")
            for err in result["errors"][:5]:
                console.print(f"  [red]•[/red] {err}")


@export_app.command(name="check")
def export_check() -> None:
    """Check if LaTeX compiler is available on the system."""
    from academic_assistant.export import PdfCompiler

    compiler = PdfCompiler()
    status = compiler.check_compiler()

    if status["available"]:
        console.print(
            Panel(
                f"[green]✓[/green] LaTeX compiler found\n"
                f"  [dim]Path:[/dim] {status['path']}\n"
                f"  [dim]Version:[/dim] {status['version']}\n",
                title="Compiler Check",
                border_style="green",
            )
        )
    else:
        console.print(
            Panel(
                "[red]✗[/red] LaTeX compiler not found\n\n"
                "To install LaTeX:\n"
                "  • [bold]macOS:[/bold] brew install --cask mactex\n"
                "  • [bold]Ubuntu/Debian:[/bold] sudo apt install texlive-latex-extra\n"
                "  • [bold]Windows:[/bold] Install MiKTeX from miktex.org\n"
                "\nThe LaTeX project can still be generated without a compiler.\n"
                "Use [bold]acad export latex[/bold] to generate the project.\n",
                title="Compiler Not Found",
                border_style="yellow",
            )
        )


if __name__ == "__main__":
    app()
