# Academic Research Assistant

An AI-powered copilot for academic research and writing. Supports the entire scholarly paper lifecycle — from literature search and ingestion to critique, validation, and LaTeX/PDF export.

## Features

| Feature | Description | Status |
|---------|-------------|--------|
| **Literature Review** | Systematic source search, synthesis, and gap analysis | ✅ |
| **Research Support** | Research question & hypothesis generation from literature | ✅ |
| **Writing & Structuring** | Paper outlines with sections, evidence mapping, word counts | ✅ |
| **Style Profiling** | Learn writing style from past papers (sentence length, hedging, citation density) | ✅ |
| **Peer Review Simulation** | Multi-perspective AI review (supportive, methods, writing, devil's advocate) | ✅ |
| **Citation & Claim Validation** | Verify citations resolve to sources; validate claims against evidence | ✅ |
| **Reference Formatting** | APA 7th, Chicago 17th, MLA 9th, IEEE, Vancouver | ✅ |
| **LaTeX / PDF Export** | Full LaTeX project generation with BibTeX bibliography, PDF compilation | ✅ |

## Quick Start

```bash
# Install
pip install academic-assistant

# Check system health
acad doctor

# Create a new research project
acad init "My Paper" --description "A study on..." --journal "Nature"

# List projects
acad list

# Show project info
acad info <project_id>

# View configuration
acad config

# Validate configuration
acad validate-config
```

## Commands Reference

### Project Management

| Command | Description |
|---------|-------------|
| `acad init <name>` | Create a new research project. Options: `--description`, `--journal` |
| `acad list` | List all projects (name, ID, sources, documents, last updated) |
| `acad info <project_id>` | Show detailed project information |
| `acad delete <project_id>` | Delete a project (with confirmation). Options: `--force` |

### Document Ingestion

| Command | Description |
|---------|-------------|
| `acad ingest <project_id> <file_path>` | Ingest a document into a project. Supports PDF, LaTeX (.tex), DOCX, BibTeX (.bib). Options: `--no-embed` (skip embedding generation) |

### Literature Search

| Command | Description |
|---------|-------------|
| `acad search <query>` | Search academic sources (OpenAlex, Crossref, Semantic Scholar). Options: `--source`, `--limit`, `--project` (save results to project) |

### Literature Review

| Command | Description |
|---------|-------------|
| `acad review literature <project_id>` | Run full literature review — identifies themes, gaps, and trends from ingested sources. Options: `--topic`, `--top-k`, `--evidence` |
| `acad review draft <project_id>` | Multi-perspective peer review simulation. Options: `--document`, `--roles` (supportive, methods, writing, devils_advocate, general) |
| `acad questions suggest <project_id>` | Generate research questions from literature review. Options: `--num` |

### Writing

| Command | Description |
|---------|-------------|
| `acad outline generate <project_id>` | Generate paper outline with sections, evidence needs, and word counts. Options: `--journal` |
| `acad style learn <project_id>` | Learn writing style from project documents (statistics + voice analysis) |

### Validation

| Command | Description |
|---------|-------------|
| `acad validate citations <project_id>` | Check document citations against project sources. Options: `--document` |

### Export

| Command | Description |
|---------|-------------|
| `acad export latex <project_id>` | Generate a complete LaTeX project (main.tex + references.bib). Options: `--output`, `--author`, `--style` (apa/chicago/mla/ieee/vancouver), `--paper`, `--font-size` |
| `acad export pdf <project_id>` | Generate LaTeX and compile to PDF. Options: `--output`, `--author`, `--style`, `--paper`, `--open` |
| `acad export references <project_id>` | Format project sources as bibliography. Options: `--style` |
| `acad export check` | Check if LaTeX compiler is available on the system |

### System

| Command | Description |
|---------|-------------|
| `acad config` | Display current configuration |
| `acad status` | Show system status (storage, projects, LLM) |
| `acad doctor` | Run full system diagnostics (storage, API keys, LaTeX, config) |
| `acad validate-config` | Validate configuration file and environment settings |

## Example Workflows

### 1. Full Research Pipeline

```bash
# 1. Create project
acad init "Transformer Efficiency" --journal "NeurIPS"

# 2. Search for literature and save to project
acad search "efficient transformer architectures" --source openalex --limit 20 --project <project_id>

# 3. Ingest reference PDFs and BibTeX
acad ingest <project_id> paper.pdf
acad ingest <project_id> references.bib

# 4. Run literature review
acad review literature <project_id> --topic "efficient attention mechanisms"

# 5. Generate research questions
acad questions suggest <project_id> --num 5

# 6. Generate paper outline
acad outline generate <project_id> --journal "NeurIPS"

# 7. Learn style from your previous papers
acad style learn <project_id>

# 8. Peer review simulation
acad review draft <project_id> --roles "supportive,methods,devils_advocate"

# 9. Validate citations
acad validate citations <project_id>

# 10. Export LaTeX
acad export latex <project_id> --style ieee --author "Your Name"

# 11. Compile to PDF
acad export pdf <project_id>
```

### 2. Quick Literature Exploration

```bash
# Search multiple sources
acad search "climate change adaptation" --source crossref --limit 30
acad search "climate adaptation" --source semantic_scholar --limit 15

# Create project and save results
acad init "Climate Adaptation Review"
acad search "climate adaptation strategies" --source openalex --project <project_id>
acad ingest <project_id> relevant_paper.pdf
acad review literature <project_id>
```

### 3. Paper Revision Workflow

```bash
# Ingest your manuscript
acad ingest <project_id> manuscript.docx

# Get multi-perspective feedback
acad review draft <project_id> --roles "writing,methods,devils_advocate"

# Check citations
acad validate citations <project_id>

# Export for submission
acad export latex <project_id> --style apa --author "Your Name"
```

## Configuration

### Priority Chain
1. CLI flags
2. Environment variables (prefix: `ACAD_`)
3. `~/.academic_assistant/config.yaml`
4. Default values

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `ACAD_STORAGE_PATH` | Storage directory | `~/.academic_assistant` |
| `ACAD_LLM_PROVIDER` | LLM provider | `openai` |
| `ACAD_LLM_MODEL` | LLM model | `gpt-4o` |
| `ACAD_LLM_API_KEY` | API key | `OPENAI_API_KEY` fallback |
| `ACAD_LLM_TEMPERATURE` | Generation temperature | `0.3` |
| `ACAD_LLM_MAX_TOKENS` | Max tokens per response | `4096` |
| `ACAD_CHUNK_SIZE` | Text chunk size for retrieval | `1000` |
| `ACAD_CHUNK_OVERLAP` | Chunk overlap | `200` |
| `ACAD_EMBEDDING_MODEL` | Embedding model | `text-embedding-3-small` |
| `ACAD_LOG_DIR` | Log output directory | (none) |
| `ACAD_JSON_LOGGING` | Enable JSON log format | `false` |
| `ACAD_ENABLE_TRACING` | Enable debug tracing | `false` |
| `ACAD_EXPORT_DIR` | Export output directory | `~/.academic_assistant/exports` |
| `ACAD_LATEX_COMPILER` | LaTeX compiler path | `latexmk` |

### Example config.yaml

```yaml
# ~/.academic_assistant/config.yaml
llm_provider: openai
llm_model: gpt-4o
llm_temperature: 0.2
llm_max_tokens: 8192
chunk_size: 1500
chunk_overlap: 300
verbose: true
json_logging: true
model_routes: '{"simple":"gpt-4o-mini","medium":"gpt-4o","complex":"gpt-4o"}'
```

## Development

### Setup

```bash
# Clone the repository
git clone <repo-url>
cd AcademicresearchAgentGit

# Install with dev dependencies
uv sync --group dev

# Activate environment
source .venv/bin/activate
```

### Testing

```bash
# Run all tests
uv run python -m pytest academic_assistant/tests/ -v

# Run specific test file
uv run python -m pytest academic_assistant/tests/test_export_references.py -v

# Run with coverage
uv run python -m pytest academic_assistant/tests/ -v --cov=academic_assistant
```

### Type Checking & Linting

```bash
# Type check
uv run mypy academic_assistant --ignore-missing-imports

# Lint
uv run ruff check academic_assistant

# Auto-fix
uv run ruff check academic_assistant --fix
```

## Architecture

```
academic_assistant/
├── app/cli/main.py       # Typer CLI (16+ commands across 8 groups)
├── core/
│   ├── models.py         # 30+ Pydantic models
│   ├── config.py         # pydantic-settings config system
│   ├── storage.py        # SQLAlchemy 2.0 SQLite storage
│   ├── llm.py            # LiteLLM + Instructor abstraction
│   └── middleware.py     # Logging, tracing, model routing
├── ingest/               # Document parsing
├── sources/              # Source API connectors (OpenAlex, Crossref, Semantic Scholar)
├── retrieval/            # Text chunking + vector search
├── review/               # Literature synthesis + question generation
├── writing/              # Outline generation + style profiling
├── critique/             # Peer review + citation/claim validation
└── export/               # LaTeX generation + PDF compilation + reference formatting
```

## License

MIT
