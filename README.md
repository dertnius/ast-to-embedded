# doc-enricher

**Parse documents into semantic chunks via the pandoc AST, embed them for similarity search, and inject the right context into any LLM — including GitHub Copilot via MCP.**

---

## Why this exists

You have an `architect.md` (or any spec, flow, or design doc).  You want your LLM / Copilot to *know* what is in it — not just at chat-start, but at the right moment, scoped to the right section.

Dumping the whole file into every prompt wastes context window and reduces answer quality.  This tool does something smarter:

```
architect.md
    │
    ▼  pandoc → JSON AST
    │
    ▼  walk Header nodes → semantic chunks
    │     { title: "Token Refresh", level: 3,
    │       ancestors: ["Architecture", "Auth"],
    │       content: "Tokens expire after 15 minutes…" }
    │
    ▼  embed (local or OpenAI)
    │
    ▼  vector store  (target_dir/store/)
    │
    ▼  at query time: cosine search → top-k chunks → LLM prompt
```

### Why the AST instead of raw text?

| Raw text | Pandoc AST |
|---|---|
| Flat blob | Navigable tree |
| Naive chunking (splits mid-concept) | Semantic chunking (one heading = one chunk) |
| No hierarchy | Ancestors tracked (`Architecture > Auth > Token Refresh`) |
| Everything or nothing | Send only relevant sections |

---

## Quick start (Windows + Conda)

### 1. Install pandoc

```powershell
winget install --id JohnMacFarlane.Pandoc
# or: choco install pandoc
```

Verify: `pandoc --version`

### 2. Create conda environment

```powershell
conda env create -f environment.yml
conda activate doc-enricher
```

### 3. Install the package

```powershell
pip install -e ".[local]"
# For OpenAI backend: pip install -e ".[openai]"
```

### 4. Index your documents

```powershell
doc-enricher index ./docs ./out
```

`./docs` is scanned recursively for `.md`, `.docx`, `.rst`, `.html`, `.org`, `.tex`, `.txt`.  
`./out` receives the vector store, chunk JSON files, and a manifest.

### 5. Query

```powershell
# Semantic search — returns top-5 JSON results
doc-enricher query ./out "how does authentication work?"

# Get a ready-to-paste LLM context block
doc-enricher context ./out "token refresh flow" --top-k 3
```

---

## Target directory layout

```
out/
├── manifest.json          # which source files were indexed + SHA-256
├── store/
│   ├── index.json         # chunk metadata (title, content, ancestors, …)
│   └── vectors.npy        # numpy float32 array, shape (N × embedding_dim)
└── chunks/
    └── architect.chunks.json   # human-readable chunk list per document
```

---

## Architecture

```
src/doc_enricher/
├── parser.py     # pandoc subprocess → AST walk → DocumentChunk list
├── embedder.py   # chunks → vectors (local or OpenAI) + VectorStore
├── pipeline.py   # source_dir → target_dir orchestrator (incremental)
├── mcp_server.py # MCP stdio server (JSON-RPC 2.0)
└── cli.py        # argparse CLI entry point
```

### `parser.py`

Runs `pandoc <file> --to json` and walks the resulting AST tree.  Every `Header` node becomes a chunk boundary.  Body blocks (paragraphs, code blocks, tables, lists) are re-rendered to markdown via a second `pandoc --from json --to markdown` call so the content is human-readable.  The heading ancestry is tracked so you know a chunk belongs to `Architecture > Auth`.

### `embedder.py`

Two backends:

- **`local`** — `sentence-transformers/all-MiniLM-L6-v2`, runs offline, no API key.  Embeddings are ~384-dim.
- **`openai`** — `text-embedding-3-small` (or any model you choose), 1536-dim.  Set `OPENAI_API_KEY`.

Each chunk is embedded as `"<full_path>\n\n<content>"` so the model sees the section hierarchy as part of the text.

`VectorStore` persists embeddings as a numpy `.npy` file + a JSON metadata index.  Similarity search is in-process cosine distance — fast enough for tens of thousands of chunks without a database.

### `pipeline.py`

Orchestrates the end-to-end flow.  Maintains a `manifest.json` with SHA-256 hashes so only changed files are re-processed on subsequent runs.

### `mcp_server.py`

JSON-RPC 2.0 over stdio.  Three tools:

| Tool | What it does |
|---|---|
| `index_documents` | Run the full pipeline |
| `query_documents` | Semantic search, returns JSON |
| `get_context` | Returns a formatted context block for direct prompt injection |

---

## VS Code + GitHub Copilot (MCP)

### 1. Edit `.vscode/mcp.json`

```json
{
  "servers": {
    "doc-enricher": {
      "type": "stdio",
      "command": "C:/Users/YOU/miniconda3/envs/doc-enricher/python.exe",
      "args": ["-m", "doc_enricher.mcp_server"],
      "cwd": "${workspaceFolder}",
      "env": {
        "DOC_ENRICHER_BACKEND": "local"
      }
    }
  }
}
```

Replace the Python path with your actual conda env path.  
Find it with: `conda activate doc-enricher && where python`

### 2. Verify in VS Code

Open Command Palette → **MCP: List Servers** → `doc-enricher` should appear.

### 3. Use in Copilot Chat

```
@copilot use the index_documents tool to index C:/projects/myrepo/docs into C:/projects/myrepo/out

@copilot use get_context to find relevant context for "token refresh" from C:/projects/myrepo/out
```

---

## CLI reference

```
doc-enricher index   <source_dir> <target_dir> [--backend local|openai] [--force]
doc-enricher query   <target_dir> <question>   [--top-k 5] [--backend local|openai]
doc-enricher context <target_dir> <question>   [--top-k 3] [--backend local|openai]
doc-enricher mcp                               (start MCP stdio server)
```

Global option: `--log-level DEBUG|INFO|WARNING|ERROR`

---

## Using as a Python library

```python
from doc_enricher import parse_document, run, query

# 1. Parse one file into chunks
chunks = parse_document("docs/architect.md")
for c in chunks:
    print(c.full_path, "→", c.char_count, "chars")

# 2. Index a whole folder
stats = run("./docs", "./out", backend="local")
print(stats)  # {"processed": 4, "skipped": 0, "failed": 0, ...}

# 3. Retrieve relevant chunks
results = query("./out", "how does auth work?", top_k=3)
for r in results:
    print(r["full_path"], r["score"])
    print(r["content"])
```

---

## Supported input formats

Anything pandoc can read: `.md`, `.markdown`, `.docx`, `.rst`, `.html`, `.htm`, `.org`, `.tex`, `.txt`

---

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `DOC_ENRICHER_BACKEND` | `local` | `local` or `openai` |
| `OPENAI_API_KEY` | — | Required when backend=openai |
| `DOC_ENRICHER_LOG_LEVEL` | `WARNING` | Logging verbosity |

---

## Running tests

```powershell
conda activate doc-enricher
pytest tests/ -v
```

Tests require pandoc on PATH.  They use only the local embedding backend so no API key is needed.

---

## License

MIT
