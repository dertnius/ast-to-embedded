"""
mcp_server.py — Model Context Protocol server

What this does:
  Exposes the doc-enricher pipeline as an MCP server so that any MCP-
  compatible host (VS Code + GitHub Copilot, Claude Desktop, Cursor, …)
  can call it as a tool.

  Three tools are registered:

  1. index_documents(source_dir, target_dir, backend?, force?)
     → Run the full pipeline: parse + embed all docs in source_dir,
       write enriched output to target_dir.

  2. query_documents(target_dir, question, top_k?, backend?)
     → Semantic search over an already-indexed target_dir.
       Returns the top-k relevant chunks as structured JSON.

  3. get_context(target_dir, question, top_k?, backend?)
     → Same as query but returns a single formatted string ready to be
       injected directly into an LLM system prompt.

Running the server
------------------
  # stdio transport (default, works with VS Code MCP)
  python -m doc_enricher.mcp_server

  # Or via the CLI entry point:
  doc-enricher-mcp

Configuration via environment variables
----------------------------------------
  DOC_ENRICHER_BACKEND   = local | openai   (default: local)
  OPENAI_API_KEY         = sk-…             (required if backend=openai)
  DOC_ENRICHER_LOG_LEVEL = DEBUG | INFO | WARNING (default: WARNING)
"""

from __future__ import annotations

import json
import logging
import os
import sys

from .pipeline import query, run

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=getattr(logging, os.getenv("DOC_ENRICHER_LOG_LEVEL", "WARNING")),
    format="%(name)s %(levelname)s %(message)s",
    stream=sys.stderr,  # MCP uses stdout for the JSON-RPC transport
)
log = logging.getLogger("doc_enricher.mcp")

# ---------------------------------------------------------------------------
# MCP tool definitions (JSON Schema)
# ---------------------------------------------------------------------------

TOOLS: list[dict] = [
    {
        "name": "index_documents",
        "description": (
            "Parse and embed all documents in source_dir into target_dir. "
            "Uses pandoc to extract semantic chunks and embeds them for "
            "similarity search.  Run this once per document set, then use "
            "query_documents or get_context for retrieval."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_dir": {
                    "type": "string",
                    "description": "Absolute path to the folder containing source documents.",
                },
                "target_dir": {
                    "type": "string",
                    "description": "Absolute path where enriched output (chunks, vectors) is written.",
                },
                "backend": {
                    "type": "string",
                    "enum": ["local", "openai"],
                    "default": "local",
                    "description": "Embedding backend.  'local' runs offline; 'openai' calls the API.",
                },
                "force": {
                    "type": "boolean",
                    "default": False,
                    "description": "Re-process all files even if unchanged.",
                },
            },
            "required": ["source_dir", "target_dir"],
        },
    },
    {
        "name": "query_documents",
        "description": (
            "Semantic search over an indexed document store.  Returns the "
            "top-k most relevant chunks for the given question."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_dir": {
                    "type": "string",
                    "description": "Path to the target_dir used during indexing.",
                },
                "question": {
                    "type": "string",
                    "description": "Natural-language question to search for.",
                },
                "top_k": {
                    "type": "integer",
                    "default": 5,
                    "description": "Number of results to return.",
                },
                "backend": {
                    "type": "string",
                    "enum": ["local", "openai"],
                    "default": "local",
                },
            },
            "required": ["target_dir", "question"],
        },
    },
    {
        "name": "get_context",
        "description": (
            "Retrieve relevant document chunks and return them as a single "
            "formatted string, ready to be prepended to an LLM system prompt. "
            "Ideal for enriching Copilot or Claude with architecture / spec knowledge."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_dir": {
                    "type": "string",
                    "description": "Path to the target_dir used during indexing.",
                },
                "question": {
                    "type": "string",
                    "description": "Question or task description to find relevant context for.",
                },
                "top_k": {
                    "type": "integer",
                    "default": 3,
                    "description": "Number of chunks to include in the context block.",
                },
                "backend": {
                    "type": "string",
                    "enum": ["local", "openai"],
                    "default": "local",
                },
            },
            "required": ["target_dir", "question"],
        },
    },
]


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------

def _handle_index_documents(args: dict) -> str:
    stats = run(
        source_dir=args["source_dir"],
        target_dir=args["target_dir"],
        backend=args.get("backend", os.getenv("DOC_ENRICHER_BACKEND", "local")),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        force=args.get("force", False),
    )
    return json.dumps(stats, indent=2)


def _handle_query_documents(args: dict) -> str:
    results = query(
        target_dir=args["target_dir"],
        question=args["question"],
        top_k=args.get("top_k", 5),
        backend=args.get("backend", os.getenv("DOC_ENRICHER_BACKEND", "local")),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )
    return json.dumps(results, ensure_ascii=False, indent=2)


def _handle_get_context(args: dict) -> str:
    results = query(
        target_dir=args["target_dir"],
        question=args["question"],
        top_k=args.get("top_k", 3),
        backend=args.get("backend", os.getenv("DOC_ENRICHER_BACKEND", "local")),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )
    if not results:
        return "No relevant context found in the document store."

    lines = ["## Relevant architecture context\n"]
    for i, r in enumerate(results, 1):
        lines.append(f"### [{i}] {r['full_path']}  (score: {r['score']})")
        lines.append(r["content"])
        lines.append("")
    return "\n".join(lines)


HANDLERS = {
    "index_documents": _handle_index_documents,
    "query_documents": _handle_query_documents,
    "get_context": _handle_get_context,
}


# ---------------------------------------------------------------------------
# MCP stdio transport (JSON-RPC 2.0)
# ---------------------------------------------------------------------------

def _respond(msg: dict) -> None:
    line = json.dumps(msg, ensure_ascii=False)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _error(req_id, code: int, message: str) -> None:
    _respond({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})


def serve() -> None:
    """
    Run the MCP server on stdio (JSON-RPC 2.0).

    The host (VS Code, Claude Desktop, …) writes JSON-RPC requests to
    our stdin; we write responses to stdout.  One JSON object per line.
    """
    log.info("doc-enricher MCP server started (stdio)")

    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue

        try:
            req = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            _error(None, -32700, f"Parse error: {exc}")
            continue

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params", {})

        log.debug("← %s  id=%s", method, req_id)

        # --- Protocol handshake ---
        if method == "initialize":
            _respond({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "doc-enricher",
                        "version": "1.0.0",
                    },
                },
            })

        elif method == "tools/list":
            _respond({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})

        elif method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments", {})
            handler = HANDLERS.get(tool_name)
            if handler is None:
                _error(req_id, -32601, f"Unknown tool: {tool_name}")
                continue
            try:
                result_text = handler(tool_args)
                _respond({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": result_text}],
                        "isError": False,
                    },
                })
            except Exception as exc:
                log.exception("Tool %s failed", tool_name)
                _respond({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                })

        elif method == "notifications/initialized":
            # No response needed for notifications.
            pass

        else:
            _error(req_id, -32601, f"Method not found: {method}")


if __name__ == "__main__":
    serve()
