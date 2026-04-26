"""
cli.py — Command-line interface for doc-enricher

Commands
--------
  doc-enricher index   <source_dir> <target_dir>  [options]
  doc-enricher query   <target_dir> <question>     [options]
  doc-enricher context <target_dir> <question>     [options]
  doc-enricher mcp                                 (start MCP server on stdio)

Examples (Windows Conda)
------------------------
  # Index all docs in ./docs, write enriched output to ./out
  doc-enricher index ./docs ./out

  # Use OpenAI backend
  doc-enricher index ./docs ./out --backend openai

  # Semantic search
  doc-enricher query ./out "how does authentication work?"

  # Get LLM-ready context block
  doc-enricher context ./out "token refresh flow" --top-k 3

  # Start MCP server (VS Code will launch this automatically)
  doc-enricher mcp
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .pipeline import query, run


def _build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="doc-enricher",
        description="Parse documents into semantic chunks and embed them for LLM context.",
    )
    root.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )

    sub = root.add_subparsers(dest="command", required=True)

    # --- index ---
    p_index = sub.add_parser("index", help="Parse and embed documents.")
    p_index.add_argument("source_dir", help="Folder containing source documents.")
    p_index.add_argument("target_dir", help="Output folder for chunks and vectors.")
    p_index.add_argument(
        "--backend", choices=["local", "openai"], default="local",
        help="Embedding backend (default: local).",
    )
    p_index.add_argument(
        "--openai-api-key", default=None,
        help="OpenAI API key (or set OPENAI_API_KEY env var).",
    )
    p_index.add_argument(
        "--openai-model", default="text-embedding-3-small",
        help="OpenAI embedding model.",
    )
    p_index.add_argument(
        "--local-model", default="all-MiniLM-L6-v2",
        help="Sentence-transformers model for local embedding.",
    )
    p_index.add_argument(
        "--force", action="store_true",
        help="Re-process all files even if unchanged.",
    )

    # --- query ---
    p_query = sub.add_parser("query", help="Semantic search over indexed documents.")
    p_query.add_argument("target_dir", help="Indexed target folder.")
    p_query.add_argument("question", help="Question to search for.")
    p_query.add_argument("--top-k", type=int, default=5, help="Results to return.")
    p_query.add_argument("--backend", choices=["local", "openai"], default="local")
    p_query.add_argument("--openai-api-key", default=None)
    p_query.add_argument("--local-model", default="all-MiniLM-L6-v2")
    p_query.add_argument("--openai-model", default="text-embedding-3-small")

    # --- context ---
    p_ctx = sub.add_parser("context", help="Get LLM-ready context string.")
    p_ctx.add_argument("target_dir", help="Indexed target folder.")
    p_ctx.add_argument("question", help="Task or question to find context for.")
    p_ctx.add_argument("--top-k", type=int, default=3)
    p_ctx.add_argument("--backend", choices=["local", "openai"], default="local")
    p_ctx.add_argument("--openai-api-key", default=None)
    p_ctx.add_argument("--local-model", default="all-MiniLM-L6-v2")
    p_ctx.add_argument("--openai-model", default="text-embedding-3-small")

    # --- mcp ---
    sub.add_parser("mcp", help="Start MCP server on stdio (used by VS Code).")

    return root


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(name)s %(levelname)s %(message)s",
    )

    if args.command == "index":
        stats = run(
            source_dir=args.source_dir,
            target_dir=args.target_dir,
            backend=args.backend,
            openai_api_key=args.openai_api_key,
            openai_model=args.openai_model,
            local_model=args.local_model,
            force=args.force,
        )
        print(json.dumps(stats, indent=2))
        return 0 if stats["failed"] == 0 else 1

    elif args.command == "query":
        results = query(
            target_dir=args.target_dir,
            question=args.question,
            top_k=args.top_k,
            backend=args.backend,
            openai_api_key=args.openai_api_key,
            openai_model=args.openai_model,
            local_model=args.local_model,
        )
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    elif args.command == "context":
        results = query(
            target_dir=args.target_dir,
            question=args.question,
            top_k=args.top_k,
            backend=args.backend,
            openai_api_key=args.openai_api_key,
            openai_model=args.openai_model,
            local_model=args.local_model,
        )
        if not results:
            print("No relevant context found.")
            return 0

        lines = ["## Relevant architecture context\n"]
        for i, r in enumerate(results, 1):
            lines.append(f"### [{i}] {r['full_path']}  (score: {r['score']})")
            lines.append(r["content"])
            lines.append("")
        print("\n".join(lines))
        return 0

    elif args.command == "mcp":
        from .mcp_server import serve
        serve()
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
