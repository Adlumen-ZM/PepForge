#!/usr/bin/env python3
"""FastMCP search-validation server backed by :mod:`search_fetch`.

Tools
-----
``validate_search_query``
    Validate a Boolean query against PepForge dialect rules and the target live
    API (PubMed/NCBI E-utilities or Europe PMC) without raising on syntax
    errors.  Optionally appends an audit line to ``PEPFORGE_SEARCH_AUDIT_LOG``.
``check_search_dialect``
    Run offline structural and dialect checks (balanced parentheses/quotes,
    uppercase Boolean operators, tag whitelist, cross-dialect isolation).

Like ``pepforge_db_mcp.py``, :class:`SearchGateway` is plain Python and
importable without ``fastmcp``; nothing imports ``runner/``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import search_fetch  # noqa: E402  (sibling module, never runner/)

SERVER_NAME = "pepforge-search"


class SearchGateway:
    """Thin, testable wrapper around :mod:`search_fetch` query validation."""

    def __init__(
        self,
        *,
        cache_dir: str | os.PathLike[str] | None = None,
        audit_log: str | os.PathLike[str] | None = None,
        timeout: float = search_fetch.DEFAULT_TIMEOUT,
        max_retries: int = 3,
    ) -> None:
        resolved_cache = cache_dir or os.environ.get("PEPFORGE_CACHE_DIR")
        resolved_audit = audit_log or os.environ.get("PEPFORGE_SEARCH_AUDIT_LOG")
        self.cache_dir = Path(resolved_cache).expanduser() if resolved_cache else None
        self.audit_log = Path(resolved_audit).expanduser() if resolved_audit else None
        self.timeout = max(search_fetch.MIN_TIMEOUT, float(timeout or search_fetch.DEFAULT_TIMEOUT))
        self.max_retries = max(1, int(max_retries))

    def _append_audit(self, event: dict[str, Any]) -> None:
        if self.audit_log is None:
            return
        self.audit_log.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True, ensure_ascii=False) + "\n")

    def check_search_dialect(self, query: str, source: str = "pubmed") -> dict[str, Any]:
        """Run offline source-specific syntax and cross-dialect checks."""
        return search_fetch.check_query_dialect(query, source)

    def validate_search_query(
        self,
        query: str,
        source: str = "pubmed",
        *,
        wrap_src_med: bool = False,
    ) -> dict[str, Any]:
        """Validate a query's dialect and live target API syntax/hit count."""
        payload = search_fetch.validate_query(
            query,
            source=source,
            wrap_src_med=wrap_src_med,
            cache_dir=self.cache_dir,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        self._append_audit(
            {
                "timestamp": search_fetch.utc_now(),
                "tool": "validate_search_query",
                "source": payload.get("source"),
                "query": payload.get("query"),
                "valid": payload.get("valid"),
                "dialect_valid": payload.get("dialect_valid"),
                "api_syntax_valid": payload.get("api_syntax_valid"),
                "hit_count": payload.get("hit_count"),
                "dialect_errors": payload.get("dialect_errors"),
                "api_errors": payload.get("api_errors"),
                "api_warnings": payload.get("api_warnings"),
            }
        )
        return payload


def build_server(gateway: SearchGateway) -> Any:
    """Create a FastMCP server bound to ``gateway``."""
    try:
        from fastmcp import FastMCP
    except Exception as error:  # pragma: no cover - depends on the runtime image
        raise RuntimeError(
            "fastmcp is not installed; install the agent dependency group to run the MCP server"
        ) from error
    server = FastMCP(SERVER_NAME)

    @server.tool
    def validate_search_query(
        query: str,
        source: str = "pubmed",
        wrap_src_med: bool = False,
    ) -> dict[str, Any]:
        """Validate a Boolean search query against dialect rules and live PubMed/Europe PMC APIs.

        Returns JSON with ``valid``, ``dialect_valid``, ``api_syntax_valid``,
        ``hit_count``, ``dialect_errors``, ``api_errors``, and ``api_warnings``.
        """
        return gateway.validate_search_query(query, source=source, wrap_src_med=wrap_src_med)

    @server.tool
    def check_search_dialect(query: str, source: str = "pubmed") -> dict[str, Any]:
        """Check source-specific dialect syntax offline before hitting remote APIs."""
        return gateway.check_search_dialect(query, source=source)

    try:
        server.pepforge_search_gateway = gateway
    except Exception:  # pragma: no cover
        pass
    return server


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cache-dir", help="Optional HTTP cache directory (or PEPFORGE_CACHE_DIR)")
    parser.add_argument("--audit-log", help="Optional JSONL audit log path (or PEPFORGE_SEARCH_AUDIT_LOG)")
    parser.add_argument("--timeout", type=float, default=search_fetch.DEFAULT_TIMEOUT)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args(argv)
    try:
        gateway = SearchGateway(
            cache_dir=args.cache_dir,
            audit_log=args.audit_log,
            timeout=args.timeout,
            max_retries=args.max_retries,
        )
        server = build_server(gateway)
        if args.transport == "stdio":
            server.run()
        else:
            try:
                server.run(transport=args.transport, host=args.host, port=args.port)
            except TypeError:
                server.run(transport=args.transport)
        return 0
    except (ValueError, OSError, RuntimeError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
