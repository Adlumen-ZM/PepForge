#!/usr/bin/env python3
"""FastMCP curation gateway backed by :mod:`db_compiler`.

Tools
-----
``write_pending_record``
    Score one extracted record with the frozen rubric, store it as ``pending``
    together with its components and evidence, and return the checklist plus
    targeted feedback strings.
``read_pending_records``
    Read pending records (payload, scores, components) for review.
``submit_review_verdict``
    Record a human ``verified``/``rejected`` verdict.  The quote gatekeeper
    (``c_cite`` similarity against the paper text) and the ``S_rev`` gates are
    enforced; a failed ``verified`` submission is stored as ``rejected`` with
    the reasons and an audit row in ``review_logs``.
``list_paper_summary``
    Aggregate pending/verified/rejected counts and mean ``S_rev`` per paper.

The :class:`DatabaseGateway` class is pure Python and importable without
``fastmcp``; the server object is only built on demand.  Paths come from
``--db``/``--contract`` or ``PEPFORGE_DB_PATH``/``PEPFORGE_CONTRACT_PATH``, and
nothing imports ``runner/``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import db_compiler  # noqa: E402  (sibling module, never runner/)

SERVER_NAME = "pepforge-curation"
DEFAULT_DB_RELATIVE = "var/pepforge.sqlite"


class DatabaseGateway:
    """Thin, testable wrapper around ``db_compiler`` database helpers."""

    def __init__(
        self,
        db_path: str | os.PathLike[str] | None = None,
        *,
        contract: db_compiler.CompiledContract | Mapping[str, Any] | str | os.PathLike[str] | None = None,
        contract_path: str | os.PathLike[str] | None = None,
    ) -> None:
        resolved_db = db_path or os.environ.get("PEPFORGE_DB_PATH") or DEFAULT_DB_RELATIVE
        self.db_path = Path(resolved_db).expanduser()
        if not self.db_path.is_file():
            raise FileNotFoundError(
                "curation database not found: %s (pass --db or set PEPFORGE_DB_PATH)" % self.db_path
            )
        if contract is not None:
            self.contract = db_compiler.normalize_contract(contract)
        else:
            self.contract = db_compiler.load_contract(
                contract_path or os.environ.get("PEPFORGE_CONTRACT_PATH")
            )

    # -- helpers ---------------------------------------------------------
    def connect(self) -> Any:
        return db_compiler.connect(self.db_path)

    def health(self) -> dict[str, Any]:
        connection = self.connect()
        try:
            tables = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
                ).fetchall()
            }
            counts = {
                table: int(
                    connection.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0] or 0
                )
                for table in ("papers", "paper_entity_records", "review_logs")
                if table in tables
            }
        finally:
            connection.close()
        return {
            "server": SERVER_NAME,
            "db_path": str(self.db_path),
            "contract_sha256": self.contract.sha256,
            "contract_version": self.contract.version,
            "rubric_version": db_compiler.RUBRIC_VERSION,
            "thresholds": db_compiler.thresholds_dict(self.contract),
            "counts": counts,
        }

    # -- tools -----------------------------------------------------------
    def write_pending_record(
        self,
        record: Mapping[str, Any],
        paper_text: Any,
        paper: Mapping[str, Any] | None = None,
        reviewer: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(record, Mapping):
            raise ValueError("record must be a JSON object")
        connection = self.connect()
        try:
            result = db_compiler.write_pending_record(
                connection, record, paper_text, self.contract, paper=paper, reviewer=reviewer
            )
        finally:
            connection.close()
        score = result["score"]
        return {
            "record_id": result["record_id"],
            "paper_id": result["paper_id"],
            "status": result["status"],
            "s_rev": score["s_rev"],
            "c_seq": score["c_seq"],
            "c_val": score["c_val"],
            "c_cite": score["c_cite"],
            "c_comp": score["c_comp"],
            "rubric_verdict": score["verdict"],
            "retryable": score["retryable"],
            "next_action": score["next_action"],
            "gates": score["gates"],
            "feedback": score["feedback"],
            "quote_similarity": score["details"]["citation"]["quote_similarity"],
            "thresholds": score["thresholds"],
        }

    def read_pending_records(self, limit: int = 20, paper_id: str | None = None) -> dict[str, Any]:
        connection = self.connect()
        try:
            return db_compiler.read_pending_records(connection, limit=limit, paper_id=paper_id)
        finally:
            connection.close()

    def submit_review_verdict(
        self,
        record_id: str,
        verdict: str,
        reviewer: str,
        notes: str = "",
        paper_text: Any = None,
    ) -> dict[str, Any]:
        connection = self.connect()
        try:
            return db_compiler.submit_review_verdict(
                connection, record_id, verdict, reviewer,
                notes=notes, contract=self.contract, paper_text=paper_text,
            )
        finally:
            connection.close()

    def list_paper_summary(self, limit: int = 50) -> dict[str, Any]:
        connection = self.connect()
        try:
            summary = db_compiler.list_paper_summary(connection, limit=limit)
            summary["canonical_peptides"] = db_compiler.canonical_peptide_rows(connection, limit=limit)
            return summary
        finally:
            connection.close()


# ---------------------------------------------------------------------------
# Optional FastMCP wrapper
# ---------------------------------------------------------------------------


def build_server(gateway: DatabaseGateway) -> Any:
    """Create a FastMCP server bound to ``gateway``."""
    try:
        from fastmcp import FastMCP
    except Exception as error:  # pragma: no cover - depends on the host image
        raise RuntimeError(
            "fastmcp is not installed; install the agent dependency group to run the MCP server"
        ) from error
    server = FastMCP(SERVER_NAME)

    @server.tool
    def write_pending_record(record: dict[str, Any], paper_text: Any,
                             paper: dict[str, Any] | None = None,
                             reviewer: str | None = None) -> dict[str, Any]:
        """Score and store one extracted peptide record as pending."""
        return gateway.write_pending_record(record, paper_text, paper, reviewer)

    @server.tool
    def read_pending_records(limit: int = 20, paper_id: str | None = None) -> dict[str, Any]:
        """Read pending records for human review."""
        return gateway.read_pending_records(limit=limit, paper_id=paper_id)

    @server.tool
    def submit_review_verdict(record_id: str, verdict: str, reviewer: str,
                              notes: str = "", paper_text: Any = None) -> dict[str, Any]:
        """Submit a human verdict; quote/S_rev gates are enforced and audited."""
        return gateway.submit_review_verdict(record_id, verdict, reviewer, notes, paper_text)

    @server.tool
    def list_paper_summary(limit: int = 50) -> dict[str, Any]:
        """Summarize per-paper record status and canonical peptide clusters."""
        return gateway.list_paper_summary(limit=limit)

    try:
        server.pepforge_gateway = gateway
    except Exception:  # pragma: no cover - FastMCP may restrict attributes
        pass
    return server


def resolve_settings(
    db_path: str | os.PathLike[str] | None = None,
    contract_path: str | os.PathLike[str] | None = None,
) -> dict[str, str]:
    """Resolve runtime paths from CLI flags first and environment second."""
    resolved_db = str(db_path or os.environ.get("PEPFORGE_DB_PATH") or DEFAULT_DB_RELATIVE)
    resolved_contract = str(contract_path or os.environ.get("PEPFORGE_CONTRACT_PATH") or "")
    return {
        "db_path": resolved_db,
        "contract_path": resolved_contract,
        "cache_dir": os.environ.get("PEPFORGE_CACHE_DIR", ""),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--db", help="SQLite database path (or PEPFORGE_DB_PATH)")
    parser.add_argument("--contract", help="frozen contract.json (or PEPFORGE_CONTRACT_PATH)")
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)
    try:
        gateway = DatabaseGateway(args.db, contract_path=args.contract)
        server = build_server(gateway)
        if args.transport == "stdio":
            server.run()
        else:
            try:
                server.run(transport=args.transport, host=args.host, port=args.port)
            except TypeError:  # older fastmcp signatures
                server.run(transport=args.transport)
        return 0
    except (ValueError, OSError, RuntimeError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
