#!/usr/bin/env python3
"""FastMCP curation gateway backed by :mod:`db_compiler`.

Tools
-----
``write_pending_record``
    Score one extracted record with the frozen rubric, store it as ``pending``
    together with its components and evidence, and return the checklist plus
    targeted feedback strings.  Optional ``record_id``/``supersedes_record_id``
    let a later review round revise a draft in place or retire a stale one.
``read_pending_records``
    Read pending records (payload, scores, components) for review.
``submit_review_verdict``
    Record a human ``verified``/``rejected`` verdict.  The quote gatekeeper
    (``c_cite`` similarity against the paper text) and the ``S_rev`` gates are
    enforced; every submission is audited in ``review_logs``.  Optional
    ``round_number``/``max_rounds`` keep a failed gate ``pending`` until the
    final round, then transition the record to ``rejected``.
``list_paper_summary``
    Aggregate pending/verified/rejected counts and mean ``S_rev`` per paper.

:meth:`DatabaseGateway.export_outputs` is a plain-Python T5 helper that writes
deterministic CSV, JSON and QA Markdown exports without going through MCP.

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
        *,
        record_id: str | None = None,
        supersedes_record_id: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(record, Mapping):
            raise ValueError("record must be a JSON object")
        connection = self.connect()
        try:
            result = db_compiler.write_pending_record(
                connection,
                record,
                paper_text,
                self.contract,
                paper=paper,
                reviewer=reviewer,
                record_id=record_id,
                supersedes_record_id=supersedes_record_id,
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
            "superseded_record_id": result.get("superseded_record_id"),
            "superseded": result.get("superseded", False),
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
        *,
        round_number: int | None = None,
        max_rounds: int = 3,
    ) -> dict[str, Any]:
        connection = self.connect()
        try:
            return db_compiler.submit_review_verdict(
                connection, record_id, verdict, reviewer,
                notes=notes, contract=self.contract, paper_text=paper_text,
                round_number=round_number, max_rounds=max_rounds,
            )
        finally:
            connection.close()

    def export_outputs(
        self,
        export_dir: str | os.PathLike[str] | None = None,
        *,
        include_rejected: bool = True,
    ) -> dict[str, Any]:
        """Write the deterministic T5 CSV/JSON/QA exports for this database."""
        target = Path(export_dir) if export_dir is not None else self.db_path.parent / "exports"
        return db_compiler.export_run_outputs(
            self.db_path, target, include_rejected=include_rejected
        )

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
                             reviewer: str | None = None,
                             record_id: str | None = None,
                             supersedes_record_id: str | None = None) -> dict[str, Any]:
        """Score and store one extracted peptide record as pending.

        Pass the existing ``record_id`` to revise a draft in place.  Pass
        ``supersedes_record_id`` to reject a stale pending draft atomically.
        """
        return gateway.write_pending_record(
            record,
            paper_text,
            paper,
            reviewer,
            record_id=record_id,
            supersedes_record_id=supersedes_record_id,
        )

    @server.tool
    def read_pending_records(limit: int = 20, paper_id: str | None = None) -> dict[str, Any]:
        """Read pending records for human review."""
        return gateway.read_pending_records(limit=limit, paper_id=paper_id)

    @server.tool
    def submit_review_verdict(record_id: str, verdict: str, reviewer: str,
                              notes: str = "", paper_text: Any = None,
                              round_number: int | None = None,
                              max_rounds: int = 3) -> dict[str, Any]:
        """Submit a human verdict; quote/S_rev gates are enforced and audited.

        Before ``max_rounds`` a failed ``verified`` gate leaves the record
        ``pending`` with ``needs_retry=True``; the final round rejects it.
        """
        return gateway.submit_review_verdict(
            record_id,
            verdict,
            reviewer,
            notes,
            paper_text,
            round_number=round_number,
            max_rounds=max_rounds,
        )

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
