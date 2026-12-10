#!/usr/bin/env python3
"""Read-only SQLite query MCP template bundled with a PepForge knowledge agent.

Three layers of protection are combined:

1. every query is opened through a ``file:...?mode=ro`` URI with
   ``PRAGMA query_only = ON``;
2. an SQLite authorizer denies every action except ``SELECT``/``READ``/
   ``FUNCTION``/``RECURSIVE``;
3. :func:`validate_select_sql` masks string literals and comments, rejects
   multiple statements, requires a single ``SELECT``/``WITH`` statement and
   rejects ``INSERT``/``UPDATE``/``DELETE``/``DROP``/``ALTER``/``PRAGMA``/
   ``ATTACH``/``CREATE``/``REPLACE``/``VACUUM`` and catalog access.

The module is importable without ``fastmcp`` (pure-Python helpers), so offline
unit tests can exercise the guard on a bare host Python.  Paths come from
``--db`` or ``PEPFORGE_DB_PATH``; nothing here imports ``runner/``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

GUARD_VERSION = "pepforge-sql-guard-v1"
DEFAULT_MAX_ROWS = 200
MAX_ROWS_LIMIT = 2000
MAX_SQL_LENGTH = 8000
MAX_VM_STEPS = 5_000_000

FORBIDDEN_KEYWORDS = frozenset(
    {
        "insert", "update", "delete", "drop", "alter", "pragma", "attach", "detach",
        "create", "replace", "vacuum", "reindex", "analyze", "trigger", "begin",
        "commit", "rollback", "savepoint", "release", "load_extension", "writefile",
        "readfile", "into", "grant", "revoke",
    }
)
CATALOG_KEYWORDS = frozenset(
    {"sqlite_master", "sqlite_schema", "sqlite_temp_master", "sqlite_temp_schema"}
)
FIRST_KEYWORDS = frozenset({"select", "with"})
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")


class SqlGuardError(ValueError):
    """A query was rejected by the read-only SQL guard."""


def _strip_comments_and_mask_literals(sql: str) -> str:
    """Blank out comments and quoted literals, preserving character offsets."""
    characters = list(sql)
    length = len(sql)
    index = 0
    while index < length:
        char = sql[index]
        following = sql[index + 1] if index + 1 < length else ""
        if char == "-" and following == "-":
            while index < length and sql[index] not in "\r\n":
                characters[index] = " "
                index += 1
            continue
        if char == "/" and following == "*":
            characters[index] = characters[index + 1] = " "
            index += 2
            while index < length:
                if sql[index] == "*" and index + 1 < length and sql[index + 1] == "/":
                    characters[index] = characters[index + 1] = " "
                    index += 2
                    break
                characters[index] = " "
                index += 1
            continue
        if char in {"'", '"', "`"}:
            quote_char = char
            characters[index] = " "
            index += 1
            while index < length:
                if sql[index] == quote_char:
                    if index + 1 < length and sql[index + 1] == quote_char:
                        characters[index] = characters[index + 1] = " "
                        index += 2
                        continue
                    characters[index] = " "
                    index += 1
                    break
                characters[index] = " "
                index += 1
            continue
        if char == "[":
            characters[index] = " "
            index += 1
            while index < length:
                if sql[index] == "]":
                    characters[index] = " "
                    index += 1
                    break
                characters[index] = " "
                index += 1
            continue
        index += 1
    return "".join(characters)


def validate_select_sql(sql: str, *, max_length: int = MAX_SQL_LENGTH) -> str:
    """Return SQL safe to execute, or raise :class:`SqlGuardError`."""
    if not isinstance(sql, str):
        raise SqlGuardError("SQL must be a string")
    if not sql.strip():
        raise SqlGuardError("SQL must not be empty")
    if len(sql) > max_length:
        raise SqlGuardError("SQL exceeds the %d character guard limit" % max_length)
    masked = _strip_comments_and_mask_literals(sql)
    body = masked.rstrip()
    if body.endswith(";"):
        body = body[:-1].rstrip()
    if ";" in body:
        raise SqlGuardError("multiple statements are not allowed")
    tokens = [token.lower() for token in _IDENTIFIER_RE.findall(body)]
    if not tokens:
        raise SqlGuardError("SQL contains no statement")
    if tokens[0] not in FIRST_KEYWORDS:
        raise SqlGuardError("only SELECT or WITH queries are allowed")
    if tokens[0] == "with" and "select" not in tokens[1:]:
        raise SqlGuardError("WITH queries must contain a SELECT")
    forbidden = sorted(set(tokens) & FORBIDDEN_KEYWORDS)
    if forbidden:
        raise SqlGuardError("forbidden SQL keyword: %s" % forbidden[0].upper())
    catalog = sorted(set(tokens) & CATALOG_KEYWORDS)
    if catalog:
        raise SqlGuardError("system catalog access is not allowed: %s" % catalog[0])
    return sql.strip().rstrip(";").strip()


def serialize_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return "0x" + value.hex()
    if isinstance(value, (str, int, float)) or value is None:
        return value
    return str(value)


class ReadOnlyDatabase:
    """Read-only SQLite access with mode=ro, query_only, authorizer and row caps."""

    def __init__(
        self,
        db_path: str | os.PathLike[str],
        *,
        max_rows: int = DEFAULT_MAX_ROWS,
        timeout: float = 10.0,
        max_steps: int = MAX_VM_STEPS,
    ) -> None:
        path = Path(db_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError("knowledge database not found: %s" % path)
        self.path = path
        self.max_rows = max(1, min(int(max_rows), MAX_ROWS_LIMIT))
        self.timeout = max(1.0, float(timeout))
        self.max_steps = max(10_000, int(max_steps))
        self.uri = "file:%s?mode=ro" % urllib.parse.quote(
            path.resolve().as_posix(), safe="/:"
        )

    def connect(self, *, authorize: bool = True) -> sqlite3.Connection:
        connection = sqlite3.connect(self.uri, uri=True, timeout=self.timeout)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        if authorize:
            connection.set_authorizer(self._authorize)
            steps = {"count": 0}

            def _progress() -> int:
                steps["count"] += 10_000
                return 1 if steps["count"] > self.max_steps else 0

            connection.set_progress_handler(_progress, 10_000)
        return connection

    @staticmethod
    def _authorize(action: int, arg1: Any, arg2: Any, dbname: Any, trigger: Any) -> int:
        allowed = {
            getattr(sqlite3, "SQLITE_SELECT", 21),
            getattr(sqlite3, "SQLITE_READ", 20),
            getattr(sqlite3, "SQLITE_FUNCTION", 31),
            getattr(sqlite3, "SQLITE_RECURSIVE", 33),
        }
        return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY

    # -- query -----------------------------------------------------------
    def query(
        self,
        sql: str,
        params: Sequence[Any] | Mapping[str, Any] | None = None,
        *,
        max_rows: int | None = None,
    ) -> dict[str, Any]:
        validated = validate_select_sql(sql)
        limit = self.max_rows if max_rows is None else max(1, min(int(max_rows), MAX_ROWS_LIMIT))
        if params is None:
            binding: Any = ()
        elif isinstance(params, Mapping):
            binding = dict(params)
        elif isinstance(params, Sequence) and not isinstance(params, (str, bytes)):
            binding = tuple(params)
        else:
            raise SqlGuardError("params must be a JSON object or array")
        connection = self.connect()
        try:
            cursor = connection.execute(validated, binding)
            description = cursor.description or []
            columns = [str(column[0]) for column in description]
            fetched = cursor.fetchmany(limit + 1)
        except sqlite3.DatabaseError as error:
            raise SqlGuardError("query failed: %s" % error) from error
        finally:
            connection.close()
        truncated = len(fetched) > limit
        rows = [[serialize_value(value) for value in row] for row in fetched[:limit]]
        return {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "max_rows": limit,
            "sql": validated,
            "guard": GUARD_VERSION,
            "read_only": True,
        }

    # -- schema ----------------------------------------------------------
    def describe_schema(self) -> dict[str, Any]:
        connection = self.connect(authorize=False)
        try:
            objects = connection.execute(
                "SELECT type, name, sql FROM sqlite_master "
                "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
                "ORDER BY type, name"
            ).fetchall()
            tables: list[dict[str, Any]] = []
            for item in objects:
                name = str(item["name"])
                columns = [
                    {
                        "name": str(column[1]),
                        "type": column[2],
                        "not_null": bool(column[3]),
                        "primary_key": bool(column[5]),
                    }
                    for column in connection.execute(
                        "SELECT * FROM pragma_table_info(?)", (name,)
                    ).fetchall()
                ]
                tables.append({"type": item["type"], "name": name, "columns": columns})
            contract: dict[str, Any] = {}
            try:
                row = connection.execute(
                    "SELECT contract_version, topic, rubric_version, thresholds_json, contract_sha256 "
                    "FROM contract_meta ORDER BY compiled_at DESC LIMIT 1"
                ).fetchone()
            except sqlite3.Error:
                row = None
            if row is not None:
                try:
                    thresholds = json.loads(row["thresholds_json"])
                except (TypeError, ValueError):
                    thresholds = {}
                contract = {
                    "contract_version": row["contract_version"],
                    "topic": row["topic"],
                    "rubric_version": row["rubric_version"],
                    "thresholds": thresholds,
                    "contract_sha256": row["contract_sha256"],
                }
            coverage = {
                "papers": self._scalar(connection, "SELECT COUNT(*) FROM papers"),
                "verified_records": self._scalar(
                    connection, "SELECT COUNT(*) FROM paper_entity_records WHERE status = 'verified'"
                ),
                "canonical_peptides": self._scalar(
                    connection, "SELECT COUNT(*) FROM canonical_peptide"
                ),
            }
            return {
                "tables": tables,
                "contract": contract,
                "coverage": coverage,
                "guard": GUARD_VERSION,
                "read_only": True,
            }
        finally:
            connection.close()

    @staticmethod
    def _scalar(connection: sqlite3.Connection, sql: str) -> int:
        try:
            row = connection.execute(sql).fetchone()
        except sqlite3.Error:
            return 0
        return int(row[0] or 0) if row is not None else 0

    # -- provenance ------------------------------------------------------
    def get_peptide_provenance(
        self,
        sequence_normalized: str,
        modification_signature: str | None = None,
        *,
        limit: int = 50,
    ) -> dict[str, Any]:
        sequence = re.sub(r"\s+", "", str(sequence_normalized or "")).upper()
        if not sequence or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYBXZUO]{2,200}", sequence):
            raise SqlGuardError("sequence_normalized must be an uppercase residue string")
        bounded = max(1, min(int(limit), 500))
        sql = (
            "SELECT r.record_id, r.sequence_normalized, r.modification_signature, "
            "r.entity_name_raw, r.metric_name, r.value_raw, r.value_op, r.value_canonical, "
            "r.metric_unit_canonical, r.quote_snippet, r.page_ref, r.table_ref, "
            "r.s_rev, r.c_seq, r.c_val, r.c_cite, r.c_comp, "
            "p.paper_id, p.pmid, p.doi, p.title, p.journal, p.publication_year "
            "FROM paper_entity_records r JOIN papers p ON p.paper_id = r.paper_id "
            "WHERE r.status = 'verified' AND r.sequence_normalized = ? "
        )
        params: list[Any] = [sequence]
        if modification_signature is not None:
            sql += "AND COALESCE(r.modification_signature, '') = ? "
            params.append(str(modification_signature))
        sql += "ORDER BY p.paper_id, r.record_id LIMIT ?"
        params.append(bounded)
        connection = self.connect()
        try:
            rows = connection.execute(sql, tuple(params)).fetchall()
        except sqlite3.DatabaseError as error:
            raise SqlGuardError("provenance query failed: %s" % error) from error
        finally:
            connection.close()
        entries: list[dict[str, Any]] = []
        for row in rows:
            entries.append(
                {
                    "record_id": row["record_id"],
                    "paper": {
                        "paper_id": row["paper_id"],
                        "pmid": row["pmid"],
                        "doi": row["doi"],
                        "title": row["title"],
                        "journal": row["journal"],
                        "publication_year": row["publication_year"],
                    },
                    "sequence_normalized": row["sequence_normalized"],
                    "modification_signature": row["modification_signature"],
                    "entity_name_raw": row["entity_name_raw"],
                    "metric_name": row["metric_name"],
                    "value_raw": row["value_raw"],
                    "value_op": row["value_op"],
                    "value_canonical": row["value_canonical"],
                    "metric_unit_canonical": row["metric_unit_canonical"],
                    "quote_snippet": row["quote_snippet"],
                    "page_ref": row["page_ref"],
                    "table_ref": row["table_ref"],
                    "scores": {
                        "s_rev": row["s_rev"],
                        "c_seq": row["c_seq"],
                        "c_val": row["c_val"],
                        "c_cite": row["c_cite"],
                        "c_comp": row["c_comp"],
                    },
                }
            )
        return {
            "sequence_normalized": sequence,
            "modification_signature": modification_signature,
            "count": len(entries),
            "records": entries,
            "read_only": True,
        }


# ---------------------------------------------------------------------------
# Optional FastMCP wrapper
# ---------------------------------------------------------------------------


def build_server(db_path: str | os.PathLike[str] | None = None, *, max_rows: int = DEFAULT_MAX_ROWS) -> Any:
    """Create a FastMCP server exposing the read-only query tools."""
    try:
        from fastmcp import FastMCP
    except Exception as error:  # pragma: no cover - depends on the host image
        raise RuntimeError(
            "fastmcp is not installed; install the agent dependency group to run the MCP server"
        ) from error
    configured = db_path or os.environ.get("PEPFORGE_DB_PATH")
    if not configured:
        raise ValueError("knowledge database path required: pass --db or set PEPFORGE_DB_PATH")
    database = ReadOnlyDatabase(configured, max_rows=max_rows)
    server = FastMCP("pepforge-knowledge")

    @server.tool
    def query_verified_sql(sql: str, max_rows: int = DEFAULT_MAX_ROWS,
                           params: list[Any] | None = None) -> dict[str, Any]:
        """Run one guarded read-only SELECT/WITH query against the verified snapshot."""
        return database.query(sql, params, max_rows=max_rows)

    @server.tool
    def describe_schema() -> dict[str, Any]:
        """Describe tables, columns, contract thresholds and verified coverage."""
        return database.describe_schema()

    @server.tool
    def get_peptide_provenance(sequence_normalized: str,
                               modification_signature: str | None = None,
                               limit: int = 50) -> dict[str, Any]:
        """Return verified records, papers and quotes for one normalized peptide."""
        return database.get_peptide_provenance(
            sequence_normalized, modification_signature, limit=limit
        )

    try:
        server.pepforge_database = database  # convenience for tests and embedding
    except Exception:  # pragma: no cover - FastMCP may restrict attributes
        pass
    return server


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", help="verified-only SQLite snapshot (or PEPFORGE_DB_PATH)")
    parser.add_argument("--sql", help="run one guarded query and print the JSON result")
    parser.add_argument("--params", help="JSON array/object of query parameters")
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--provenance", help="sequence_normalized to inspect")
    parser.add_argument("--modification", help="optional modification signature")
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    database_path = args.db or os.environ.get("PEPFORGE_DB_PATH")
    if not database_path:
        print("error: pass --db or set PEPFORGE_DB_PATH", file=sys.stderr)
        return 1
    try:
        database = ReadOnlyDatabase(database_path, max_rows=args.max_rows)
        if args.describe:
            print(json.dumps(database.describe_schema(), indent=2, sort_keys=True))
            return 0
        if args.provenance:
            print(
                json.dumps(
                    database.get_peptide_provenance(
                        args.provenance, args.modification, limit=args.max_rows
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.sql:
            params = json.loads(args.params) if args.params else None
            print(json.dumps(database.query(args.sql, params, max_rows=args.max_rows),
                             indent=2, sort_keys=True))
            return 0
        server = build_server(database_path, max_rows=args.max_rows)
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
