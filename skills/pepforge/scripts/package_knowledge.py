#!/usr/bin/env python3
"""Package a verified-only PepForge knowledge agent (T6).

The bundle contains:

* ``data/<topic>.sqlite`` -- a snapshot copied from the curation database with
  every non-``verified`` record, component, evidence and review log removed.
  Consumers open it read-only (``mode=ro`` plus ``PRAGMA query_only``).
* ``scripts/knowledge_mcp_template.py`` -- the read-only FastMCP query server.
* ``SKILL.md`` -- a generated skill description with contract, coverage and
  provenance rules.
* ``manifest.json`` / ``mcp.json`` -- integrity digests and a relative-path
  server configuration.

No host absolute path is embedded: the server config uses ``data/...`` relative
to the package and all inputs come from CLI flags or ``PEPFORGE_*`` variables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import db_compiler  # noqa: E402  (sibling module, resolved without runner/)

PACKAGE_SCHEMA = 1
PACKAGE_SUFFIX = "-agent"
SNAPSHOT_DIR = "data"
TEMPLATE_RELATIVE = "scripts/knowledge_mcp_template.py"
MANIFEST_NAME = "manifest.json"
SERVER_CONFIG_NAME = "mcp.json"
SKILL_NAME = "SKILL.md"


def slugify(value: str, *, fallback: str = "peptide-topic") -> str:
    text = re.sub(r"[^a-z0-9]+", "-", str(value or "").lower()).strip("-")
    text = text[:56].rstrip("-")
    return text or fallback


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tables(connection: sqlite3.Connection) -> set[str]:
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
    ).fetchall()
    return {str(row[0]) for row in rows}


def _count(connection: sqlite3.Connection, sql: str) -> int:
    row = connection.execute(sql).fetchone()
    return int(row[0] or 0)


def export_verified_snapshot(
    source_db: str | os.PathLike[str],
    target_db: str | os.PathLike[str],
    *,
    allow_empty: bool = False,
) -> dict[str, Any]:
    """Copy ``source_db`` then strip every non-verified row from the copy."""
    source_path = Path(source_db).expanduser()
    if not source_path.is_file():
        raise FileNotFoundError("curation database not found: %s" % source_path)
    target_path = Path(target_db).expanduser()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = target_path.with_name(target_path.name + ".tmp")
    temporary.unlink(missing_ok=True)
    source = db_compiler.connect(source_path, readonly=True)
    try:
        missing = {"paper_entity_records", "papers"} - _tables(source)
        if missing:
            raise ValueError("source database is missing tables: %s" % ", ".join(sorted(missing)))
        verified = _count(
            source, "SELECT COUNT(*) FROM paper_entity_records WHERE status = 'verified'"
        )
        if verified == 0 and not allow_empty:
            raise ValueError(
                "no verified records to package; review records first or pass --allow-empty"
            )
        destination = sqlite3.connect(str(temporary))
        try:
            source.backup(destination)
        finally:
            destination.close()
    finally:
        source.close()

    connection = sqlite3.connect(str(temporary))
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = OFF")
        with connection:
            if "review_logs" in _tables(connection):
                connection.execute(
                    "DELETE FROM review_logs WHERE record_id IN "
                    "(SELECT record_id FROM paper_entity_records WHERE status != 'verified')"
                )
            if "evidences" in _tables(connection):
                connection.execute(
                    "DELETE FROM evidences WHERE record_id IN "
                    "(SELECT record_id FROM paper_entity_records WHERE status != 'verified')"
                )
            if "entity_components" in _tables(connection):
                connection.execute(
                    "DELETE FROM entity_components WHERE record_id IN "
                    "(SELECT record_id FROM paper_entity_records WHERE status != 'verified')"
                )
            connection.execute("DELETE FROM paper_entity_records WHERE status != 'verified'")
            connection.execute(
                "DELETE FROM papers WHERE paper_id NOT IN "
                "(SELECT DISTINCT paper_id FROM paper_entity_records)"
            )
            if "contract_meta" in _tables(connection) and _count(
                connection, "SELECT COUNT(*) FROM contract_meta"
            ):
                connection.execute(
                    "UPDATE contract_meta SET compiled_at = "
                    "(SELECT MIN(compiled_at) FROM contract_meta)"
                )
        connection.execute("PRAGMA foreign_keys = ON")
        counts = {
            "papers": _count(connection, "SELECT COUNT(*) FROM papers"),
            "records": _count(connection, "SELECT COUNT(*) FROM paper_entity_records"),
            "verified_records": _count(
                connection, "SELECT COUNT(*) FROM paper_entity_records WHERE status = 'verified'"
            ),
            "components": _count(connection, "SELECT COUNT(*) FROM entity_components"),
            "evidences": _count(connection, "SELECT COUNT(*) FROM evidences"),
            "review_logs": _count(connection, "SELECT COUNT(*) FROM review_logs"),
            "canonical_peptides": _count(connection, "SELECT COUNT(*) FROM canonical_peptide"),
        }
        integrity = str(connection.execute("PRAGMA integrity_check").fetchone()[0])
        if counts["records"] != counts["verified_records"]:
            raise RuntimeError("snapshot still contains non-verified records")
        if integrity != "ok":
            raise RuntimeError("snapshot integrity_check failed: %s" % integrity)
        connection.execute("VACUUM")
        meta_rows = connection.execute(
            "SELECT contract_sha256, contract_version, topic, rubric_version, thresholds_json "
            "FROM contract_meta ORDER BY compiled_at DESC LIMIT 1"
        ).fetchall()
    finally:
        connection.close()
    os.replace(temporary, target_path)
    contract_meta = dict(meta_rows[0]) if meta_rows else {}
    return {
        "database": str(target_path),
        "sha256": sha256_file(target_path),
        "bytes": target_path.stat().st_size,
        "counts": counts,
        "integrity_check": integrity,
        "contract": contract_meta,
    }


def _metric_lines(contract: db_compiler.CompiledContract) -> list[str]:
    lines: list[str] = []
    for name in sorted(contract.metrics):
        spec = contract.metrics[name]
        units = ", ".join(unit.symbol for unit in spec.units) or "none declared"
        lines.append(
            "- **%s**: canonical unit `%s`; value ops `%s`; units: %s"
            % (name, spec.canonical_unit or "unitless", ", ".join(spec.allowed_ops), units)
        )
    return lines


def generate_skill_md(
    topic: str,
    contract: db_compiler.CompiledContract,
    counts: Mapping[str, Any],
    database_relative: str,
) -> str:
    """Render the bundled SKILL.md deterministically (no timestamps)."""
    title = re.sub(r"\s+", " ", str(topic or contract.topic)).strip()
    slug = slugify(topic or contract.topic)
    description = (
        "Answer questions about verified %s peptide evidence with quotes, PMIDs/DOIs and "
        "canonical sequence provenance, using a read-only SQLite knowledge bundle." % title
    )
    description = description.replace("<", "").replace(">", "")[:1000]
    metric_lines = _metric_lines(contract)
    condition_lines = [
        "- `%s`%s" % (condition.name, "" if condition.required else " (optional)")
        for condition in contract.core_conditions
    ]
    lines = [
        "---",
        "name: %s%s" % (slug, PACKAGE_SUFFIX),
        "description: %s" % json.dumps(description, ensure_ascii=False),
        "---",
        "",
        "# Verified %s peptide knowledge" % title,
        "",
        "This skill answers from a **verified-only** SQLite snapshot. Every record in "
        "`%s` passed the PepForge checklist and a human verdict; unverified, pending and "
        "rejected rows were removed at packaging time." % database_relative,
        "",
        "## Tools",
        "",
        "Run `%s` with `--db %s` over stdio (see `%s`)."
        % (TEMPLATE_RELATIVE, database_relative, SERVER_CONFIG_NAME),
        "",
        "- `query_verified_sql(sql, params)` - run one read-only `SELECT`/`WITH` query.",
        "- `describe_schema()` - tables, columns, contract thresholds and coverage counts.",
        "- `get_peptide_provenance(sequence_normalized, modification_signature, limit)` - "
        "return verified records with paper, quote and metric provenance.",
        "",
        "## Read-only policy",
        "",
        "The server opens SQLite with a `mode=ro` URI and `PRAGMA query_only`, denies writes "
        "with an authorizer, and rejects any SQL that is not a single `SELECT`/`WITH` "
        "statement or that contains `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `PRAGMA`, "
        "`ATTACH`, `CREATE`, `REPLACE` or `VACUUM`. Result rows are capped; there is no file "
        "or network access.",
        "",
        "## Frozen contract",
        "",
        "- Contract version: `%s`" % contract.version,
        "- Contract SHA-256: `%s`" % contract.sha256,
        "- Rubric: `%s` (weights c_seq %.2f, c_val %.2f, c_cite %.2f, c_comp %.2f)"
        % (
            db_compiler.RUBRIC_VERSION,
            contract.weights.get("c_seq", 0.35),
            contract.weights.get("c_val", 0.30),
            contract.weights.get("c_cite", 0.20),
            contract.weights.get("c_comp", 0.15),
        ),
        "- Gates: `s_rev >= %.2f`, `c_seq == 1.0`, `c_val == 1.0`, `c_comp >= %.2f`, "
        "quote similarity `>= %.2f`" % (
            contract.min_s_rev, contract.min_c_comp, contract.quote_threshold
        ),
        "",
        "### Metrics",
        "",
    ]
    lines.extend(metric_lines or ["- No metrics were declared in the frozen contract."])
    lines.extend(["", "### Core conditions", ""])
    lines.extend(condition_lines or ["- No core conditions were declared."])
    lines.extend(
        [
            "",
            "## Coverage",
            "",
            "- Papers: %s" % counts.get("papers", 0),
            "- Verified records: %s" % counts.get("verified_records", counts.get("records", 0)),
            "- Entity components: %s" % counts.get("components", 0),
            "- Evidences: %s" % counts.get("evidences", 0),
            "- Review logs: %s" % counts.get("review_logs", 0),
            "- Clustered canonical peptides: %s" % counts.get("canonical_peptides", 0),
            "",
            "`canonical_peptide` clusters verified records by "
            "`(sequence_normalized, modification_signature)`; use it before aggregating values.",
            "",
            "## Answering rules",
            "",
            "1. Query `canonical_peptide` or `paper_entity_records`; never invent rows.",
            "2. Report the metric, canonical value and unit together; state when a record is "
            "a comparison (`<`, `<=`, `>`, `>=`) or a range.",
            "3. Cite `quote_snippet` plus `pmid`/`doi` for every claim and keep the quoted "
            "text verbatim.",
            "4. Treat `not_reported` as missing information, not as a negative result.",
            "5. Do not present a single MIC value as comparable across assays or media unless "
            "the source conditions match.",
            "",
            "Integrity digests for every bundled file are in `%s`." % MANIFEST_NAME,
            "",
        ]
    )
    return "\n".join(lines)


def _write_manifest(package_dir: Path, manifest: dict[str, Any]) -> None:
    files = {}
    for path in sorted(package_dir.rglob("*")):
        if path.is_file() and path.name != MANIFEST_NAME:
            files[path.relative_to(package_dir).as_posix()] = sha256_file(path)
    manifest["files"] = files
    (package_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def package_knowledge(
    topic: str,
    source_db: str | os.PathLike[str] | None,
    contract: db_compiler.CompiledContract | Mapping[str, Any] | str | os.PathLike[str] | None,
    dist_dir: str | os.PathLike[str],
    *,
    template_path: str | os.PathLike[str] | None = None,
    force: bool = False,
    allow_empty: bool = False,
    chmod_readonly: bool = False,
) -> dict[str, Any]:
    """Build ``<dist>/<topic>-agent/`` from a curation database and contract."""
    if not str(topic or "").strip():
        raise ValueError("topic must be a non-empty string")
    spec = db_compiler.normalize_contract(
        contract if contract is not None else db_compiler.load_contract()
    )
    explicit_db = str(source_db) if source_db else os.environ.get("PEPFORGE_DB_PATH", "")
    if not explicit_db:
        raise FileNotFoundError("curation database not found: pass --db or set PEPFORGE_DB_PATH")
    database = Path(explicit_db).expanduser()
    if not database.is_file():
        raise FileNotFoundError("curation database not found: %s" % database)
    template = Path(template_path).expanduser() if template_path else (
        Path(__file__).resolve().parents[1] / "mcp" / "knowledge_mcp_template.py"
    )
    if not template.is_file():
        raise FileNotFoundError("knowledge MCP template not found: %s" % template)
    distribution = Path(dist_dir).expanduser()
    distribution.mkdir(parents=True, exist_ok=True)
    slug = slugify(topic)
    package_name = slug + PACKAGE_SUFFIX
    target = distribution / package_name
    if target.exists() and not force:
        raise FileExistsError("package already exists (use --force): %s" % target)
    stage = Path(tempfile.mkdtemp(prefix=".pepforge-package-", dir=str(distribution)))
    try:
        data_dir = stage / SNAPSHOT_DIR
        data_dir.mkdir(parents=True, exist_ok=True)
        database_relative = "%s/%s.sqlite" % (SNAPSHOT_DIR, slug)
        snapshot = export_verified_snapshot(
            database, stage / database_relative, allow_empty=allow_empty
        )
        (stage / "scripts").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(template, stage / TEMPLATE_RELATIVE)
        skill_markdown = generate_skill_md(topic, spec, snapshot["counts"], database_relative)
        (stage / SKILL_NAME).write_text(skill_markdown, encoding="utf-8", newline="\n")
        server_config = {
            "mcpServers": {
                "pepforge-" + slug: {
                    "command": "python",
                    "args": [TEMPLATE_RELATIVE, "--db", database_relative],
                    "env": {"PEPFORGE_DB_PATH": database_relative},
                }
            }
        }
        (stage / SERVER_CONFIG_NAME).write_text(
            json.dumps(server_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        manifest: dict[str, Any] = {
            "schema_version": PACKAGE_SCHEMA,
            "package": package_name,
            "topic": str(topic),
            "read_only": True,
            "database": database_relative,
            "skill": SKILL_NAME,
            "server_template": TEMPLATE_RELATIVE,
            "server_config": SERVER_CONFIG_NAME,
            "counts": snapshot["counts"],
            "snapshot": {
                "sha256": snapshot["sha256"],
                "bytes": snapshot["bytes"],
                "integrity_check": snapshot["integrity_check"],
            },
            "contract": {
                "sha256": spec.sha256,
                "version": spec.version,
                "topic": spec.topic,
                "rubric_version": db_compiler.RUBRIC_VERSION,
                "thresholds": db_compiler.thresholds_dict(spec),
                "core_conditions": [condition.name for condition in spec.core_conditions],
            },
            "generated_by": "pepforge-package-knowledge/%s" % db_compiler.RUBRIC_VERSION,
        }
        _write_manifest(stage, manifest)
        if chmod_readonly and os.name == "posix":
            os.chmod(stage / database_relative, 0o444)
        if target.exists():
            shutil.rmtree(target)
        os.replace(stage, target)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    manifest["package_path"] = str(target)
    return manifest


def verify_package(package_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Re-hash a package and confirm its snapshot contains only verified rows."""
    root = Path(package_dir).expanduser()
    issues: list[str] = []
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        return {"status": "failed", "issues": ["manifest.json is missing"], "package": str(root)}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError as error:
        return {"status": "failed", "issues": ["manifest.json is invalid: %s" % error],
                "package": str(root)}
    files = manifest.get("files") if isinstance(manifest.get("files"), Mapping) else {}
    for relative, digest in files.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            issues.append("manifest path escapes package: %s" % relative)
            continue
        if not path.is_file():
            issues.append("missing file: %s" % relative)
            continue
        if sha256_file(path) != digest:
            issues.append("digest mismatch: %s" % relative)
    database_relative = str(manifest.get("database") or "")
    database = (root / database_relative).resolve() if database_relative else None
    integrity = None
    non_verified = None
    canonical = None
    if database is None or not database.is_file():
        issues.append("snapshot database is missing")
    else:
        connection = db_compiler.connect(database, readonly=True)
        try:
            integrity = str(connection.execute("PRAGMA integrity_check").fetchone()[0])
            non_verified = int(
                connection.execute(
                    "SELECT COUNT(*) FROM paper_entity_records WHERE status != 'verified'"
                ).fetchone()[0]
            )
            canonical = int(connection.execute("SELECT COUNT(*) FROM canonical_peptide").fetchone()[0])
        finally:
            connection.close()
        if integrity != "ok":
            issues.append("SQLite integrity_check failed: %s" % integrity)
        if non_verified:
            issues.append("snapshot contains %d non-verified record(s)" % non_verified)
    status = "verified" if not issues else "failed"
    return {
        "status": status,
        "package": str(root),
        "manifest": str(manifest_path),
        "files_checked": len(files),
        "integrity_check": integrity,
        "non_verified_records": non_verified,
        "canonical_peptides": canonical,
        "issues": issues,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    package_parser = sub.add_parser("package", help="build a verified-only knowledge agent")
    package_parser.add_argument("--topic", required=True)
    package_parser.add_argument("--db", help="curation database (or PEPFORGE_DB_PATH)")
    package_parser.add_argument("--contract", help="frozen contract.json (or PEPFORGE_CONTRACT_PATH)")
    package_parser.add_argument("--dist", default="dist")
    package_parser.add_argument("--template")
    package_parser.add_argument("--force", action="store_true")
    package_parser.add_argument("--allow-empty", action="store_true")
    package_parser.add_argument("--chmod-readonly", action="store_true",
                                help="chmod 0444 the snapshot on POSIX hosts")
    package_parser.set_defaults(func=_cmd_package)
    verify_parser = sub.add_parser("verify", help="verify an existing package")
    verify_parser.add_argument("--package", required=True)
    verify_parser.set_defaults(func=_cmd_verify)
    return parser


def _cmd_package(args: argparse.Namespace) -> int:
    manifest = package_knowledge(
        args.topic,
        args.db,
        args.contract,
        args.dist,
        template_path=args.template,
        force=args.force,
        allow_empty=args.allow_empty,
        chmod_readonly=args.chmod_readonly,
    )
    print(
        json.dumps(
            {
                "package": manifest["package"],
                "path": manifest["package_path"],
                "records": manifest["counts"]["verified_records"],
                "papers": manifest["counts"]["papers"],
                "files": len(manifest["files"]),
            },
            sort_keys=True,
        )
    )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    report = verify_package(args.package)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "verified" else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
        print("error: %s" % error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
