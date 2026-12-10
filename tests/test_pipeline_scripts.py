"""Offline unit tests for the PepForge pipeline scripts.

Covers:

* ``db_compiler`` DDL and the T5 ``canonical_peptide`` aggregation view;
* ``score_record`` pass/fail edge cases (non-canonical unit, 0.85 loophole,
  missing quote);
* ``parse_md`` pure-stdlib JATS ``<table-wrap>`` extraction and risk flags;
* ``knowledge_mcp_template`` read-only SQL guard and query path;
* supporting checks for the SHA-256 cache, snapshot lock, identity lock and the
  verified-only T6 package.

No network access is required.  The suite runs on a bare host Python without
PyMuPDF, rapidfuzz, openpyxl, python-docx or fastmcp.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "skills" / "pepforge" / "scripts"
MCP_DIR = ROOT / "skills" / "pepforge" / "mcp"
for _path in (SCRIPTS_DIR, MCP_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import db_compiler  # noqa: E402
import knowledge_mcp_template  # noqa: E402
import package_knowledge  # noqa: E402
import parse_md  # noqa: E402
import pepforge_db_mcp  # noqa: E402
import pepforge_search_mcp  # noqa: E402
import search_fetch  # noqa: E402

PAPER_TEXT = (
    "Ac-AKR-NH2 showed MIC = 4 uM against E. coli in Mueller-Hinton medium. "
    "A second preparation of Ac-AKR-NH2 gave MIC = 8 mg/L against E. coli."
)
PAPER = {
    "paper_id": "pmid:12345678",
    "pmid": "12345678",
    "doi": "10.1000/test",
    "text": PAPER_TEXT,
}
BASE_RECORD = {
    "paper_id": "pmid:12345678",
    "pmid": "12345678",
    "doi": "10.1000/test",
    "entity_name_raw": "AKR peptide",
    "sequence": "Ac-AKR-NH2",
    "metric_name": "mic",
    "value_op": "=",
    "value_raw": "4 uM",
    "metric_unit": "uM",
    "quote_snippet": "Ac-AKR-NH2 showed MIC = 4 uM against E. coli",
    "components": [
        {"name": "target_strain", "value": "E. coli"},
        {"name": "medium", "value": "Mueller-Hinton"},
    ],
}

JATS_ARTICLE = """<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink">
  <front>
    <journal-meta>
      <journal-title-group><journal-title>Journal of Test Peptides</journal-title></journal-title-group>
    </journal-meta>
    <article-meta>
      <article-id pub-id-type="pmid">12345678</article-id>
      <article-id pub-id-type="doi">10.1000/test</article-id>
      <title-group><article-title>Table-aware JATS parsing</article-title></title-group>
      <pub-date><year>2024</year></pub-date>
      <abstract><p>We report MIC values for lead peptides.</p></abstract>
    </article-meta>
  </front>
  <body>
    <sec>
      <title>Results</title>
      <p>MIC was 4 uM for the lead peptide.</p>
      <table-wrap id="T1">
        <label>Table 1</label>
        <caption><p>Activity of peptides</p></caption>
        <table>
          <thead>
            <tr><th>Peptide</th><th>MIC</th><th>Strain</th></tr>
          </thead>
          <tbody>
            <tr><td>Ac-AKR-NH2</td><td>4</td><td>E. coli</td></tr>
            <tr><td>KRK</td><td>8</td><td><italic>S. aureus</italic></td></tr>
          </tbody>
        </table>
        <table-wrap-foot><p>MIC in uM.</p></table-wrap-foot>
      </table-wrap>
    </sec>
  </body>
</article>
"""


def contract_dict() -> dict:
    return {
        "contract_version": "1.0.0-test",
        "topic": "test_amp",
        "thresholds": {
            "min_s_rev": 0.90,
            "min_c_comp": 0.50,
            "quote_match_threshold": 0.90,
        },
        "metrics": [
            {
                "name": "mic",
                "canonical_unit": "uM",
                "allowed_ops": ["=", "<", "<=", ">", ">=", "range"],
                "units": [
                    {"symbol": "uM", "canonical": True},
                    {"symbol": "mg/L", "factor": 0.5},
                ],
            }
        ],
        "core_conditions": ["target_strain", "medium"],
        "sequence": {
            "syntax_regex": "^[ACDEFGHIKLMNPQRSTVWYBXZUO]+$",
            "min_length": 2,
            "max_length": 100,
            "allowed_modifications": ["acetylation", "amidation"],
        },
    }


def make_database(directory: Path, contract: dict) -> Path:
    db_path = directory / "pepforge.sqlite"
    db_compiler.compile_contract(contract, db_path)
    return db_path


def seed_verified_records(db_path: Path) -> None:
    """Insert two verified rows for the same peptide plus one pending row."""
    connection = sqlite3.connect(str(db_path))
    try:
        for paper_id in ("paper-a", "paper-b", "paper-c"):
            connection.execute(
                "INSERT INTO papers (paper_id, pmid, doi, title, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (paper_id, paper_id[-1] * 8, "10.1000/" + paper_id, paper_id, "2024-01-01T00:00:00Z"),
            )
        rows = [
            ("rec-a", "paper-a", "verified", 4.0, 8.0),
            ("rec-b", "paper-b", "verified", 8.0, 12.0),
            ("rec-c", "paper-c", "pending", 64.0, 128.0),
        ]
        for record_id, paper_id, status, low, high in rows:
            connection.execute(
                "INSERT INTO paper_entity_records "
                "(record_id, paper_id, sequence_normalized, modification_signature, metric_name, "
                "value_low, value_high, value_canonical, metric_unit_canonical, status, s_rev, "
                "payload_json, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record_id, paper_id, "AKR", "amidation", "mic", low, high,
                    (low + high) / 2.0, "uM", status, 0.95, "{}",
                    "2024-01-01T00:00:00Z", "2024-01-01T00:00:00Z",
                ),
            )
        connection.commit()
    finally:
        connection.close()


class CompilerSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name)
        self.contract = contract_dict()
        self.db_path = make_database(self.directory, self.contract)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_ddl_creates_tables_and_view(self) -> None:
        ddl = db_compiler.build_ddl(self.contract)
        for table in db_compiler.SCHEMA_TABLES:
            self.assertIn("CREATE TABLE IF NOT EXISTS %s" % table, ddl)
        self.assertIn("CREATE VIEW IF NOT EXISTS canonical_peptide", ddl)
        self.assertEqual(ddl, db_compiler.build_ddl(self.contract))
        self.assertIn("GROUP BY sequence_normalized", ddl)

        connection = sqlite3.connect(str(self.db_path))
        try:
            names = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
                )
            }
        finally:
            connection.close()
        self.assertTrue(set(db_compiler.SCHEMA_TABLES) <= names)
        self.assertIn("canonical_peptide", names)

    def test_canonical_peptide_clusters_only_verified(self) -> None:
        seed_verified_records(self.db_path)
        connection = sqlite3.connect(str(self.db_path))
        connection.row_factory = sqlite3.Row
        try:
            rows = connection.execute(
                "SELECT * FROM canonical_peptide ORDER BY sequence_normalized"
            ).fetchall()
        finally:
            connection.close()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["sequence_normalized"], "AKR")
        self.assertEqual(row["modification_signature"], "amidation")
        self.assertEqual(row["record_count"], 2)
        self.assertEqual(row["paper_count"], 2)
        self.assertEqual(row["min_value_canonical"], 6.0)
        self.assertEqual(row["max_value_canonical"], 10.0)
        self.assertEqual(row["mean_value_canonical"], 8.0)

    def test_contract_compile_refuses_overwrite(self) -> None:
        with self.assertRaises(FileExistsError):
            db_compiler.compile_contract(self.contract, self.db_path)
        db_compiler.compile_contract(self.contract, self.db_path, force=True)

    def test_compile_cli_accepts_global_flags_after_subcommand(self) -> None:
        contract_path = self.directory / "contract.json"
        contract_path.write_text(json.dumps(self.contract) + "\n", encoding="utf-8")
        cli_db = self.directory / "cli.sqlite"
        output = StringIO()
        with redirect_stdout(output):
            code = db_compiler.main(
                ["compile", "--contract", str(contract_path), "--db", str(cli_db)]
            )
        self.assertEqual(code, 0, output.getvalue())
        self.assertTrue(cli_db.is_file())

    def test_contract_metadata_is_frozen(self) -> None:
        spec = db_compiler.normalize_contract(self.contract)
        connection = sqlite3.connect(str(self.db_path))
        try:
            row = connection.execute(
                "SELECT contract_sha256, contract_version, rubric_version, thresholds_json "
                "FROM contract_meta"
            ).fetchone()
        finally:
            connection.close()
        self.assertEqual(row[0], spec.sha256)
        self.assertEqual(row[1], "1.0.0-test")
        self.assertEqual(row[2], db_compiler.RUBRIC_VERSION)
        thresholds = json.loads(row[3])
        self.assertEqual(thresholds["min_s_rev"], 0.9)
        self.assertEqual(thresholds["min_c_comp"], 0.5)


class ScoreRecordTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = contract_dict()

    def score(self, record: dict):
        return db_compiler.score_record(record, PAPER, self.contract)

    def test_pass_record_verifies(self) -> None:
        result = self.score(dict(BASE_RECORD))
        self.assertEqual(result["verdict"], "verified")
        self.assertTrue(result["verified"])
        self.assertEqual(result["c_seq"], 1.0)
        self.assertEqual(result["c_val"], 1.0)
        self.assertEqual(result["c_cite"], 1.0)
        self.assertEqual(result["c_comp"], 1.0)
        self.assertAlmostEqual(result["s_rev"], 1.0, places=6)
        self.assertEqual(result["next_action"], "accept")

    def test_unconverted_unit_scores_half_and_fails(self) -> None:
        record = dict(BASE_RECORD)
        record.update(
            {
                "metric_unit": "mg/L",
                "value_raw": "8 mg/L",
                "quote_snippet": "A second preparation of Ac-AKR-NH2 gave MIC = 8 mg/L against E. coli",
            }
        )
        result = self.score(record)
        self.assertEqual(result["c_val"], 0.5)
        self.assertEqual(result["verdict"], "rejected")
        self.assertFalse(result["verified"])
        self.assertAlmostEqual(result["s_rev"], 0.85, places=6)
        self.assertTrue(any("convertible" in message.lower() for message in result["feedback"]))
        self.assertIn("c_val", " ".join(result["feedback"]))

    def test_eighty_five_with_zero_components_fails(self) -> None:
        record = dict(BASE_RECORD)
        record["components"] = []
        result = self.score(record)
        self.assertEqual(result["c_comp"], 0.0)
        self.assertAlmostEqual(result["s_rev"], 0.85, places=6)
        self.assertEqual(result["verdict"], "rejected")
        self.assertFalse(result["gates"]["c_comp"]["passed"])
        self.assertTrue(any("c_comp" in message for message in result["feedback"]))

    def test_missing_quote_drops_citation_score(self) -> None:
        record = dict(BASE_RECORD)
        record["quote_snippet"] = ""
        result = self.score(record)
        self.assertEqual(result["c_seq"], 0.5)
        self.assertAlmostEqual(result["c_cite"], round(2.0 / 3.0, 4), places=6)
        self.assertLess(result["c_cite"], 1.0)
        self.assertEqual(result["verdict"], "rejected")
        self.assertTrue(any("quote" in message.lower() for message in result["feedback"]))

    def test_invalid_sequence_syntax_blocks_verification(self) -> None:
        record = dict(BASE_RECORD)
        record["sequence"] = "AKR-!!-NH2"
        result = self.score(record)
        self.assertEqual(result["c_seq"], 0.0)
        self.assertEqual(result["verdict"], "rejected")

    def test_explicit_not_reported_counts_for_completeness(self) -> None:
        record = dict(BASE_RECORD)
        record["components"] = [
            {"name": "target_strain", "value": "E. coli"},
            {"name": "medium", "not_reported": True},
        ]
        result = self.score(record)
        self.assertEqual(result["c_comp"], 1.0)
        self.assertEqual(result["verdict"], "verified")

    def test_partial_sequence_status_caps_credit(self) -> None:
        record = dict(BASE_RECORD)
        record["sequence_status"] = "partial"
        result = self.score(record)
        self.assertEqual(result["c_seq"], 0.5)
        self.assertEqual(result["verdict"], "rejected")
        self.assertTrue(any("partial" in message for message in result["feedback"]))

    def test_contract_aliases_are_accepted(self) -> None:
        contract = {
            "thresholds": {"min_s_rev": 0.9, "min_c_comp": 0.5},
            "activity_metrics": {
                "mic": {"unit": "uM", "units": {"uM": {"is_canonical": True}}}
            },
            "core_condition_fields": ["target_strain", "medium"],
        }
        spec = db_compiler.normalize_contract(contract)
        self.assertIn("mic", spec.metrics)
        self.assertEqual(len(spec.core_conditions), 2)
        result = db_compiler.score_record(dict(BASE_RECORD), PAPER, spec)
        self.assertEqual(result["verdict"], "verified")

    def test_menu_field_names_and_record_fields_are_scored(self) -> None:
        contract = contract_dict()
        contract.pop("core_conditions")
        contract["record_fields"] = [
            "metric_type",
            "metric_value",
            "target_material_class",
            "target_substrate",
            "additive_system_type",
            "delivery_mode",
            "peptide_concentration",
            "condition_ph",
            "condition_temperature_c",
            "condition_buffer_or_medium",
            "control_type",
        ]
        spec = db_compiler.normalize_contract(contract)
        self.assertEqual(len(spec.core_conditions), 9)
        record = {
            "paper_id": "pmid:12345678",
            "pmid": "12345678",
            "doi": "10.1000/test",
            "entity_name_raw": "AKR peptide",
            "sequence_raw": "Ac-AKR-NH2",
            "metric_type": "mic",
            "value_op": "eq",
            "metric_value": "4 uM",
            "metric_unit": "uM",
            "quote_snippet": "Ac-AKR-NH2 showed MIC = 4 uM against E. coli",
            "components": {
                "target_material_class": "cell",
                "target_substrate": "E. coli",
                "additive_system_type": "none",
                "delivery_mode": "solution",
                "peptide_concentration": "4 uM",
                "condition_ph": 7.4,
                "condition_temperature_c": 37,
                "condition_buffer_or_medium": "Mueller-Hinton",
                "control_type": "untreated",
            },
        }
        result = db_compiler.score_record(record, PAPER, spec)
        self.assertEqual(result["c_seq"], 1.0)
        self.assertEqual(result["c_val"], 1.0)
        self.assertEqual(result["c_comp"], 1.0)
        self.assertEqual(result["verdict"], "verified")

    def test_contract_without_metric_declarations_accepts_declared_unit(self) -> None:
        contract = {
            "contract_version": "0.9.0",
            "record_fields": ["metric_type", "metric_value"],
            "sequence": {"min_length": 2, "max_length": 100},
        }
        record = {
            "paper_id": "pmid:12345678",
            "pmid": "12345678",
            "doi": "10.1000/test",
            "entity_name_raw": "AKR peptide",
            "sequence_raw": "Ac-AKR-NH2",
            "metric_type": "mic",
            "value_op": "eq",
            "metric_value": "4 uM",
            "metric_unit": "uM",
            "quote_snippet": "Ac-AKR-NH2 showed MIC = 4 uM against E. coli",
        }
        result = db_compiler.score_record(record, PAPER, contract)
        self.assertEqual(result["c_val"], 1.0)
        self.assertEqual(result["verdict"], "verified")
        self.assertEqual(result["details"]["value"]["unit_status"], "contract_default_canonical")


class JatsParsingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.document = parse_md.parse_jats(JATS_ARTICLE)

    def test_metadata_and_markdown(self) -> None:
        self.assertEqual(self.document["metadata"]["pmid"], "12345678")
        self.assertEqual(self.document["metadata"]["doi"], "10.1000/test")
        self.assertEqual(self.document["metadata"]["publication_year"], 2024)
        markdown = self.document["markdown"]
        self.assertIn("# Table-aware JATS parsing", markdown)
        self.assertIn("## Results", markdown)
        self.assertIn("## Abstract", markdown)

    def test_table_wrap_becomes_markdown_table(self) -> None:
        tables = self.document["tables"]
        self.assertEqual(len(tables), 1)
        table = tables[0]
        self.assertEqual(table["label"], "Table 1")
        self.assertEqual(table["headers"], ["Peptide", "MIC", "Strain"])
        self.assertEqual(table["column_count"], 3)
        self.assertEqual(table["row_count"], 2)
        self.assertEqual(table["rows"][1][2], "S. aureus")
        markdown = table["markdown"]
        self.assertIn("| Peptide | MIC | Strain |", markdown)
        self.assertIn("| --- | --- | --- |", markdown)
        self.assertIn("| Ac-AKR-NH2 | 4 | E. coli |", markdown)
        self.assertIn("Activity of peptides", self.document["markdown"])
        self.assertIn("MIC in uM.", self.document["markdown"])

    def test_risk_flags_detect_ascii_units(self) -> None:
        flags = self.document["risk_flags"]
        codes = {flag["code"] for flag in flags["flags"]}
        self.assertIn("suspected_missing_greek_unit_symbol", codes)
        unit_flag = next(
            flag for flag in flags["flags"] if flag["code"] == "suspected_missing_greek_unit_symbol"
        )
        self.assertGreaterEqual(unit_flag["symbols"]["uM"], 2)
        self.assertGreaterEqual(unit_flag["count"], 2)
        self.assertIn("uM", unit_flag["symbols"])

    def test_missing_table_rows_is_flagged_not_crashed(self) -> None:
        empty = (
            '<article><front><title-group><article-title>Empty</article-title></title-group></front>'
            "<body><sec><title>Results</title><table-wrap><label>Table 1</label>"
            "<caption><p>No rows</p></caption><table></table></table-wrap></sec></body></article>"
        )
        document = parse_md.parse_jats(empty)
        self.assertEqual(document["tables"][0]["column_count"], 0)
        self.assertTrue(document["tables"][0]["warnings"])


class RiskFlagTests(unittest.TestCase):
    def test_structural_flags_are_detected(self) -> None:
        document = {
            "source": {"kind": "pdf", "sha256": "0" * 64},
            "markdown": "| a | b |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |",
            "pages": [
                {
                    "page": 1,
                    "characters": 12,
                    "images": 3,
                    "image_area_ratio": 0.8,
                    "markdown": "scan-ish page\n| 3 | 4 |",
                },
                {
                    "page": 2,
                    "characters": 900,
                    "images": 0,
                    "image_area_ratio": 0.0,
                    "markdown": "| 5 | 6 |\nmore rows",
                },
            ],
            "tables": [
                {
                    "label": "Table 2",
                    "caption": "Activity (continued)",
                    "row_count": 20,
                    "column_count": 12,
                    "page": 2,
                }
            ],
        }
        flags = parse_md.detect_risk_flags(document)
        codes = {flag["code"] for flag in flags["flags"]}
        self.assertIn("scanned_or_low_text_page", codes)
        self.assertIn("image_heavy_page", codes)
        self.assertIn("dense_table", codes)
        self.assertIn("multi_page_table_break", codes)
        self.assertEqual(flags["flag_codes"], sorted(flags["flag_codes"]))
        self.assertTrue(flags["requires_vision"])
        self.assertIn(1, flags["vision_pages"])
        self.assertIn(2, flags["vision_pages"])

    def test_clean_text_has_no_flags(self) -> None:
        document = {
            "markdown": "MIC was 4 \u00b5M against E. coli in Mueller-Hinton medium.",
            "pages": [],
            "tables": [],
        }
        flags = parse_md.detect_risk_flags(document)
        self.assertEqual(flags["flags"], [])
        self.assertFalse(flags["requires_vision"])

    def test_no_text_layer_is_flagged_high(self) -> None:
        document = {
            "markdown": "",
            "pages": [
                {"page": 1, "characters": 0, "images": 1, "image_area_ratio": 1.0},
                {"page": 2, "characters": 3, "images": 2, "image_area_ratio": 1.0},
            ],
            "tables": [],
        }
        flags = parse_md.detect_risk_flags(document)
        codes = {flag["code"] for flag in flags["flags"]}
        self.assertIn("no_usable_text_layer", codes)


class SqlGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name)
        self.contract = contract_dict()
        self.db_path = make_database(self.directory, self.contract)
        seed_verified_records(self.db_path)
        self.database = knowledge_mcp_template.ReadOnlyDatabase(self.db_path, max_rows=5)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_allowed_select_and_with_queries(self) -> None:
        for sql in (
            "SELECT 1",
            "SELECT * FROM paper_entity_records WHERE status = 'verified'",
            "WITH verified AS (SELECT record_id FROM paper_entity_records) "
            "SELECT COUNT(*) FROM verified",
            "SELECT ';' AS literal",
            "SELECT 1 -- ; DROP TABLE papers",
        ):
            validated = knowledge_mcp_template.validate_select_sql(sql)
            self.assertIsInstance(validated, str)
        result = self.database.query(
            "SELECT sequence_normalized, metric_name FROM paper_entity_records "
            "WHERE status = 'verified' ORDER BY record_id"
        )
        self.assertEqual(result["row_count"], 2)
        self.assertEqual(result["columns"], ["sequence_normalized", "metric_name"])
        self.assertFalse(result["truncated"])
        self.assertTrue(result["read_only"])

    def test_guard_rejects_write_and_pragma_statements(self) -> None:
        rejected = (
            "UPDATE papers SET title = 'x'",
            "DELETE FROM paper_entity_records",
            "INSERT INTO papers (paper_id, created_at) VALUES ('x', 'now')",
            "DROP VIEW canonical_peptide",
            "ALTER TABLE papers ADD COLUMN leaked TEXT",
            "PRAGMA table_info(papers)",
            "ATTACH DATABASE 'other.db' AS other",
            "CREATE TABLE evil (x TEXT)",
            "REPLACE INTO papers (paper_id, created_at) VALUES ('x', 'now')",
            "VACUUM",
            "SELECT * FROM sqlite_master",
            "SELECT load_extension('libevil')",
            "SELECT 1; SELECT 2",
            "SELECT 1; DROP TABLE papers",
            "  ",
        )
        for sql in rejected:
            with self.subTest(sql=sql):
                with self.assertRaises(knowledge_mcp_template.SqlGuardError):
                    knowledge_mcp_template.validate_select_sql(sql)

    def test_authorizer_blocks_writes_even_without_guard(self) -> None:
        connection = self.database.connect()
        try:
            with self.assertRaises(sqlite3.DatabaseError):
                connection.execute(
                    "INSERT INTO papers (paper_id, created_at) VALUES ('x', 'now')"
                )
        finally:
            connection.close()

    def test_row_cap_and_truncation(self) -> None:
        result = self.database.query(
            "SELECT record_id FROM paper_entity_records ORDER BY record_id", max_rows=1
        )
        self.assertEqual(result["row_count"], 1)
        self.assertTrue(result["truncated"])

    def test_describe_schema_and_provenance(self) -> None:
        schema = self.database.describe_schema()
        names = {table["name"] for table in schema["tables"]}
        self.assertIn("paper_entity_records", names)
        self.assertIn("canonical_peptide", names)
        self.assertEqual(schema["contract"]["thresholds"]["min_s_rev"], 0.9)
        self.assertEqual(schema["coverage"]["verified_records"], 2)

        provenance = self.database.get_peptide_provenance("AKR", "amidation")
        self.assertEqual(provenance["count"], 2)
        self.assertEqual(
            [record["paper"]["paper_id"] for record in provenance["records"]],
            ["paper-a", "paper-b"],
        )
        self.assertTrue(all(record["scores"]["s_rev"] is not None for record in provenance["records"]))


class CacheAndSnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_sha256_cache_reuses_content_addressed_payload(self) -> None:
        cache = search_fetch.CacheStore(self.directory / "cache")
        payload = b'{"ok": true}'
        key = search_fetch.request_cache_key("https://example.test/search", {"q": "amp"})
        cache.put(key, url="https://example.test/search", data=payload, content_type="application/json")
        digest = search_fetch.sha256_bytes(payload)
        self.assertTrue((self.directory / "cache" / "papers" / digest).is_file())
        self.assertEqual(cache.get(key), payload)
        self.assertEqual(cache.hits, 1)
        # A corrupted payload must not be served.
        (self.directory / "cache" / "papers" / digest).write_bytes(b"tampered")
        self.assertIsNone(cache.get(key))

    def test_snapshot_lock_reuses_and_validates_query(self) -> None:
        snapshot_path = self.directory / "search.json"
        papers = [
            {"pmid": "12345678", "doi": "10.1000/test", "title": "Peptide A"},
            {"pmid": "87654321", "doi": None, "title": "Peptide B"},
        ]
        search_fetch.write_json(
            snapshot_path,
            {
                "schema_version": 1,
                "query": "antimicrobial peptide",
                "source": "europepmc",
                "candidate_limit": 2,
                "retrieved_at": "2024-01-01T00:00:00Z",
                "papers": papers,
                "pagination": {"strategy": "cursorMark", "pages": 1},
            },
        )
        result = search_fetch.search(
            "antimicrobial peptide",
            snapshot=snapshot_path,
            candidate_limit=2,
        )
        self.assertTrue(result["locked"])
        self.assertEqual([paper["pmid"] for paper in result["papers"]], ["12345678", "87654321"])
        with self.assertRaises(search_fetch.SnapshotLockError):
            search_fetch.search("different query", snapshot=snapshot_path)
        with self.assertRaises(search_fetch.SnapshotLockError):
            search_fetch.search("antimicrobial peptide", snapshot=snapshot_path, candidate_limit=3)

    def test_identity_lock_matches_and_rejects(self) -> None:
        record = {"pmid": "12345678", "doi": "10.1000/TEST", "pmcid": "PMC123"}
        verified = search_fetch.verify_identity(record=record, pmid="PMID:12345678",
                                               doi="https://doi.org/10.1000/test")
        self.assertTrue(verified["locked"])
        self.assertTrue(verified["checks"]["pmid"]["match"])
        with self.assertRaises(search_fetch.IdentityMismatch):
            search_fetch.verify_identity(record=record, pmid="99999999")
        with self.assertRaises(search_fetch.IdentityMismatch):
            search_fetch.verify_identity(record=record, doi="10.1000/other")

    def test_bioc_and_xml_identity_extraction(self) -> None:
        xml = (
            '<article><front><article-meta>'
            '<article-id pub-id-type="pmid">12345678</article-id>'
            '<article-id pub-id-type="doi">10.1000/test</article-id>'
            "</article-meta></front></article>"
        ).encode("utf-8")
        self.assertEqual(search_fetch.xml_identity(xml)["pmid"], "12345678")
        bioc = json.dumps(
            [{"infons": {"article-id_pmid": "12345678", "article-id_doi": "10.1000/test"}}]
        ).encode("utf-8")
        identity = search_fetch.bioc_identity(bioc)
        self.assertEqual(identity["pmid"], "12345678")
        self.assertEqual(identity["doi"], "10.1000/test")


class QueryValidationTests(unittest.TestCase):
    @staticmethod
    def _fetcher(handler):
        class RecordingFetcher:
            def __init__(self):
                self.calls = []

            def fetch_json(self, url, *, params=None, use_cache=True):
                recorded = {
                    "url": url,
                    "params": dict(params or {}),
                    "use_cache": use_cache,
                }
                self.calls.append(recorded)
                return handler(url, dict(params or {}), len(self.calls))

        return RecordingFetcher()

    def test_pubmed_dialect_accepts_documented_tags(self):
        query = (
            '("LL-37"[tiab] OR "cathelicidin"[tiab] OR "antimicrobial peptide"[tiab]) '
            'AND ("biofilm"[tiab] OR "membrane permeabilization"[tiab:~5]) '
            "AND 2020/01/01:2025/12/31[dp] AND English[la] AND \"Review\"[pt] "
            'AND "pmc open access"[filter] AND hasabstract[text] '
            "AND (peptide[MeSH Terms] OR peptide[MeSH:NoExp] OR peptide[tw] "
            "OR peptide[title/abstract] OR peptide[TIAB])"
        )
        result = search_fetch.check_query_dialect(query, "pubmed")
        self.assertTrue(result["dialect_valid"], result["dialect_errors"])
        self.assertEqual(result["source"], "ncbi")
        self.assertEqual(result["dialect_errors"], [])
        self.assertEqual(result["structural_errors"], [])

    def test_europepmc_dialect_accepts_documented_fields_and_ranges(self):
        query = (
            '(TITLE:"LL-37" OR ABSTRACT:"LL-37") '
            "AND PUB_YEAR:[2020 TO 2025] "
            "AND FIRST_PDATE:[2020-01-01 TO 2025-12-31] "
            'AND AUTH:"Smith J" AND JOURNAL:"Peptide Science" '
            'AND PUB_TYPE:"Review" AND LANG:en AND OPEN_ACCESS:y AND HAS_FT:y '
            "AND (EXT_ID:12345678 AND SRC:MED)"
        )
        result = search_fetch.check_query_dialect(query, "epmc")
        self.assertTrue(result["dialect_valid"], result["dialect_errors"])
        self.assertEqual(result["source"], "europepmc")
        self.assertTrue(
            search_fetch.check_query_dialect("PUB_YEAR:2024", "europepmc")["dialect_valid"]
        )
        self.assertTrue(
            search_fetch.check_query_dialect("EXT_ID:12345678 AND SRC:MED", "europepmc")[
                "dialect_valid"
            ]
        )

    def test_bogus_pubmed_tag_is_a_dialect_error(self):
        result = search_fetch.check_query_dialect(
            '("AMP"[tiab] OR "AMP"[bogustag])', "pubmed"
        )
        self.assertFalse(result["dialect_valid"])
        self.assertIn("Invalid PubMed field tag [bogustag]", result["dialect_errors"])
        self.assertIn("invalid_pubmed_tag", result["error_codes"])

    def test_cross_dialect_leaks_are_rejected_in_both_directions(self):
        pubmed = search_fetch.check_query_dialect(
            'TITLE:"LL-37" AND PUB_YEAR:2024 AND ("AMP"[tiab] OR "CPP"[tiab])',
            "pubmed",
        )
        self.assertFalse(pubmed["dialect_valid"])
        self.assertTrue(
            any("Europe PMC field prefix 'TITLE:'" in error for error in pubmed["dialect_errors"])
        )
        self.assertTrue(
            any("Europe PMC field prefix 'PUB_YEAR:'" in error for error in pubmed["dialect_errors"])
        )

        pubmed_range = search_fetch.check_query_dialect(
            'PUB_YEAR:[2020 TO 2025] AND "AMP"[tiab]', "pubmed"
        )
        self.assertFalse(pubmed_range["dialect_valid"])
        self.assertTrue(
            any("date-range bracket" in error for error in pubmed_range["dialect_errors"])
        )

        epmc_tag = search_fetch.check_query_dialect('"Review"[pt]', "europepmc")
        self.assertFalse(epmc_tag["dialect_valid"])
        self.assertTrue(
            any(
                "quoted field syntax" in error and "[pt]" in error
                for error in epmc_tag["dialect_errors"]
            )
        )

        epmc_tiab = search_fetch.check_query_dialect(
            '("AMP"[tiab] OR "CPP"[tiab]) AND OPEN_ACCESS:y', "europepmc"
        )
        self.assertFalse(epmc_tiab["dialect_valid"])
        self.assertIn("cross_dialect_quoted_tag", epmc_tiab["error_codes"])
        self.assertTrue(
            any("[tiab]" in error for error in epmc_tiab["dialect_errors"])
        )

        epmc_unquoted_tiab = search_fetch.check_query_dialect(
            "(AMP[tiab] OR CPP[tiab]) AND OPEN_ACCESS:y", "europepmc"
        )
        self.assertFalse(epmc_unquoted_tiab["dialect_valid"])
        self.assertIn("cross_dialect_tag", epmc_unquoted_tiab["error_codes"])
        self.assertTrue(
            any("PubMed field tag [tiab]" in error for error in epmc_unquoted_tiab["dialect_errors"])
        )

    def test_structural_and_boolean_diagnostics(self):
        missing_paren = search_fetch.check_query_dialect(
            '("AMP"[tiab] OR "CPP"[tiab]', "pubmed"
        )
        self.assertFalse(missing_paren["dialect_valid"])
        self.assertIn("unbalanced_parens", missing_paren["structural_errors"])
        self.assertTrue(
            any("Unbalanced parentheses" in error for error in missing_paren["dialect_errors"])
        )

        unexpected_close = search_fetch.check_query_dialect('"AMP"[tiab])', "pubmed")
        self.assertIn("unbalanced_parens", unexpected_close["structural_errors"])

        missing_quote = search_fetch.check_query_dialect('"AMP[tiab]', "europepmc")
        self.assertIn("unbalanced_quotes", missing_quote["structural_errors"])
        self.assertTrue(
            any("Unbalanced double quotes" in error for error in missing_quote["dialect_errors"])
        )

        empty = search_fetch.check_query_dialect("   ", "pubmed")
        self.assertFalse(empty["dialect_valid"])
        self.assertIn("empty", empty["structural_errors"])
        self.assertIn("Query must be a non-empty string", empty["dialect_errors"])

        pubmed_boolean = search_fetch.check_query_dialect(
            '("AMP"[tiab] and "CPP"[tiab]) or "RGD"[tiab]', "pubmed"
        )
        self.assertFalse(pubmed_boolean["dialect_valid"])
        self.assertEqual(
            len(
                [
                    error
                    for error in pubmed_boolean["dialect_errors"]
                    if "Lowercase Boolean operator" in error
                ]
            ),
            2,
        )

        epmc_boolean = search_fetch.check_query_dialect(
            '(TITLE:"AMP" and ABSTRACT:"CPP") or TITLE:"RGD"', "europepmc"
        )
        self.assertFalse(epmc_boolean["dialect_valid"])
        self.assertTrue(
            any(
                "Lowercase Boolean operator" in error
                for error in epmc_boolean["dialect_errors"]
            )
        )

        quoted_boolean = search_fetch.check_query_dialect(
            '("and or not to"[tiab] AND "AMP"[tiab])', "pubmed"
        )
        self.assertTrue(quoted_boolean["dialect_valid"], quoted_boolean["dialect_errors"])

    def test_validate_query_pubmed_reports_zero_hits_without_syntax_failure(self):
        def handler(url, params, call_number):
            self.assertIn("/esearch.fcgi", url)
            self.assertEqual(params["db"], "pubmed")
            self.assertEqual(params["retmax"], 5)
            return {
                "esearchresult": {
                    "count": "0",
                    "querytranslation": '"AMP"[tiab]',
                    "outputmessages": [{"type": "warning", "msg": "No items found."}],
                }
            }

        fetcher = self._fetcher(handler)
        result = search_fetch.validate_query(
            '"AMP"[tiab]', source="pubmed", fetcher=fetcher
        )
        self.assertTrue(result["valid"], result)
        self.assertTrue(result["api_syntax_valid"])
        self.assertEqual(result["hit_count"], 0)
        self.assertEqual(result["query_translation"], '"AMP"[tiab]')
        self.assertTrue(
            any("No items found." in warning for warning in result["api_warnings"])
        )
        self.assertEqual(len(fetcher.calls), 1)

    def test_validate_query_pubmed_hard_api_errors_are_invalid(self):
        cases = [
            (
                {"esearchresult": {"ERROR": "Invalid field value", "count": "0"}},
                "Invalid field value",
            ),
            (
                {
                    "esearchresult": {
                        "count": "2",
                        "errorlist": {"fieldsnotfound": ["bogustag"]},
                    }
                },
                "bogustag",
            ),
            (
                {
                    "esearchresult": {
                        "count": "2",
                        "outputmessages": [
                            {"type": "error", "msg": "Syntax error in query"}
                        ],
                    }
                },
                "Syntax error in query",
            ),
        ]
        for payload, expected in cases:
            with self.subTest(expected=expected):
                fetcher = self._fetcher(lambda url, params, call_number, value=payload: value)
                result = search_fetch.validate_query(
                    '("AMP"[tiab] OR "CPP"[tiab])', source="ncbi", fetcher=fetcher
                )
                self.assertFalse(result["valid"])
                self.assertFalse(result["api_syntax_valid"])
                self.assertTrue(
                    any(expected in error for error in result["api_errors"]),
                    result["api_errors"],
                )

    def test_validate_query_pubmed_phrase_warnings_remain_valid(self):
        def handler(url, params, call_number):
            return {
                "esearchresult": {
                    "count": "4",
                    "querytranslation": "amp[tiab]",
                    "errorlist": {
                        "phrasesnotfound": ["rare phrase"],
                        "quotedphrasesnotfound": ["exact phrase"],
                    },
                    "outputmessages": [
                        {"type": "warning", "msg": "Quoted phrase not found."}
                    ],
                }
            }

        result = search_fetch.validate_query(
            '("AMP"[tiab] OR "CPP"[tiab])', source="pubmed", fetcher=self._fetcher(handler)
        )
        self.assertTrue(result["valid"], result)
        self.assertTrue(result["api_syntax_valid"])
        self.assertEqual(result["hit_count"], 4)
        warnings = " ".join(result["api_warnings"])
        self.assertIn("phrasesnotfound", warnings)
        self.assertIn("quotedphrasesnotfound", warnings)
        self.assertIn("outputmessages", warnings)

    def test_validate_query_europepmc_accepts_200_and_wraps_src_med(self):
        def handler(url, params, call_number):
            self.assertEqual(url, search_fetch.EUROPEPMC_SEARCH_URL)
            self.assertEqual(params["format"], "json")
            self.assertEqual(params["resultType"], "lite")
            self.assertEqual(params["pageSize"], 5)
            return {"hitCount": 42, "resultList": {"result": []}}

        fetcher = self._fetcher(handler)
        result = search_fetch.validate_query(
            '(TITLE:"AMP" OR ABSTRACT:"AMP")',
            source="epmc",
            wrap_src_med=True,
            fetcher=fetcher,
        )
        self.assertTrue(result["valid"], result)
        self.assertTrue(result["api_syntax_valid"])
        self.assertEqual(result["hit_count"], 42)
        self.assertEqual(
            fetcher.calls[0]["params"]["query"],
            'SRC:MED AND ((TITLE:"AMP" OR ABSTRACT:"AMP"))',
        )

    def test_validate_query_europepmc_http_timeout_and_error_payloads_are_clean(self):
        def http_error(url, params, call_number):
            raise search_fetch.FetchError(
                "HTTP 400 for Europe PMC", url=url, status=400
            )

        result = search_fetch.validate_query(
            'TITLE:"AMP"', source="europepmc", fetcher=self._fetcher(http_error)
        )
        self.assertFalse(result["valid"])
        self.assertTrue(result["api_requested"])
        self.assertFalse(result["api_syntax_valid"])
        self.assertTrue(any("HTTP 400" in error for error in result["api_errors"]))

        def timeout(url, params, call_number):
            raise TimeoutError("request timed out")

        timed_out = search_fetch.validate_query(
            'TITLE:"AMP"', source="europepmc", fetcher=self._fetcher(timeout)
        )
        self.assertFalse(timed_out["valid"])
        self.assertTrue(any("timed out" in error for error in timed_out["api_errors"]))

        for payload in (
            {"errCode": "400", "errMsg": "Invalid query", "hitCount": 0},
            {"hitCount": "42"},
        ):
            with self.subTest(payload=payload):
                fetcher = self._fetcher(lambda url, params, call_number, value=payload: value)
                invalid = search_fetch.validate_query(
                    'TITLE:"AMP"', source="europepmc", fetcher=fetcher
                )
                self.assertFalse(invalid["valid"])
                self.assertFalse(invalid["api_syntax_valid"])
                self.assertTrue(invalid["api_errors"])

    def test_validate_query_seed_and_trap_intersections_for_pubmed(self):
        def handler(url, params, call_number):
            term = params["term"]
            if "[uid]" not in term:
                return {"esearchresult": {"count": "200", "querytranslation": "amp"}}
            if "111[uid]" in term:
                return {"esearchresult": {"count": "2", "idlist": ["111", "222"]}}
            if "444[uid]" in term:
                return {"esearchresult": {"count": "1", "idlist": ["444"]}}
            raise AssertionError(term)

        fetcher = self._fetcher(handler)
        result = search_fetch.validate_query(
            '("AMP"[tiab] OR "antimicrobial peptide"[tiab])',
            source="pubmed",
            seed_pmids=["111", "222", "333"],
            trap_pmids=["444", "555"],
            fetcher=fetcher,
        )
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["seed_total"], 3)
        self.assertEqual(result["seed_hits"], 2)
        self.assertAlmostEqual(result["seed_recall"], 2 / 3)
        self.assertEqual(result["trap_total"], 2)
        self.assertEqual(result["trap_hits"], 1)
        self.assertAlmostEqual(result["trap_exclusion_rate"], 0.5)
        self.assertEqual(len(fetcher.calls), 3)

        seed_call = next(
            call for call in fetcher.calls if "111[uid]" in call["params"]["term"]
        )
        self.assertIn(
            "(111[uid] OR 222[uid] OR 333[uid])", seed_call["params"]["term"]
        )
        self.assertEqual(seed_call["params"]["retmax"], 3)
        trap_call = next(
            call for call in fetcher.calls if "444[uid]" in call["params"]["term"]
        )
        self.assertEqual(trap_call["params"]["retmax"], 2)

    def test_validate_query_seed_and_trap_intersections_for_europepmc(self):
        def handler(url, params, call_number):
            query = params["query"]
            if "EXT_ID:" not in query:
                return {"hitCount": 50, "resultList": {"result": []}}
            if "EXT_ID:111" in query:
                return {
                    "hitCount": 2,
                    "resultList": {"result": [{"pmid": "111"}, {"pmid": "222"}]},
                }
            if "EXT_ID:444" in query:
                return {"hitCount": 0, "resultList": {"result": []}}
            raise AssertionError(query)

        fetcher = self._fetcher(handler)
        result = search_fetch.validate_query(
            'TITLE:"AMP"',
            source="europepmc",
            seed_pmids=["111", "222", "333"],
            trap_pmids=["444", "555"],
            fetcher=fetcher,
        )
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["seed_hits"], 2)
        self.assertAlmostEqual(result["seed_recall"], 2 / 3)
        self.assertEqual(result["trap_hits"], 0)
        self.assertAlmostEqual(result["trap_exclusion_rate"], 1.0)
        seed_call = next(
            call for call in fetcher.calls if "EXT_ID:111" in call["params"]["query"]
        )
        self.assertIn("EXT_ID:111 OR EXT_ID:222 OR EXT_ID:333", seed_call["params"]["query"])
        self.assertIn("AND SRC:MED", seed_call["params"]["query"])
        self.assertEqual(seed_call["params"]["pageSize"], 25)

    def test_validate_query_skips_http_for_structural_errors_unless_forced(self):
        fetcher = self._fetcher(
            lambda url, params, call_number: self.fail("HTTP must not be called")
        )
        result = search_fetch.validate_query(
            '("AMP"[tiab]', source="pubmed", fetcher=fetcher
        )
        self.assertFalse(result["valid"])
        self.assertFalse(result["api_requested"])
        self.assertEqual(fetcher.calls, [])
        self.assertTrue(
            any("No API request sent" in error for error in result["api_errors"])
        )

        forced = self._fetcher(
            lambda url, params, call_number: {"esearchresult": {"count": "0"}}
        )
        forced_result = search_fetch.validate_query(
            '("AMP"[tiab]', source="pubmed", force_api=True, fetcher=forced
        )
        self.assertTrue(forced_result["api_requested"])
        self.assertEqual(len(forced.calls), 1)
        self.assertFalse(forced_result["dialect_valid"])
        self.assertFalse(forced_result["valid"])

    def test_validate_query_cli_returns_zero_for_invalid_query(self):
        stream = StringIO()
        with redirect_stdout(stream):
            code = search_fetch.main(
                [
                    "validate-query",
                    "--source",
                    "pubmed",
                    "--query",
                    '("AMP"[tiab]',
                ]
            )
        self.assertEqual(code, 0)
        payload = json.loads(stream.getvalue())
        self.assertFalse(payload["valid"])
        self.assertFalse(payload["api_requested"])
        self.assertTrue(
            any("Unbalanced parentheses" in error for error in payload["dialect_errors"])
        )

    def test_validate_query_cli_forwards_flags_and_writes_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_path = Path(temporary) / "validation.json"
            expected = {"valid": False, "source": "ncbi"}
            with mock.patch.object(
                search_fetch, "validate_query", return_value=expected
            ) as patched:
                stream = StringIO()
                with redirect_stdout(stream):
                    code = search_fetch.main(
                        [
                            "validate-query",
                            "--source",
                            "pubmed",
                            "--query",
                            "AMP",
                            "--wrap-src-med",
                            "--seed-pmids",
                            "11,22",
                            "--trap-pmids",
                            "33",
                            "--force-api",
                            "--output",
                            str(output_path),
                        ]
                    )
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(stream.getvalue()), expected)
            self.assertEqual(json.loads(output_path.read_text(encoding="utf-8")), expected)
            kwargs = patched.call_args.kwargs
            self.assertEqual(kwargs["source"], "pubmed")
            self.assertTrue(kwargs["wrap_src_med"])
            self.assertTrue(kwargs["force_api"])
            self.assertEqual(kwargs["seed_pmids"], ["11", "22"])
            self.assertEqual(kwargs["trap_pmids"], ["33"])


class CurationGatewayTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name)
        self.contract = contract_dict()
        self.db_path = make_database(self.directory, self.contract)
        self.gateway = pepforge_db_mcp.DatabaseGateway(self.db_path, contract=self.contract)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_gateway_write_read_and_verdict(self) -> None:
        written = self.gateway.write_pending_record(dict(BASE_RECORD), PAPER)
        self.assertEqual(written["status"], "pending")
        self.assertEqual(written["rubric_verdict"], "verified")
        pending = self.gateway.read_pending_records()
        self.assertEqual(pending["count"], 1)
        self.assertEqual(pending["records"][0]["record_id"], written["record_id"])

        verdict = self.gateway.submit_review_verdict(
            written["record_id"], "verified", "worker-3", notes="checked against Table 1"
        )
        self.assertTrue(verdict["accepted"])
        self.assertEqual(verdict["verdict"], "verified")
        self.assertTrue(verdict["gate"]["passed"])

        summary = self.gateway.list_paper_summary()
        self.assertEqual(summary["papers"][0]["verified_count"], 1)
        self.assertEqual(summary["canonical_peptides"]["count"], 1)
        self.assertEqual(self.gateway.health()["counts"]["review_logs"], 1)

    def test_note_that_writing_without_quote_is_rejected(self) -> None:
        record = dict(BASE_RECORD)
        record["quote_snippet"] = ""
        written = self.gateway.write_pending_record(record, PAPER)
        verdict = self.gateway.submit_review_verdict(
            written["record_id"], "verified", "worker-3", notes="trying to bypass"
        )
        self.assertFalse(verdict["accepted"])
        self.assertEqual(verdict["verdict"], "rejected")
        self.assertTrue(verdict["gate"]["reasons"])
        self.assertEqual(self.gateway.read_pending_records()["count"], 0)


class KnowledgePackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name)
        self.contract = contract_dict()
        self.db_path = make_database(self.directory, self.contract)
        self.gateway = pepforge_db_mcp.DatabaseGateway(self.db_path, contract=self.contract)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_package_contains_only_verified_records(self) -> None:
        verified = self.gateway.write_pending_record(dict(BASE_RECORD), PAPER)
        self.gateway.submit_review_verdict(
            verified["record_id"], "verified", "worker-3", notes="checked"
        )
        pending_record = dict(BASE_RECORD)
        pending_record.update(
            {
                "paper_id": "pmid:99999999",
                "pmid": "99999999",
                "doi": None,
                "entity_name_raw": "KRK peptide",
                "sequence": "KRK",
                "value_raw": "16 uM",
                "quote_snippet": "KRK peptide gave MIC = 16 uM against S. aureus",
            }
        )
        pending_paper = {
            "paper_id": "pmid:99999999",
            "pmid": "99999999",
            "text": "KRK peptide gave MIC = 16 uM against S. aureus.",
        }
        self.gateway.write_pending_record(pending_record, pending_paper)

        dist = self.directory / "dist"
        manifest = package_knowledge.package_knowledge(
            "Test AMP", self.db_path, self.contract, dist,
            template_path=MCP_DIR / "knowledge_mcp_template.py",
        )
        package_dir = Path(manifest["package_path"])
        self.assertTrue((package_dir / "SKILL.md").is_file())
        self.assertTrue((package_dir / manifest["database"]).is_file())
        self.assertTrue((package_dir / "scripts" / "knowledge_mcp_template.py").is_file())
        self.assertTrue(manifest["read_only"])
        self.assertEqual(manifest["counts"]["verified_records"], 1)

        skill_text = (package_dir / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("name: test-amp-agent", skill_text)
        self.assertIn("read-only", skill_text.lower())
        self.assertIn("query_verified_sql", skill_text)

        report = package_knowledge.verify_package(package_dir)
        self.assertEqual(report["status"], "verified", report["issues"])
        self.assertEqual(report["non_verified_records"], 0)
        self.assertEqual(report["canonical_peptides"], 1)

        snapshot = db_compiler.connect(package_dir / manifest["database"], readonly=True)
        try:
            rows = snapshot.execute(
                "SELECT status, COUNT(*) FROM paper_entity_records GROUP BY status"
            ).fetchall()
        finally:
            snapshot.close()
        self.assertEqual([(row[0], row[1]) for row in rows], [("verified", 1)])

        # The source database keeps both records; packaging never mutates it.
        source = db_compiler.connect(self.db_path)
        try:
            total = source.execute("SELECT COUNT(*) FROM paper_entity_records").fetchone()[0]
        finally:
            source.close()
        self.assertEqual(total, 2)


class SearchGatewayTests(unittest.TestCase):
    def test_check_dialect_and_validate_writes_audit_log(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            audit_path = Path(td) / "search_audit.jsonl"
            gateway = pepforge_search_mcp.SearchGateway(audit_log=audit_path)
            dialect = gateway.check_search_dialect('"LL-37"[tiab] AND biofilm[tiab]', "pubmed")
            self.assertTrue(dialect["dialect_valid"])
            self.assertEqual(dialect["source"], "ncbi")

            mock_esearch = {
                "esearchresult": {
                    "count": "243",
                    "idlist": ["29321257"],
                    "querytranslation": '"LL-37"[Title/Abstract] AND "biofilm"[Title/Abstract]',
                }
            }
            with mock.patch.object(search_fetch.Fetcher, "fetch_json", return_value=mock_esearch):
                res = gateway.validate_search_query('"LL-37"[tiab] AND biofilm[tiab]', source="pubmed")
            self.assertTrue(res["valid"])
            self.assertEqual(res["hit_count"], 243)
            self.assertTrue(audit_path.is_file())
            events = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["tool"], "validate_search_query")
            self.assertEqual(events[0]["hit_count"], 243)


if __name__ == "__main__":
    unittest.main()
