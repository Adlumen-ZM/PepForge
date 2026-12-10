"""Offline unit and integration tests for the host-only evaluation package.

All run artifacts, databases, and reports are synthetic and live inside
``TemporaryDirectory`` instances.  The repository's sealed benchmark data and
matrix CSV are read-only inputs to these tests.
"""

from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Callable, Sequence
from unittest.mock import patch

from eval import (
    common,
    eval_extraction as extraction,
    eval_field_importance as field_importance,
    eval_retrieval as retrieval,
    export_errors,
    run_matrix,
)


ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "benchmarks"
DEV_GOLD = BENCHMARKS / "dev_5" / "gold_standard.json"
KNOWLEDGE_QUERIES = BENCHMARKS / "knowledge_queries_50.json"
SAMPLE_QUERIES = BENCHMARKS / "retrieval_pool" / "sample_queries.json"
SAMPLE_POOL = BENCHMARKS / "retrieval_pool" / "sample_pool.json"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _csv_cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return value


def _write_records_csv(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    default_columns = [
        "record_id",
        "paper_id",
        "sequence_normalized",
        "metric_name",
        "value_op",
        "value_numeric",
        "value_canonical",
        "metric_unit",
        "metric_unit_canonical",
        "target_substrate",
        "status",
        "s_rev",
    ]
    columns = list(default_columns)
    for record in records:
        for key in sorted(record):
            if key not in columns:
                columns.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow({key: _csv_cell(record.get(key)) for key in columns})


def _make_run(
    run_dir: Path,
    verified: Sequence[dict[str, Any]],
    *,
    all_records: Sequence[dict[str, Any]] | None = None,
    candidates: int = 2,
    screened: int = 1,
    traces: Sequence[dict[str, Any]] | None = None,
    usage: dict[str, Any] | None = None,
    paper_results: Sequence[dict[str, Any]] | None = None,
    status: str = "completed",
) -> Path:
    """Create a complete JSON/CSV export-style synthetic run bundle."""

    run_dir.mkdir(parents=True, exist_ok=True)
    exported_all = list(all_records if all_records is not None else verified)
    _write_json(
        run_dir / "run_meta.json",
        {
            "run_id": run_dir.name,
            "status": status,
            "counts": {
                "verified_records": len(verified),
                "parsed_papers": screened,
            },
            "usage": usage
            or {
                "uncached_input_tokens": 20,
                "cached_input_tokens": 10,
                "output_tokens": 5,
                "calls": 1,
                "turns": 1,
                "tool_calls": 2,
                "cost_usd": 0.35,
                "duration_sec": 7.0,
            },
            "paper_results": list(paper_results or []),
        },
    )
    _write_json(
        run_dir / "resolved_config.json",
        {
            "experiment": {"name": "synthetic_eval"},
            "backend": {"kind": "offline", "model": "synthetic-model"},
            "docker": {"profile": "pepforge"},
            "ablation": {"contract_source": "synthetic_contract"},
        },
    )
    _write_json(
        run_dir / "contract.json",
        {
            "contract_source": "synthetic_contract",
            "unit_factors": {"nM": 0.001, "uM": 1.0},
            "canonical_units": {"nM": "uM", "uM": "uM"},
        },
    )
    _write_json(
        run_dir / "candidates.json",
        {"papers": [{"paper_id": f"p-candidate-{index}"} for index in range(candidates)]},
    )
    _write_json(
        run_dir / "screened.json",
        {"papers": [{"paper_id": f"p-screened-{index}"} for index in range(screened)]},
    )
    _write_json(
        run_dir / "exports" / "results.json",
        {
            "counts": {
                "verified": len(verified),
                "total": len(exported_all),
            }
        },
    )
    _write_records_csv(run_dir / "exports" / "verified_records.csv", verified)
    _write_records_csv(run_dir / "exports" / "all_records.csv", exported_all)
    _write_jsonl(
        run_dir / "traces" / "pipeline.jsonl",
        traces
        or [
            {
                "event": "agent_call",
                "stage": "t4_extract",
                "success": True,
                "query": "synthetic offline query",
            }
        ],
    )
    return run_dir


def _synthetic_record(
    record_id: str = "r1",
    paper_id: str = "p1",
    *,
    value: float = 1.0,
    unit: str = "uM",
    target: str = "synthetic target",
    status: str = "verified",
) -> dict[str, Any]:
    return {
        "record_id": record_id,
        "paper_id": paper_id,
        "entity_name_raw": "Synthetic peptide",
        "sequence_normalized": "AKR",
        "metric_name": "minimum_inhibitory_concentration",
        "assay_category": "activity",
        "value_op": "eq",
        "value_numeric": value,
        "value_canonical": value,
        "metric_unit": unit,
        "metric_unit_canonical": unit,
        "target_substrate": target,
        "quote_snippet": "SYNTHETIC evidence only",
        "status": status,
        "s_rev": 0.9 if status == "verified" else 0.1,
    }


def _make_sqlite_run(
    run_dir: Path,
    records: Sequence[dict[str, Any]],
    *,
    review_logs: Sequence[dict[str, Any]] = (),
    traces: Sequence[dict[str, Any]] = (),
    run_meta: dict[str, Any] | None = None,
) -> Path:
    """Create a run with no exports, forcing the readonly SQLite fallback."""

    run_dir.mkdir(parents=True, exist_ok=True)
    verified = [record for record in records if record.get("status") == "verified"]
    _write_json(
        run_dir / "run_meta.json",
        run_meta
        or {
            "run_id": run_dir.name,
            "status": "completed",
            "counts": {"verified_records": len(verified), "parsed_papers": 1},
        },
    )
    _write_json(
        run_dir / "resolved_config.json",
        {
            "experiment": {"name": "sqlite_fallback"},
            "backend": {"kind": "offline", "model": "synthetic-model"},
            "docker": {"profile": "pepforge"},
        },
    )
    _write_json(run_dir / "contract.json", {})
    _write_json(run_dir / "candidates.json", {"papers": [{"paper_id": "p1"}]})
    _write_json(run_dir / "screened.json", {"papers": [{"paper_id": "p1"}]})
    _write_jsonl(run_dir / "traces" / "pipeline.jsonl", traces)

    connection = sqlite3.connect(run_dir / "pepforge.sqlite")
    try:
        connection.executescript(
            """
            CREATE TABLE paper_entity_records (
                record_id TEXT PRIMARY KEY,
                paper_id TEXT,
                sequence_normalized TEXT,
                metric_name TEXT,
                value_op TEXT,
                value_numeric REAL,
                value_canonical REAL,
                metric_unit TEXT,
                metric_unit_canonical TEXT,
                target_substrate TEXT,
                quote_snippet TEXT,
                status TEXT,
                s_rev REAL,
                verdict_reason TEXT,
                payload_json TEXT
            );
            CREATE TABLE papers (paper_id TEXT PRIMARY KEY, title TEXT);
            CREATE TABLE review_logs (
                review_id TEXT,
                created_at TEXT,
                record_id TEXT,
                paper_id TEXT,
                verdict TEXT,
                notes TEXT,
                feedback_json TEXT,
                s_rev REAL,
                reviewer TEXT,
                rubric_version TEXT
            );
            CREATE TABLE entity_components (
                record_id TEXT,
                component_index INTEGER,
                component_type TEXT,
                component_value TEXT
            );
            CREATE TABLE evidences (
                record_id TEXT,
                evidence_id TEXT,
                quote_snippet TEXT
            );
            """
        )
        record_columns = (
            "record_id",
            "paper_id",
            "sequence_normalized",
            "metric_name",
            "value_op",
            "value_numeric",
            "value_canonical",
            "metric_unit",
            "metric_unit_canonical",
            "target_substrate",
            "quote_snippet",
            "status",
            "s_rev",
            "verdict_reason",
            "payload_json",
        )
        for record in records:
            values = dict(record)
            values["payload_json"] = json.dumps(record.get("payload", {}))
            connection.execute(
                "INSERT INTO paper_entity_records (%s) VALUES (%s)"
                % (",".join(record_columns), ",".join("?" for _ in record_columns)),
                tuple(values.get(column) for column in record_columns),
            )
            connection.execute(
                "INSERT OR IGNORE INTO papers (paper_id, title) VALUES (?, ?)",
                (record.get("paper_id"), "Synthetic paper"),
            )
        review_columns = (
            "review_id",
            "created_at",
            "record_id",
            "paper_id",
            "verdict",
            "notes",
            "feedback_json",
            "s_rev",
            "reviewer",
            "rubric_version",
        )
        for log in review_logs:
            connection.execute(
                "INSERT INTO review_logs (%s) VALUES (%s)"
                % (",".join(review_columns), ",".join("?" for _ in review_columns)),
                tuple(log.get(column) for column in review_columns),
            )
        connection.commit()
    finally:
        connection.close()
    return run_dir


def _call_cli(main: Callable[[Sequence[str]], int], argv: Sequence[str]) -> tuple[int, str]:
    output = io.StringIO()
    with redirect_stdout(output):
        return_code = main(argv)
    return return_code, output.getvalue()


class CommonTests(unittest.TestCase):
    def test_normalization_helpers(self) -> None:
        self.assertEqual(common.normalize_sequence(None), "")
        self.assertEqual(common.normalize_sequence("Ac-aKr-NH2"), "AKR")
        self.assertEqual(common.normalize_sequence("AKR (amidation)"), "AKR")
        self.assertEqual(common.normalize_text(" <b>Hello</b>\u00ad\n WORLD "), "hello world")
        self.assertEqual(common.normalize_text(None), "")
        for raw, expected in (("=", "eq"), ("<=", "le"), ("~", "approx"), ("ge", "ge")):
            with self.subTest(raw=raw):
                self.assertEqual(common.normalize_operator(raw), expected)
        self.assertIsNone(common.normalize_operator(None))
        self.assertIsNone(common.normalize_operator("unsupported"))

    def test_informative_value_missing_and_explicit_absence(self) -> None:
        missing = (None, "", "not_reported", "unclear", {"status": "not_reported"})
        for value in missing:
            with self.subTest(value=value):
                self.assertFalse(common.is_informative_value(value))
        informative = ("none", 0, False, {"status": "present", "value": 5})
        for value in informative:
            with self.subTest(value=value):
                self.assertTrue(common.is_informative_value(value))
        self.assertFalse(common.is_informative_value("none", none_is_informative=False))
        self.assertFalse(common.is_informative_value({"value": "unknown"}))

    def test_builtin_unit_conversions_and_incompatible_dimensions(self) -> None:
        self.assertAlmostEqual(common.convert_unit_value(1000, "nM", "uM"), 1.0)
        self.assertAlmostEqual(common.convert_unit_value(2, "mg/L", "ug/mL"), 2.0)
        self.assertEqual(common.unit_dimension("uM"), "molar")
        self.assertEqual(common.unit_dimension("ng/mL"), "mass_concentration")
        self.assertIsNone(common.convert_unit_value(1, "uM", "ng/mL"))
        self.assertIsNone(common.convert_unit_value("not numeric", "nM", "uM"))

    def test_contract_unit_factors_and_canonical_mapping(self) -> None:
        contract = {
            "unit_factors": {"nM": 0.001, "uM": 1.0, "dose_a": 2.0, "dose_b": 4.0},
            "canonical_units": {
                "nM": "uM",
                "uM": "uM",
                "dose_a": "dose_base",
                "dose_b": "dose_base",
            },
        }
        self.assertAlmostEqual(common.convert_unit_value(1000, "nM", "uM", contract), 1.0)
        self.assertAlmostEqual(common.convert_unit_value(3, "dose_a", "dose_b", contract), 1.5)
        self.assertIsNone(common.convert_unit_value(3, "dose_a", "dose_b"))

    def test_pearson_spearman_and_ols(self) -> None:
        self.assertAlmostEqual(common.pearson_r([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(common.pearson_r([1, 2, 3], [6, 4, 2]), -1.0)
        self.assertAlmostEqual(common.spearman_rho([1, 1, 2, 3], [10, 10, 20, 30]), 1.0)
        self.assertAlmostEqual(common.spearman_rho([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertIsNone(common.pearson_r([1, 1], [1, 2]))
        self.assertIsNone(common.spearman_rho([1], [1]))
        self.assertAlmostEqual(common.ols_slope([0, 1, 2, 3], [1, 3, 5, 7]), 2.0)
        intercept, slope = common.ols_fit([0, 1, 2], [3, 5, 7])
        self.assertAlmostEqual(intercept, 3.0)
        self.assertAlmostEqual(slope, 2.0)
        self.assertIsNone(common.ols_slope([1, 1], [2, 3]))

    def test_tie_aware_roc_auc_and_degenerate_labels(self) -> None:
        self.assertEqual(common.roc_auc([0, 1], [0.5, 0.5]), 0.5)
        self.assertEqual(common.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(common.roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertIsNone(common.roc_auc([1, 1], [0.2, 0.8]))
        self.assertIsNone(common.roc_auc([], []))

    def test_redact_text_and_recursive_payload(self) -> None:
        secret = "offline-secret-value"
        self.assertEqual(common.redact_text(secret, [secret]), "***REDACTED***")
        original = {
            "message": f"prefix {secret} suffix",
            "nested": [secret, {"other": 7}],
            "empty_secret": "safe",
        }
        redacted = common.redact_payload(original, [secret, ""])
        self.assertNotIn(secret, json.dumps(redacted))
        self.assertEqual(redacted["nested"][1]["other"], 7)
        self.assertEqual(redacted["empty_secret"], "safe")
        self.assertIn(secret, original["message"], "redaction must not mutate its input")

    def test_load_run_bundle_from_json_and_csv_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "exports-run"
            record = _synthetic_record(value=12.5)
            _make_run(run_dir, [record], candidates=4, screened=2)
            bundle = common.load_run_bundle(run_dir)
            self.assertEqual(bundle["run_id"] if "run_id" in bundle else bundle["run_meta"]["run_id"], run_dir.name)
            self.assertEqual(len(bundle["candidate_papers"]), 4)
            self.assertEqual(len(bundle["screened_papers"]), 2)
            self.assertEqual(bundle["sources"]["exports"], "file")
            self.assertEqual(bundle["sources"]["candidates"], "file")
            self.assertEqual(len(bundle["verified_records"]), 1)
            self.assertEqual(bundle["verified_records"][0]["value_numeric"], 12.5)
            self.assertEqual(bundle["results"]["counts"]["verified"], 1)
            self.assertEqual(bundle["missing"], [])

    def test_load_run_bundle_readonly_sqlite_fallback_without_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "sqlite-run"
            records = [
                _synthetic_record("verified", "p1", status="verified"),
                _synthetic_record("rejected", "p2", status="rejected"),
            ]
            _make_sqlite_run(
                run_dir,
                records,
                review_logs=[
                    {
                        "review_id": "review1",
                        "created_at": "2025-01-01T00:00:00Z",
                        "record_id": "rejected",
                        "paper_id": "p2",
                        "verdict": "rejected",
                        "notes": "synthetic rejection",
                    }
                ],
            )
            self.assertFalse((run_dir / "exports").exists())
            bundle = common.load_run_bundle(run_dir)
            self.assertEqual(bundle["sources"]["exports"], "sqlite")
            self.assertEqual(len(bundle["verified_records"]), 1)
            self.assertEqual(len(bundle["all_records"]), 2)
            self.assertEqual(len(bundle["review_logs"]), 1)
            self.assertEqual(bundle["review_logs"][0]["notes"], "synthetic rejection")
            self.assertEqual(bundle["results"]["source"], "sqlite")
            with self.assertRaises(ValueError):
                common.load_readonly_rows(
                    run_dir / "pepforge.sqlite", "DELETE FROM paper_entity_records"
                )


class RetrievalEvalTests(unittest.TestCase):
    def test_compute_svr_synthetic_edge_cases(self) -> None:
        rows = [
            "SELECT 1",
            "   ",
            {"success": True},
            {"success": False},
            {"status": "completed"},
            {"error": "bad syntax", "query": "nonempty"},
            {"results": [{"id": 1}]},
        ]
        breakdown = retrieval.svr_breakdown(rows)
        self.assertEqual(breakdown["valid_queries"], 4)
        self.assertEqual(breakdown["total_generated"], 7)
        self.assertAlmostEqual(retrieval.compute_svr(rows), 4 / 7)
        self.assertEqual(retrieval.compute_svr({"valid": 3, "total": 4}), 0.75)
        self.assertIsNone(retrieval.compute_svr([]))
        self.assertIsNone(retrieval.compute_svr(0))
        self.assertEqual(retrieval.compute_svr(3), 1.0)

    def test_compute_svr_on_sample_query_benchmark(self) -> None:
        payload = _read_json(SAMPLE_QUERIES)
        self.assertTrue(payload["synthetic"])
        self.assertEqual(len(payload["queries"]), 12)
        expected_valid = sum(bool(query["syntax_valid"]) for query in payload["queries"])
        adapted = [
            {"valid": query["syntax_valid"], "query": query["query"]}
            for query in payload["queries"]
        ]
        self.assertEqual(expected_valid, 6)
        self.assertEqual(retrieval.svr_breakdown(adapted)["valid_queries"], expected_valid)
        self.assertEqual(retrieval.compute_svr(adapted), 0.5)

    def test_compute_retrieval_metrics_synthetic_confusion_and_fbeta(self) -> None:
        metrics = retrieval.compute_retrieval_metrics(
            ["a", "b", "c"], ["a", "d"], ["a", "b", "c", "d", "e", "f"]
        )
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]), (1, 2, 2, 1))
        self.assertAlmostEqual(metrics["precision"], 1 / 3)
        self.assertAlmostEqual(metrics["recall"], 1 / 2)
        self.assertAlmostEqual(metrics["f2"], 5 / 11)
        self.assertAlmostEqual(metrics["f3"], 10 / 21)
        self.assertAlmostEqual(metrics["nnr"], 3.0)
        self.assertIsNone(retrieval.compute_retrieval_metrics([], ["a"])["nnr"])

    def test_compute_retrieval_metrics_on_sample_pool_benchmark(self) -> None:
        payload = _read_json(SAMPLE_POOL)
        records = payload["records"]
        predicted = [row["id"] for row in records if row["predicted_relevant"]]
        gold = [row["id"] for row in records if row["relevant"]]
        pool = [row["id"] for row in records]
        metrics = retrieval.compute_retrieval_metrics(predicted, gold, pool)
        expected = payload["expected_confusion"]
        self.assertEqual(
            {key.upper(): metrics[key] for key in ("tp", "fp", "tn", "fn")}, expected
        )
        precision, recall = 19 / 22, 19 / 20
        self.assertAlmostEqual(metrics["precision"], precision)
        self.assertAlmostEqual(metrics["recall"], recall)
        self.assertAlmostEqual(metrics["f2"], 5 * precision * recall / (4 * precision + recall))
        self.assertAlmostEqual(metrics["f3"], 10 * precision * recall / (9 * precision + recall))
        self.assertAlmostEqual(metrics["nnr"], 22 / 19)

    def test_compute_wss_at_recall_from_counts_and_binary_records(self) -> None:
        # Cohen et al. (2006): (TN + FN) / N - (1 - target recall).
        counts = retrieval.compute_wss_at_recall(
            {"tp": 19, "fp": 3, "tn": 7, "fn": 1}, target_recall=0.95
        )
        self.assertEqual(counts["mode"], "counts")
        self.assertAlmostEqual(counts["wss"], 8 / 30 - 0.05)
        binary_rows = [
            {"pred": True, "gold": True},
            {"pred": True, "gold": False},
            {"pred": False, "gold": False},
            {"pred": False, "gold": True},
        ]
        binary = retrieval.compute_wss_at_recall(binary_rows, target_recall=0.95)
        self.assertEqual(binary["mode"], "binary")
        self.assertEqual((binary["tp"], binary["fp"], binary["tn"], binary["fn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(binary["wss_at_recall"], 2 / 4 - 0.05)

    def test_compute_wss_at_recall_ranked_score_sweep_and_ties(self) -> None:
        ranked_rows = [
            {"score": 0.99, "gold": True},
            {"score": 0.89, "gold": False},
            {"score": 0.79, "gold": True},
            {"score": 0.69, "gold": False},
            {"score": 0.59, "gold": True},
            {"score": 0.49, "gold": False},
            {"score": 0.39, "gold": True},
            {"score": 0.29, "gold": False},
        ]
        result = retrieval.compute_wss_at_recall(ranked_rows, target_recall=0.75)
        self.assertEqual(result["mode"], "ranked")
        self.assertEqual((result["tp"], result["fp"], result["tn"], result["fn"]), (3, 2, 2, 1))
        self.assertEqual(result["cutoff"], 0.59)
        self.assertAlmostEqual(result["recall"], 0.75)
        self.assertAlmostEqual(result["wss"], 3 / 8 - 0.25)
        tied = retrieval.compute_wss_at_recall(
            {
                "scores": [0.8, 0.5, 0.5, 0.2],
                "labels": [1, 0, 1, 0],
            },
            target_recall=0.75,
        )
        self.assertEqual(tied["cutoff"], 0.5, "the entire tied group is included at the cutoff")
        self.assertEqual((tied["tp"], tied["fp"], tied["tn"], tied["fn"]), (2, 1, 1, 0))
        self.assertEqual(tied["n"], 4)

    def test_compute_wss_at_recall_on_sample_pool(self) -> None:
        rows = _read_json(SAMPLE_POOL)["records"]
        ranked = [{"score": row["screen_score"], "gold": row["relevant"]} for row in rows]
        result = retrieval.compute_wss_at_recall(ranked, target_recall=0.95)
        self.assertEqual((result["tp"], result["fp"], result["tn"], result["fn"]), (19, 7, 3, 1))
        self.assertEqual(result["cutoff"], 0.74)
        self.assertAlmostEqual(result["recall"], 0.95)
        self.assertAlmostEqual(result["wss"], 4 / 30 - 0.05)

        binary = [
            {"pred": row["predicted_relevant"], "gold": row["relevant"]}
            for row in rows
        ]
        bin_result = retrieval.compute_wss_at_recall(binary, target_recall=0.95)
        self.assertEqual((bin_result["tp"], bin_result["fp"], bin_result["tn"], bin_result["fn"]), (19, 3, 7, 1))
        self.assertAlmostEqual(bin_result["wss"], 8 / 30 - 0.05)

    def test_compute_downstream_pool_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            verified = [
                _synthetic_record("r1", "p1"),
                _synthetic_record("r2", "p1"),
                _synthetic_record("r3", "p2"),
                _synthetic_record("r4", "p2"),
                _synthetic_record("r5", "p2"),
            ]
            run_dir = _make_run(Path(tmp_dir) / "pool", verified, candidates=10, screened=4)
            metrics = retrieval.compute_downstream_pool_metrics(run_dir)
            self.assertEqual(metrics["n_cand"], 10)
            self.assertEqual(metrics["n_ver"], 5)
            self.assertEqual(metrics["n_eff"], 2)
            self.assertEqual(metrics["vrpp"], 2.5)
            self.assertEqual(metrics["ephr"], 0.2)
            self.assertEqual(metrics["n_screened"], 4)
            self.assertEqual(metrics["n_parsed"], 4)

    def test_compute_pareto_frontier(self) -> None:
        points = [
            {"name": "dominated-low", "ephr": 0.3, "n_cand": 80},
            {"name": "front-right", "ephr": 0.4, "n_cand": 120},
            {"name": "front-left", "ephr": 0.5, "n_cand": 100},
            {"name": "dominated-same-x", "ephr": 0.5, "n_cand": 90},
            {"ephr": 0.4, "n_cand": 120},
        ]
        frontier = retrieval.compute_pareto_frontier(points)
        self.assertEqual([(row["ephr"], row["n_cand"]) for row in frontier], [(0.4, 120), (0.5, 100)])
        self.assertTrue(all(row["dominated"] is False for row in frontier))
        self.assertEqual(frontier[0]["name"], "front-right")

    def test_correlate_upstream_downstream(self) -> None:
        rows = [
            {"f2": 0.2, "nnr": 5, "ephr": 0.1, "vrpp": 4},
            {"f2": 0.4, "nnr": 3, "ephr": 0.3, "vrpp": 2},
            {"f2": 0.6, "nnr": 1, "ephr": 0.5, "vrpp": 0},
            {"f2": None, "nnr": 99, "ephr": None, "vrpp": None},
        ]
        result = retrieval.correlate_upstream_downstream(rows)
        self.assertEqual(result["n_rows"], 4)
        for pair in result["pairs"].values():
            self.assertEqual(pair["n"], 3)
        self.assertAlmostEqual(result["pairs"]["f2_ephr"]["pearson"], 1.0)
        self.assertAlmostEqual(result["pairs"]["f2_ephr"]["spearman"], 1.0)
        self.assertAlmostEqual(result["pairs"]["f2_vrpp"]["pearson"], -1.0)
        self.assertAlmostEqual(result["pairs"]["nnr_ephr"]["spearman"], -1.0)
        self.assertAlmostEqual(result["pairs"]["nnr_vrpp"]["pearson"], 1.0)


class ExtractionEvalTests(unittest.TestCase):
    def test_match_records_is_one_to_one_and_penalizes_duplicates(self) -> None:
        gold = [_synthetic_record("gold", "p1", value=1.0)]
        far_duplicate = _synthetic_record("duplicate", "p1", value=10.0)
        accurate = _synthetic_record("accurate", "p1", value=1.0)
        matching = extraction.match_records([far_duplicate, accurate], gold)
        self.assertEqual(matching["tp"], 1)
        self.assertEqual(matching["fp"], 1)
        self.assertEqual(matching["fn"], 0)
        self.assertEqual(matching["matched"][0]["pred"]["record_id"], "accurate")
        self.assertEqual(matching["unmatched_pred"][0]["record_id"], "duplicate")
        self.assertEqual(matching["precision"], 0.5)
        self.assertEqual(matching["recall"], 1.0)
        self.assertAlmostEqual(matching["f1"], 2 / 3)

    def test_compute_ncns_five_tuple_strict_and_relaxed_conversion(self) -> None:
        predicted = _synthetic_record("pred", "p1", value=1000.0, unit="nM")
        gold = _synthetic_record("gold", "p1", value=1.0, unit="uM")
        contract = {
            "unit_factors": {"nM": 0.001, "uM": 1.0},
            "canonical_units": {"nM": "uM", "uM": "uM"},
        }
        matching = extraction.match_records([predicted], [gold], contract, value_rel_tol=0.01)
        self.assertEqual(matching["tp"], 1)
        ncns = extraction.compute_ncns(matching, contract, value_rel_tol=0.01)
        self.assertEqual(ncns["n_pairs"], 1)
        self.assertEqual(ncns["ncns_strict"], 0.0)
        self.assertEqual(ncns["ncns_relaxed"], 1.0)
        self.assertEqual(ncns["strict_count"], 0)
        self.assertEqual(ncns["relaxed_count"], 1)
        self.assertEqual(ncns["convertible_count"], 1)
        self.assertEqual(ncns["mismatch_breakdown"]["unit"], 1)
        self.assertEqual(ncns["mismatch_breakdown"]["value"], 0)
        detail = ncns["per_pair"][0]
        self.assertTrue(detail["align"])
        self.assertTrue(detail["op_match"])
        self.assertTrue(detail["unit_convertible"])
        self.assertEqual(detail["mismatches"][0]["reason"], "unit_convertible")

    def test_compute_ncns_detects_other_tuple_mismatches(self) -> None:
        pred = _synthetic_record("pred", "p1", value=2.0, unit="uM", target="target A")
        pred["value_op"] = "lt"
        gold = _synthetic_record("gold", "p1", value=1.0, unit="ng/mL", target="target B")
        result = extraction.compute_ncns([{"pred": pred, "gold": gold}], value_rel_tol=0.01)
        self.assertEqual(result["ncns_strict"], 0.0)
        self.assertEqual(result["ncns_relaxed"], 0.0)
        self.assertEqual(result["mismatch_breakdown"]["target"], 1)
        self.assertEqual(result["mismatch_breakdown"]["op"], 1)
        self.assertEqual(result["mismatch_breakdown"]["unit"], 1)
        self.assertEqual(result["mismatch_breakdown"]["value"], 1)
        self.assertIsNone(extraction.compute_ncns([])["ncns_strict"])

    def test_compute_review_calibration_spearman_auroc_and_skipping(self) -> None:
        rows = [
            {"s_rev": 0.1, "y": 0.0},
            {"s_rev": 0.4, "y": 0.25},
            {"s_rev": 0.6, "y": 0.75},
            {"s_rev": 0.9, "y": 1.0},
            {"s_rev": 0.99, "status": "pending"},
        ]
        result = extraction.compute_review_calibration(rows, label_threshold=0.5)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["positives"], 2)
        self.assertEqual(result["negatives"], 2)
        self.assertAlmostEqual(result["spearman"], 1.0)
        self.assertAlmostEqual(result["auroc"], 1.0)
        tied = extraction.compute_review_calibration(
            [{"s_rev": 0.5, "verified": False}, {"s_rev": 0.5, "verified": True}]
        )
        self.assertEqual(tied["auroc"], 0.5)
        self.assertIsNone(tied["spearman"])
        self.assertIsNone(extraction.compute_review_calibration([{"s_rev": 0.1, "y": 0}])["auroc"])

    def test_compute_long_horizon_drift_constant_and_degrading(self) -> None:
        constant = extraction.compute_long_horizon_drift([0.9] * 10, window_k=3)
        self.assertEqual(constant["n"], 10)
        self.assertAlmostEqual(constant["beta_drift"], 0.0)
        self.assertAlmostEqual(constant["delta_q"], 0.0)
        self.assertEqual(constant["q_tilde"], [0.9] * 10)
        self.assertAlmostEqual(constant["Q_bar_n"], 0.9)

        scores = [1.0 - 0.05 * index for index in range(10)]
        degrading = extraction.compute_long_horizon_drift(scores, window_k=3)
        self.assertLess(degrading["beta_drift"], 0.0)
        self.assertLess(degrading["delta_q"], 0.0)
        self.assertAlmostEqual(degrading["beta_drift"], -0.05)
        self.assertAlmostEqual(degrading["q_tilde"][0], scores[0])
        self.assertAlmostEqual(degrading["q_tilde"][2], sum(scores[:3]) / 3)
        self.assertAlmostEqual(degrading["q_tilde"][-1], sum(scores[-3:]) / 3)
        self.assertEqual(len(degrading["cumulative_mean"]), 10)

    def test_summarize_run_efficiency_tokens_cost_yield_and_stages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            usage = {
                "uncached_input_tokens": 50,
                "cached_input_tokens": 100,
                "cache_creation_input_tokens": 20,
                "output_tokens": 30,
                "reasoning_output_tokens": 10,
                "calls": 4,
                "turns": 8,
                "tool_calls": 6,
                "cost_usd": 1.8,
                "duration_sec": 36.0,
                "by_stage": {
                    "t4_review": {
                        "uncached_input_tokens": 20,
                        "cached_input_tokens": 20,
                        "output_tokens": 10,
                        "calls": 2,
                        "cost_usd": 0.6,
                    },
                    "t4_extract": {
                        "uncached_input_tokens": 30,
                        "cached_input_tokens": 80,
                        "output_tokens": 20,
                        "calls": 2,
                        "cost_usd": 1.2,
                    },
                },
            }
            run_dir = _make_run(
                Path(tmp_dir) / "efficiency",
                [_synthetic_record("r1", "p1"), _synthetic_record("r2", "p2")],
                usage=usage,
            )
            result = extraction.summarize_run_efficiency(run_dir)
            self.assertEqual(result["source"], "run_meta")
            self.assertEqual(result["total_tokens"], 180)
            self.assertEqual(result["input_tokens"], 150)
            self.assertEqual(result["cost_usd"], 1.8)
            self.assertEqual(result["n_verified_records"], 2)
            self.assertEqual(result["n_verified_papers"], 2)
            self.assertEqual(result["tokens_per_verified_record"], 90)
            self.assertEqual(result["cost_per_verified_record"], 0.9)
            self.assertEqual(result["per_verified_record"]["duration_sec"], 18)
            self.assertEqual(result["per_verified_record"]["tool_calls"], 3)
            self.assertEqual(list(result["stages"]), ["t4_extract", "t4_review"])
            self.assertEqual(result["stages"]["t4_extract"]["total_tokens"], 130)
            self.assertEqual(result["stages"]["t4_review"]["cost_usd"], 0.6)

    def test_evaluate_run_extraction_against_dev_gold_verified_and_all(self) -> None:
        gold_records = _read_json(DEV_GOLD)["records"]
        verified = [dict(record, status="verified", s_rev=0.9) for record in gold_records]
        duplicate = dict(verified[0], record_id="rejected-duplicate", status="rejected", s_rev=0.1)
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = _make_run(
                Path(tmp_dir) / "dev-run",
                verified,
                all_records=[*verified, duplicate],
                candidates=5,
                screened=5,
            )
            scored_verified = extraction.evaluate_run_extraction(
                run_dir, DEV_GOLD, pred_source="verified", include_fields=False
            )
            self.assertTrue(scored_verified["gold_available"])
            self.assertEqual(scored_verified["n_gold"], 5)
            self.assertEqual(scored_verified["n_pred"], 5)
            self.assertEqual(scored_verified["record_precision"], 1.0)
            self.assertEqual(scored_verified["record_recall"], 1.0)
            self.assertEqual(scored_verified["record_f1"], 1.0)
            self.assertEqual(scored_verified["ncns_strict"], 1.0)
            self.assertEqual(scored_verified["ncns_relaxed"], 1.0)

            scored_all = extraction.evaluate_run_extraction(
                run_dir, DEV_GOLD, pred_source="all", include_fields=False
            )
            self.assertEqual(scored_all["pred_source"], "all")
            self.assertEqual(scored_all["n_pred"], 6)
            self.assertEqual(scored_all["matching"]["tp"], 5)
            self.assertEqual(scored_all["matching"]["fp"], 1)
            self.assertAlmostEqual(scored_all["record_precision"], 5 / 6)
            self.assertEqual(scored_all["record_recall"], 1.0)
            self.assertLess(scored_all["record_precision"], scored_verified["record_precision"])


class FieldImportanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = field_importance.load_menu_catalog()

    def test_load_menu_catalog_has_48_fields_and_policy_weights(self) -> None:
        self.assertEqual(len(self.catalog["fields"]), 48)
        self.assertEqual(len(self.catalog["field_names"]), 48)
        self.assertEqual(self.catalog["tier_weights"], {1: 1.0, 2: 0.6, 3: 0.3})
        for tier, weight in ((1, 1.0), (2, 0.6), (3, 0.3)):
            with self.subTest(tier=tier):
                self.assertEqual(self.catalog["tiers"][tier]["weight"], weight)
        for name, spec in self.catalog["fields"].items():
            with self.subTest(field=name):
                self.assertEqual(spec["weight"], self.catalog["tier_weights"][spec["tier"]])

    def test_layer1_coverage_and_wic(self) -> None:
        catalog = {
            "fields": {
                "f1": {"tier": 1, "weight": 1.0, "field_type": "categorical"},
                "f2": {"tier": 2, "weight": 0.6, "field_type": "free_text"},
                "f3": {"tier": 3, "weight": 0.3, "field_type": "free_text"},
            }
        }
        records = [
            {"f1": "reported", "f2": 0, "f3": False},
            {"f1": "not_reported", "f2": "not_reported", "f3": None},
            {"f1": "", "f2": "value", "f3": "none"},
        ]
        result = field_importance.compute_coverage_and_wic(records, None, catalog)
        self.assertEqual(result["n_records"], 3)
        self.assertEqual(result["n_fields"], 3)
        self.assertAlmostEqual(result["fields"]["f1"]["coverage"], 1 / 3)
        self.assertAlmostEqual(result["fields"]["f2"]["coverage"], 2 / 3)
        self.assertAlmostEqual(result["fields"]["f3"]["coverage"], 2 / 3)
        expected = ((1 / 3) * 1.0 + (2 / 3) * 0.6 + (2 / 3) * 0.3) / 1.9
        self.assertAlmostEqual(result["wic"], expected)
        self.assertAlmostEqual(result["weighted_information_coverage"], expected)
        self.assertEqual(field_importance.compute_coverage_and_wic([], None, catalog)["wic"], 0.0)

    def test_layer2_constant_and_varied_discrete_fields(self) -> None:
        catalog = {
            "fields": {
                "constant": {"tier": 1, "weight": 1.0, "field_type": "categorical"},
                "discrete": {"tier": 2, "weight": 0.6, "field_type": "categorical"},
            }
        }
        records = [
            {"constant": "same", "discrete": "a" if index % 2 else "b"}
            for index in range(8)
        ]
        result = field_importance.compute_normalized_entropy(records, None, catalog)
        constant = result["fields"]["constant"]
        self.assertEqual(constant["coverage"], 1.0)
        self.assertEqual(constant["h_norm"], 0.0)
        self.assertEqual(constant["i_eff"], 0.0)
        discrete = result["fields"]["discrete"]
        self.assertGreater(discrete["h_norm"], 0.0)
        self.assertAlmostEqual(discrete["h_norm"], 1.0)
        self.assertAlmostEqual(discrete["i_eff"], 1.0)

    def test_layer2_numeric_log10_fd_and_quantile_binning(self) -> None:
        catalog = {
            "fields": {
                "log_values": {"tier": 1, "weight": 1.0, "field_type": "numeric_continuous"},
                "quantile_values": {"tier": 1, "weight": 1.0, "field_type": "numeric_continuous"},
            }
        }
        log_values = [10**index for index in range(8)]
        # Zero IQR forces the quantile fallback; three quantile edges and two
        # occupied bins ensure that this remains a positive-entropy case.
        quantile_values = [0, 1, 1, 1, 1, 1, 1, 2]
        records = [
            {"log_values": log_values[index], "quantile_values": quantile_values[index]}
            for index in range(8)
        ]
        result = field_importance.compute_normalized_entropy(records, None, catalog, bins=4)
        log_row = result["fields"]["log_values"]
        self.assertEqual(log_row["transform"], "log10")
        self.assertIn(log_row["binning"], {"freedman_diaconis", "quantile"})
        self.assertGreater(log_row["h_norm"], 0.0)
        self.assertGreater(log_row["i_eff"], 0.0)
        quantile_row = result["fields"]["quantile_values"]
        self.assertEqual(quantile_row["binning"], "quantile")
        self.assertGreater(quantile_row["h_norm"], 0.0)
        self.assertGreater(quantile_row["i_eff"], 0.0)

    def test_layer3a_sql_query_utility_on_knowledge_benchmark(self) -> None:
        payload = _read_json(KNOWLEDGE_QUERIES)
        result = field_importance.compute_sql_query_utility(
            payload, list(self.catalog["fields"])
        )
        self.assertEqual(result["n_queries"], 50)
        self.assertEqual(result["n_candidates"], 48)
        self.assertEqual(len(result["u_query"]), 48)
        for field in (
            "sequence_normalized",
            "metric_value",
            "metric_unit",
            "target_substrate",
            "quote_snippet",
        ):
            with self.subTest(field=field):
                self.assertGreater(result["fields"][field]["count"], 0)
                self.assertGreater(result["u_query"][field], 0.0)
                self.assertLessEqual(result["u_query"][field], 1.0)

    @staticmethod
    def _ml_catalog() -> dict[str, Any]:
        return {
            "fields": {
                "sequence_length": {"tier": 1, "weight": 1.0, "field_type": "numeric_continuous"},
                "condition_ph": {"tier": 1, "weight": 1.0, "field_type": "numeric_continuous"},
                "metric_value": {"tier": 1, "weight": 1.0, "field_type": "numeric_continuous"},
                "assay_category": {
                    "tier": 1,
                    "weight": 1.0,
                    "field_type": "categorical",
                    "enum": ("negative", "positive"),
                },
            }
        }

    def test_layer3b_regression_is_deterministic_and_normalized(self) -> None:
        records = [
            {
                "sequence_length": index,
                "condition_ph": 6.0 if index % 2 else 8.0,
                "value_canonical": 3.0 * index + (0.25 if index % 2 else 0.0),
            }
            for index in range(1, 17)
        ]
        arguments = dict(
            records=records,
            fields=["sequence_length", "condition_ph"],
            target_field="metric_value",
            repeats=2,
            seed=17,
            catalog=self._ml_catalog(),
            model="ridge",
        )
        first = field_importance.compute_ml_permutation_utility(**arguments)
        second = field_importance.compute_ml_permutation_utility(**arguments)
        self.assertEqual(first, second)
        self.assertEqual(first["target_kind"], "regression")
        self.assertEqual(first["metric"], "mse")
        self.assertEqual(first["backend"], "pure:ridge")
        self.assertEqual(first["seed"], 17)
        self.assertAlmostEqual(sum(first["u_ml"].values()), 1.0)
        self.assertGreater(first["u_ml"]["sequence_length"], 0.0)
        self.assertAlmostEqual(
            sum(row["u_ml"] for row in first["fields"].values()), 1.0
        )

    def test_layer3b_classification_is_deterministic_and_normalized(self) -> None:
        records = [
            {
                "sequence_length": index,
                "condition_ph": 6.0 if index % 2 else 8.0,
                "assay_category": "positive" if index >= 8 else "negative",
            }
            for index in range(1, 17)
        ]
        arguments = dict(
            records=records,
            fields=["sequence_length", "condition_ph"],
            target_field="assay_category",
            repeats=2,
            seed=23,
            catalog=self._ml_catalog(),
            model="stump",
        )
        first = field_importance.compute_ml_permutation_utility(**arguments)
        second = field_importance.compute_ml_permutation_utility(**arguments)
        self.assertEqual(first, second)
        self.assertEqual(first["target_kind"], "classification")
        self.assertEqual(first["metric"], "accuracy")
        self.assertEqual(first["backend"], "pure:stump")
        self.assertEqual(first["classes"], ["negative", "positive"])
        self.assertGreaterEqual(first["baseline_score"], 0.0)
        self.assertLessEqual(first["baseline_score"], 1.0)
        self.assertAlmostEqual(sum(first["u_ml"].values()), 1.0)

    def test_classify_field_diagnostics_all_four_labels(self) -> None:
        rows = [
            {"field": "core", "coverage": 0.95, "i_eff": 0.5},
            {"field": "redundant", "coverage": 0.95, "h_norm": 0.0, "i_eff": 0.0, "u_query": 0.0},
            {"field": "sparse_value", "coverage": 0.3, "u_query": 0.4},
            {"field": "sparse_low", "coverage": 0.2, "i_eff": 0.1, "u_ml": 0.0, "u_query": 0.0},
        ]
        result = field_importance.classify_field_diagnostics(rows)
        self.assertEqual(
            result["by_field"],
            {
                "core": "golden_core",
                "redundant": "pseudo_high_cov_redundant",
                "sparse_value": "high_value_sparse",
                "sparse_low": "low_priority_sparse",
            },
        )
        self.assertEqual(
            result["counts"],
            {
                "golden_core": 1,
                "pseudo_high_cov_redundant": 1,
                "high_value_sparse": 1,
                "low_priority_sparse": 1,
            },
        )


class ErrorExportMatrixAndCliTests(unittest.TestCase):
    def test_error_report_json_markdown_and_secret_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            run_dir = root / "error-run"
            matching_pred = _synthetic_record("matched", "p1", value=1000.0, unit="nM")
            extra_pred = _synthetic_record("extra", "p2", value=2.0)
            rejected = _synthetic_record("rejected", "p4", status="rejected")
            rejected["verdict_reason"] = "unsupported_value"
            traces = [
                {
                    "event": "agent_call",
                    "stage": "t4_extract",
                    "success": False,
                    "paper_id": "p5",
                    "error": "offline-secret-value: request timeout",
                },
                {
                    "event": "agent_call",
                    "stage": "t4_review",
                    "success": False,
                    "paper_id": "p6",
                    "error": "synthetic extraction failure",
                },
                {"event": "agent_call", "stage": "t4_extract", "success": True},
            ]
            _make_sqlite_run(
                run_dir,
                [matching_pred, extra_pred, rejected],
                review_logs=[
                    {
                        "review_id": "review-rejected",
                        "created_at": "2025-01-01T00:00:00Z",
                        "record_id": "rejected",
                        "paper_id": "p4",
                        "verdict": "rejected",
                        "notes": "citation_not_supported",
                        "reviewer": "synthetic-reviewer",
                        "rubric_version": "offline-v1",
                    }
                ],
                traces=traces,
                run_meta={
                    "run_id": "error-run",
                    "status": "completed",
                    "paper_results": [{"paper_id": "p-empty", "total_records": 0}],
                },
            )
            gold_path = root / "gold.json"
            _write_json(
                gold_path,
                {
                    "records": [
                        _synthetic_record("gold-match", "p1", value=1.0, unit="uM"),
                        _synthetic_record("gold-missed", "p3", value=3.0),
                    ]
                },
            )
            # The empty default contract permits ordinary SI nM -> uM conversion.
            with patch.dict(os.environ, {"PEPFORGE_TEST_TOKEN": "offline-secret-value"}):
                report = export_errors.build_error_report(run_dir, gold_path)
                paths = export_errors.write_error_report(report, root / "report")
            self.assertEqual(report["counts"]["missed_golds"], 1)
            self.assertEqual(report["counts"]["over_extractions"], 1)
            self.assertEqual(report["counts"]["ncns_mismatches"], 1)
            self.assertEqual(report["counts"]["rejected_records"], 1)
            self.assertEqual(report["counts"]["review_log_rejections"], 1)
            self.assertEqual(report["counts"]["timeouts"], 1)
            self.assertEqual(report["counts"]["zero_record_papers"], 1)
            self.assertEqual(report["counts"]["extraction_failures"], 3)
            self.assertEqual(report["missed_golds"][0]["record"]["record_id"], "gold-missed")
            self.assertEqual(report["over_extractions"][0]["record"]["record_id"], "extra")
            self.assertIn("unit", report["ncns_mismatches"][0]["components"])
            self.assertEqual(report["rejected_records"][0]["reason"], "unsupported_value")
            self.assertEqual(
                report["review_log_rejections"][0]["reason"], "citation_not_supported"
            )
            self.assertEqual(
                {item["kind"] for item in report["extraction_failures"]},
                {"timeout", "extraction_failure", "zero_record_paper"},
            )
            serialized = json.dumps(report)
            self.assertNotIn("offline-secret-value", serialized)
            self.assertIn("***REDACTED***", serialized)
            json_report = _read_json(Path(paths["json"]))
            markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
            self.assertEqual(json_report["counts"], report["counts"])
            self.assertIn("# PepForge error report", markdown)
            self.assertIn("Missed golds (false negatives)", markdown)
            self.assertIn("NCNS mismatches", markdown)
            self.assertIn("Review-log rejections", markdown)
            self.assertIn("Extraction failures / timeouts", markdown)
            self.assertNotIn("offline-secret-value", markdown)

    def test_load_presets_real_configs(self) -> None:
        presets = run_matrix.load_presets()
        names = [preset["preset"] for preset in presets]
        self.assertGreaterEqual(len(names), 16)
        self.assertEqual(names, sorted(names))
        self.assertIn("b0_pure_api_claude", names)
        self.assertIn("full_codex", names)
        for preset in presets:
            self.assertEqual(preset["path"].suffix, ".yaml")
            self.assertIsInstance(preset["mapping"], dict)
            self.assertTrue(preset["name"])

    def test_git_state_and_check_git_clean(self) -> None:
        def fake_git(root: Path, arguments: Sequence[str]) -> tuple[int, str]:
            if arguments == ["rev-parse", "HEAD"]:
                return 0, "abc123\n"
            if arguments == ["status", "--porcelain"]:
                return 0, " M tests/test_eval.py\n"
            return 1, ""

        with patch("eval.run_matrix._run_git", side_effect=fake_git):
            state = run_matrix.git_state(ROOT)
            self.assertTrue(state["git_available"])
            self.assertTrue(state["dirty"])
            self.assertEqual(state["commit"], "abc123")
            self.assertEqual(state["status"], [" M tests/test_eval.py"])
            with self.assertRaises(RuntimeError):
                run_matrix.check_git_clean(ROOT)
            self.assertTrue(run_matrix.check_git_clean(ROOT, allow_dirty=True)["dirty"])

        with patch("eval.run_matrix._run_git", side_effect=lambda root, args: (0, "abc123\n" if args[0] == "rev-parse" else "")):
            clean = run_matrix.check_git_clean(ROOT)
            self.assertFalse(clean["dirty"])

    def test_assert_no_leak_mounts_windows_and_posix(self) -> None:
        dangerous: list[tuple[str, str]] = []
        windows_root = "D:/Dev/PepForge"
        posix_root = "/srv/PepForge"
        for root in (windows_root, posix_root):
            dangerous.extend(
                [
                    (f"{root}:/workspace:ro", root),
                    (f"{root}/benchmarks:/data:ro", root),
                    (f"{root}/eval:/code:ro", root),
                    (f"{root}/.env:/run/secrets.env:ro", root),
                    (f"{root}/runner:/opt/pepforge/eval/private:ro", root),
                    (f"{root}/runner:/benchmarks:ro", root),
                ]
            )
        for mount, root in dangerous:
            with self.subTest(mount=mount):
                with self.assertRaises(ValueError):
                    run_matrix.assert_no_leak_mounts([mount], repo_root=root)
        for root in (windows_root, posix_root):
            checked = run_matrix.assert_no_leak_mounts(
                [{"source": f"{root}/runner", "target": "/opt/pepforge/runner", "mode": "ro"}],
                repo_root=root,
            )
            self.assertEqual(len(checked), 1)
            self.assertEqual(checked[0]["mode"], "ro")

    def test_build_docker_command_never_exposes_protected_inputs(self) -> None:
        preset_path = ROOT / "configs" / "presets" / "b0_pure_api_claude.yaml"
        config = run_matrix.load_preset_config(preset_path)
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "runs" / "offline"
            command = run_matrix.build_docker_command(
                config,
                preset_path,
                run_dir,
                repo_root=ROOT,
                question="synthetic offline question",
                max_papers=1,
                skip_t6=True,
            )
        rendered = " ".join(command).casefold()
        self.assertEqual(command[:3], ["docker", "run", "--rm"])
        self.assertNotIn("benchmarks", rendered)
        self.assertNotIn("eval", rendered)
        self.assertNotIn(".env", rendered)
        self.assertIn("--security-opt", command)
        self.assertIn("no-new-privileges", command)
        self.assertIn("--auto-approve", command)
        self.assertIn("--skip-t6", command)
        self.assertIn("1", command)

    def test_collect_run_metrics_matches_experiments_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = _make_run(Path(tmp_dir) / "metrics-run", [_synthetic_record()])
            row = run_matrix.collect_run_metrics(
                run_dir,
                preset="synthetic",
                exp_id="synthetic-exp",
                gold_path=None,
                timestamp_utc="2025-01-01T00:00:00Z",
                git={"commit": "abc123", "dirty": False},
            )
            self.assertEqual(tuple(row), run_matrix.EXPERIMENTS_HEADER)
            self.assertEqual(row["exp_id"], "synthetic-exp")
            self.assertEqual(row["preset"], "synthetic")
            self.assertEqual(row["n_cand"], 2)
            self.assertEqual(row["n_ver"], 1)
            self.assertEqual(row["n_eff"], 1)
            self.assertEqual(row["git_commit"], "abc123")
            self.assertFalse(row["git_dirty"])
            self.assertEqual(row["timestamp_utc"], "2025-01-01T00:00:00Z")
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["total_tokens"], 35)

    def test_upsert_experiment_row_is_atomic_idempotent_replace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "matrix" / "experiments.csv"
            first = {"exp_id": "exp-a", "status": "completed", "n_ver": 1}
            second = {"exp_id": "exp-b", "status": "completed", "n_ver": 2}
            appended_a = run_matrix.upsert_experiment_row(path, first)
            appended_b = run_matrix.upsert_experiment_row(path, second)
            self.assertEqual((appended_a["appended"], appended_b["appended"]), (1, 1))
            self.assertEqual(appended_b["rows"], 2)
            replaced = run_matrix.upsert_experiment_row(
                path, {"exp_id": "exp-a", "status": "replaced", "n_ver": 7}
            )
            self.assertEqual(replaced["replaced"], 1)
            self.assertEqual(replaced["appended"], 0)
            self.assertEqual(replaced["rows"], 2)
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(list(reader.fieldnames or []), list(run_matrix.EXPERIMENTS_HEADER))
                rows = list(reader)
            self.assertEqual(len(rows), 2)
            self.assertEqual([row["exp_id"] for row in rows], ["exp-a", "exp-b"])
            by_id = {row["exp_id"]: row for row in rows}
            self.assertEqual(by_id["exp-a"]["status"], "replaced")
            self.assertEqual(by_id["exp-a"]["n_ver"], "7")
            self.assertEqual(by_id["exp-b"]["n_ver"], "2")
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def _cli_fixture(self, root: Path) -> tuple[Path, Path, Path]:
        record = _synthetic_record()
        run_dir = _make_run(root / "cli-run", [record])
        gold_path = root / "cli-gold.json"
        _write_json(gold_path, {"records": [record]})
        queries_path = root / "cli-queries.json"
        _write_json(
            queries_path,
            [
                {
                    "sql": "SELECT sequence_normalized, value_canonical FROM paper_entity_records",
                    "success": True,
                }
            ],
        )
        return run_dir, gold_path, queries_path

    def test_common_cli_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir, _, _ = self._cli_fixture(Path(tmp_dir))
            code, output = _call_cli(common.main, ["--run-dir", str(run_dir), "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertEqual(payload["n_verified"], 1)
        self.assertEqual(payload["n_all"], 1)
        self.assertEqual(payload["status"], "completed")

    def test_eval_retrieval_cli_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir, _, _ = self._cli_fixture(Path(tmp_dir))
            code, output = _call_cli(
                retrieval.main, ["--run-dir", str(run_dir), "--json"]
            )
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertEqual(payload["downstream"]["n_ver"], 1)
        self.assertEqual(payload["downstream"]["n_eff"], 1)
        self.assertIn("svr", payload)

    def test_eval_extraction_cli_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir, gold_path, _ = self._cli_fixture(Path(tmp_dir))
            code, output = _call_cli(
                extraction.main,
                ["--run-dir", str(run_dir), "--gold", str(gold_path), "--json"],
            )
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertTrue(payload["gold_available"])
        self.assertEqual(payload["record_precision"], 1.0)
        self.assertEqual(payload["record_recall"], 1.0)
        self.assertEqual(payload["ncns_strict"], 1.0)

    def test_eval_field_importance_cli_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            run_dir, _, queries_path = self._cli_fixture(root)
            output_path = root / "field-report.json"
            code, output = _call_cli(
                field_importance.main,
                [
                    "--run-dir",
                    str(run_dir),
                    "--queries",
                    str(queries_path),
                    "--repeats",
                    "1",
                    "--out",
                    str(output_path),
                    "--json",
                ],
            )
            self.assertEqual(code, 0)
            payload = json.loads(output)
            self.assertEqual(payload["n_records"], 1)
            self.assertEqual(payload["coverage"]["n_fields"], 48)
            self.assertEqual(payload["sql"]["n_queries"], 1)
            self.assertTrue(output_path.is_file())
            self.assertEqual(_read_json(output_path)["catalog_id"], payload["catalog_id"])

    def test_export_errors_cli_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            run_dir, gold_path, _ = self._cli_fixture(root)
            output_dir = root / "cli-errors"
            code, output = _call_cli(
                export_errors.main,
                [
                    "--run-dir",
                    str(run_dir),
                    "--gold",
                    str(gold_path),
                    "--out-dir",
                    str(output_dir),
                    "--json",
                ],
            )
            self.assertEqual(code, 0)
            payload = json.loads(output)
            self.assertEqual(payload["counts"]["missed_golds"], 0)
            self.assertEqual(payload["counts"]["over_extractions"], 0)
            self.assertTrue((output_dir / "error_report.json").is_file())
            self.assertTrue((output_dir / "error_report.md").is_file())

    def test_run_matrix_cli_main_evaluate_without_append_or_execute(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir, gold_path, _ = self._cli_fixture(Path(tmp_dir))
            code, output = _call_cli(
                run_matrix.main,
                [
                    "--evaluate-run",
                    str(run_dir),
                    "--gold",
                    str(gold_path),
                    "--preset",
                    "synthetic-cli",
                    "--exp-id",
                    "synthetic-cli-exp",
                    "--allow-dirty",
                    "--no-append",
                    "--json",
                ],
            )
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertEqual(payload["row"]["exp_id"], "synthetic-cli-exp")
        self.assertEqual(payload["row"]["preset"], "synthetic-cli")
        self.assertIsNone(payload["upsert"])
        self.assertFalse(payload["git"]["dirty"] is True and not payload["git"]["status"])


class BenchmarkScaffoldTests(unittest.TestCase):
    def test_experiments_csv_header_and_zero_data_rows(self) -> None:
        with (ROOT / "experiments.csv").open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            rows = list(reader)
        self.assertEqual(rows[0], list(run_matrix.EXPERIMENTS_HEADER))
        self.assertEqual(len(rows), 1, "the development matrix must not contain result rows")
        self.assertEqual(sum(1 for row in rows[1:] if any(cell.strip() for cell in row)), 0)

    def test_test_15_selection_and_gold_remain_sealed_and_empty(self) -> None:
        selection = _read_json(BENCHMARKS / "test_15" / "selection.json")
        gold = _read_json(BENCHMARKS / "test_15" / "gold_standard.json")
        for payload in (selection, gold):
            self.assertEqual(payload["split"], "test_15")
            self.assertTrue(payload["sealed"])
            self.assertTrue(payload["host_only"])
        self.assertEqual(selection["papers"], [])
        self.assertEqual(gold["records"], [])
        self.assertEqual(selection["expected_paper_count"], 15)
        self.assertEqual(selection["status"], "awaiting_curated_pmids")
        self.assertEqual(gold["status"], "awaiting_human_curation")

    def test_dev_5_selection_and_gold_are_consistent_synthetic_fixtures(self) -> None:
        selection = _read_json(BENCHMARKS / "dev_5" / "selection.json")
        gold = _read_json(BENCHMARKS / "dev_5" / "gold_standard.json")
        self.assertEqual(selection["split"], "dev_5")
        self.assertEqual(gold["split"], "dev_5")
        self.assertTrue(selection["synthetic"])
        self.assertTrue(gold["synthetic"])
        self.assertTrue(selection["host_only"])
        self.assertTrue(gold["host_only"])
        self.assertEqual(selection["status"], "synthetic_placeholders")
        self.assertEqual(len(selection["papers"]), 5)
        self.assertEqual(len(gold["records"]), 5)
        selected_ids = {
            record_id
            for paper in selection["papers"]
            for record_id in paper["expected_record_ids"]
        }
        gold_ids = {record["record_id"] for record in gold["records"]}
        self.assertEqual(selected_ids, gold_ids)
        self.assertEqual(len(gold_ids), 5)
        papers = {paper["paper_id"]: paper for paper in selection["papers"]}
        for record in gold["records"]:
            with self.subTest(record_id=record["record_id"]):
                self.assertIn(record["paper_id"], papers)
                self.assertIn(record["record_id"], papers[record["paper_id"]]["expected_record_ids"])
                self.assertIn("SYNTHETIC FIXTURE", record["quote_snippet"])
        for paper in selection["papers"]:
            self.assertEqual(paper["curation_state"], "synthetic_placeholder")
            self.assertNotIn("pmid", paper)
            self.assertNotIn("doi", paper)

    def test_all_50_knowledge_queries_execute_against_empty_compiled_schema(self) -> None:
        from skills.pepforge.scripts.db_compiler import build_ddl

        payload = _read_json(KNOWLEDGE_QUERIES)
        queries = payload["queries"]
        self.assertEqual(payload["L"], 50)
        self.assertEqual(len(queries), 50)
        self.assertEqual(len({query["id"] for query in queries}), 50)
        connection = sqlite3.connect(":memory:")
        try:
            connection.executescript(build_ddl({}))
            for query in queries:
                with self.subTest(query_id=query["id"]):
                    self.assertTrue(query["success"])
                    cursor = connection.execute(query["sql"])
                    self.assertIsNotNone(cursor.description)
                    cursor.fetchall()
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
