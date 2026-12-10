"""End-to-end tests for the multi-round T4 review loop, T5 exports and sandbox.

All fixtures are peptide-general and offline.  The suite exercises both the
pure-Python ``DatabaseGateway`` and the deterministic ``db_compiler`` schema
helper, then validates the per-paper sandbox staging guarantees.
"""

from __future__ import annotations

import csv
import inspect
import json
import sqlite3
import stat
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "skills" / "pepforge" / "scripts"
MCP_DIR = ROOT / "skills" / "pepforge" / "mcp"
for _path in (ROOT, SCRIPTS_DIR, MCP_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import db_compiler  # noqa: E402
import pepforge_db_mcp  # noqa: E402
from runner.sandbox import SandboxSession, create_isolated_agent_homes  # noqa: E402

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
GOOD_RECORD: dict = {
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
BAD_UNIT_RECORD: dict = {
    **GOOD_RECORD,
    "value_raw": "8 mg/L",
    "metric_unit": "mg/L",
    "quote_snippet": "A second preparation of Ac-AKR-NH2 gave MIC = 8 mg/L against E. coli",
}
BAD_QUOTE_RECORD: dict = {
    **GOOD_RECORD,
    "quote_snippet": "",
}


def contract_dict() -> dict:
    return {
        "contract_version": "1.0.0-test",
        "topic": "test_peptides",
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


class T4LoopDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name)
        self.contract = contract_dict()
        self.db_path = self.directory / "pepforge.sqlite"
        db_compiler.compile_contract(self.contract, self.db_path)
        self.gateway = pepforge_db_mcp.DatabaseGateway(self.db_path, contract=self.contract)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # -- helpers ---------------------------------------------------------
    def connect(self) -> sqlite3.Connection:
        return db_compiler.connect(self.db_path)

    def status_of(self, record_id: str) -> str:
        connection = self.connect()
        try:
            row = connection.execute(
                "SELECT status FROM paper_entity_records WHERE record_id = ?", (record_id,)
            ).fetchone()
        finally:
            connection.close()
        self.assertIsNotNone(row)
        return str(row["status"])

    def review_logs(self) -> list[dict]:
        connection = self.connect()
        try:
            return [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM review_logs ORDER BY created_at, verdict, review_id"
                ).fetchall()
            ]
        finally:
            connection.close()

    def canonical_sequences(self) -> list[str]:
        connection = db_compiler.connect(self.db_path, readonly=True)
        try:
            return [
                str(row["sequence_normalized"])
                for row in connection.execute(
                    "SELECT sequence_normalized FROM canonical_peptide "
                    "ORDER BY sequence_normalized"
                ).fetchall()
            ]
        finally:
            connection.close()

    # -- schema ----------------------------------------------------------
    def test_ddl_accepts_pending_review_rows(self) -> None:
        ddl = db_compiler.build_ddl(self.contract)
        self.assertIn("CHECK (verdict IN ('pending', 'verified', 'rejected'))", ddl)

    # -- 3-round loop ----------------------------------------------------
    def test_round_one_pending_then_round_two_verified_in_place(self) -> None:
        written = self.gateway.write_pending_record(dict(BAD_QUOTE_RECORD), PAPER)
        record_id = written["record_id"]
        self.assertEqual(written["status"], "pending")

        round_one = self.gateway.submit_review_verdict(
            record_id, "verified", "reviewer-7",
            round_number=1, max_rounds=3,
        )
        self.assertEqual(round_one["status"], "pending")
        self.assertEqual(round_one["verdict"], "pending")
        self.assertFalse(round_one["accepted"])
        self.assertTrue(round_one["needs_retry"])
        self.assertEqual(round_one["round_number"], 1)
        self.assertEqual(round_one["max_rounds"], 3)
        self.assertEqual(self.status_of(record_id), "pending")
        self.assertEqual(self.gateway.read_pending_records()["count"], 1)
        self.assertEqual(len(self.review_logs()), 1)
        self.assertEqual(self.canonical_sequences(), [])

        fixed = self.gateway.write_pending_record(
            dict(GOOD_RECORD), PAPER, record_id=record_id
        )
        self.assertEqual(fixed["record_id"], record_id)
        self.assertEqual(fixed["status"], "pending")
        self.assertAlmostEqual(fixed["s_rev"], 1.0, places=6)
        self.assertEqual(self.gateway.read_pending_records()["count"], 1)

        round_two = self.gateway.submit_review_verdict(
            record_id, "verified", "reviewer-7",
            round_number=2, max_rounds=3,
        )
        self.assertEqual(round_two["status"], "verified")
        self.assertEqual(round_two["verdict"], "verified")
        self.assertTrue(round_two["accepted"])
        self.assertFalse(round_two["needs_retry"])
        self.assertEqual(round_two["round_number"], 2)
        self.assertEqual(round_two["max_rounds"], 3)
        self.assertEqual(self.gateway.read_pending_records()["count"], 0)
        self.assertEqual(self.canonical_sequences(), ["AKR"])
        self.assertEqual(len(self.review_logs()), 2)

    def test_unresolvable_record_rejects_only_on_final_round(self) -> None:
        written = self.gateway.write_pending_record(dict(BAD_UNIT_RECORD), PAPER)
        record_id = written["record_id"]
        self.assertAlmostEqual(written["s_rev"], 0.85, places=6)

        expected = [
            (1, "pending", True),
            (2, "pending", True),
            (3, "rejected", False),
        ]
        for round_number, status, needs_retry in expected:
            # Each extraction round rewrites the same draft id before review.
            rewritten = self.gateway.write_pending_record(
                dict(BAD_UNIT_RECORD), PAPER, record_id=record_id
            )
            self.assertEqual(rewritten["record_id"], record_id)
            verdict = self.gateway.submit_review_verdict(
                record_id, "verified", "reviewer-7",
                round_number=round_number, max_rounds=3,
            )
            self.assertEqual(verdict["status"], status, verdict)
            self.assertEqual(verdict["verdict"], status)
            self.assertEqual(verdict["needs_retry"], needs_retry)
            self.assertEqual(verdict["accepted"], status == "verified")
            self.assertEqual(self.status_of(record_id), status)

        logs = self.review_logs()
        self.assertEqual(len(logs), 3)
        self.assertEqual(sorted(log["verdict"] for log in logs), ["pending", "pending", "rejected"])
        pending_logs = [log for log in logs if log["verdict"] == "pending"]
        for log in pending_logs:
            self.assertEqual(log["quote_gate_passed"], 0)
            feedback = json.loads(log["feedback_json"])
            self.assertIn(feedback["round_number"], (1, 2))
            self.assertEqual(feedback["max_rounds"], 3)
            self.assertTrue(feedback["needs_retry"])
            self.assertIn("reasons", feedback)
            self.assertIn("requested_verdict", feedback)
            self.assertIn("quote_similarity", feedback)
        self.assertEqual(self.canonical_sequences(), [])

    def test_supersedes_record_id_rejects_stale_pending_draft(self) -> None:
        old = self.gateway.write_pending_record(
            dict(BAD_QUOTE_RECORD), PAPER, record_id="rec_stale_draft"
        )
        self.assertEqual(old["status"], "pending")
        new = self.gateway.write_pending_record(
            dict(GOOD_RECORD),
            PAPER,
            record_id="rec_fresh_draft",
            supersedes_record_id="rec_stale_draft",
        )
        self.assertTrue(new["superseded"])
        self.assertEqual(new["superseded_record_id"], "rec_stale_draft")
        self.assertEqual(self.status_of("rec_stale_draft"), "rejected")
        connection = self.connect()
        try:
            row = connection.execute(
                "SELECT status, verdict_reason FROM paper_entity_records WHERE record_id = ?",
                ("rec_stale_draft",),
            ).fetchone()
        finally:
            connection.close()
        self.assertEqual(row["status"], "rejected")
        self.assertEqual(row["verdict_reason"], "superseded by rec_fresh_draft")

        pending = self.gateway.read_pending_records()
        self.assertEqual(pending["count"], 1)
        self.assertEqual(pending["records"][0]["record_id"], "rec_fresh_draft")

        # A superseding id that is already decided (or missing) is a no-op.
        noop = self.gateway.write_pending_record(
            dict(GOOD_RECORD),
            PAPER,
            record_id="rec_fresh_draft",
            supersedes_record_id="rec_stale_draft",
        )
        self.assertFalse(noop["superseded"])
        self.assertEqual(self.status_of("rec_stale_draft"), "rejected")

    def test_single_shot_and_disabled_loop_reject_on_first_round(self) -> None:
        single = self.gateway.write_pending_record(dict(BAD_UNIT_RECORD), PAPER)
        verdict = self.gateway.submit_review_verdict(
            single["record_id"], "verified", "reviewer-7"
        )
        self.assertEqual(verdict["status"], "rejected")
        self.assertEqual(verdict["verdict"], "rejected")
        self.assertFalse(verdict["accepted"])
        self.assertFalse(verdict["needs_retry"])
        self.assertIsNone(verdict["round_number"])
        self.assertEqual(verdict["max_rounds"], 3)

        loop_off = self.gateway.write_pending_record(dict(BAD_UNIT_RECORD), PAPER)
        verdict = self.gateway.submit_review_verdict(
            loop_off["record_id"], "verified", "reviewer-7",
            round_number=1, max_rounds=1,
        )
        self.assertEqual(verdict["status"], "rejected")
        self.assertFalse(verdict["needs_retry"])
        self.assertEqual(verdict["round_number"], 1)
        self.assertEqual(verdict["max_rounds"], 1)

        passing = self.gateway.write_pending_record(dict(GOOD_RECORD), PAPER)
        accepted = self.gateway.submit_review_verdict(
            passing["record_id"], "verified", "reviewer-7",
            round_number=1, max_rounds=1,
        )
        self.assertEqual(accepted["status"], "verified")
        self.assertTrue(accepted["accepted"])
        self.assertFalse(accepted["needs_retry"])

    def test_rejected_request_short_circuits_round_logic(self) -> None:
        written = self.gateway.write_pending_record(dict(GOOD_RECORD), PAPER)
        verdict = self.gateway.submit_review_verdict(
            written["record_id"], "rejected", "reviewer-7",
            notes="not eligible", round_number=1, max_rounds=3,
        )
        self.assertEqual(verdict["status"], "rejected")
        self.assertFalse(verdict["accepted"])
        self.assertFalse(verdict["needs_retry"])
        self.assertEqual(verdict["notes"], "not eligible")

    def test_round_arguments_are_validated(self) -> None:
        written = self.gateway.write_pending_record(dict(GOOD_RECORD), PAPER)
        with self.assertRaises(ValueError):
            self.gateway.submit_review_verdict(
                written["record_id"], "verified", "reviewer-7", max_rounds=0
            )
        with self.assertRaises(ValueError):
            self.gateway.submit_review_verdict(
                written["record_id"], "verified", "reviewer-7",
                round_number=0, max_rounds=3,
            )
        with self.assertRaises(ValueError):
            self.gateway.submit_review_verdict(
                written["record_id"], "verified", "reviewer-7",
                round_number=1, max_rounds=-1,
            )

    def test_repeated_same_round_gets_distinct_audit_ids(self) -> None:
        written = self.gateway.write_pending_record(dict(BAD_UNIT_RECORD), PAPER)
        first = self.gateway.submit_review_verdict(
            written["record_id"], "verified", "reviewer-7",
            round_number=1, max_rounds=3,
        )
        second = self.gateway.submit_review_verdict(
            written["record_id"], "verified", "reviewer-7",
            round_number=1, max_rounds=3,
        )
        self.assertNotEqual(first["review_id"], second["review_id"])
        self.assertEqual(first["status"], "pending")
        self.assertEqual(second["status"], "pending")
        self.assertEqual(len(self.review_logs()), 2)

    def test_gateway_signatures_keep_new_arguments_optional(self) -> None:
        write_signature = inspect.signature(
            pepforge_db_mcp.DatabaseGateway.write_pending_record
        )
        self.assertIsNone(write_signature.parameters["record_id"].default)
        self.assertIsNone(write_signature.parameters["supersedes_record_id"].default)
        verdict_signature = inspect.signature(
            pepforge_db_mcp.DatabaseGateway.submit_review_verdict
        )
        self.assertIsNone(verdict_signature.parameters["round_number"].default)
        self.assertEqual(verdict_signature.parameters["max_rounds"].default, 3)

    # -- exports ---------------------------------------------------------
    def _seed_export_mix(self) -> None:
        verified = self.gateway.write_pending_record(
            dict(GOOD_RECORD), PAPER, record_id="rec_export_verified"
        )
        self.gateway.submit_review_verdict(
            verified["record_id"], "verified", "reviewer-7",
            round_number=1, max_rounds=3,
        )
        self.gateway.write_pending_record(
            {**GOOD_RECORD, "sequence": "KRK", "entity_name_raw": "KRK peptide"},
            PAPER,
            record_id="rec_export_pending",
        )
        rejected = self.gateway.write_pending_record(
            dict(BAD_QUOTE_RECORD), PAPER, record_id="rec_export_rejected"
        )
        self.gateway.submit_review_verdict(
            rejected["record_id"], "verified", "reviewer-7",
            round_number=1, max_rounds=1,
        )

    def test_export_run_outputs_writes_csv_json_and_qa_report(self) -> None:
        self._seed_export_mix()
        export_dir = self.directory / "exports"
        report = db_compiler.export_run_outputs(self.db_path, export_dir)

        self.assertEqual(report["counts"]["total"], 3)
        self.assertEqual(report["counts"]["verified"], 1)
        self.assertEqual(report["counts"]["pending"], 1)
        self.assertEqual(report["counts"]["rejected"], 1)
        self.assertEqual(report["canonical_peptide_clusters"], 1)
        for name in (
            "verified_records.csv",
            "all_records.csv",
            "experiment_records.csv",
            "results.json",
            "qa_report.md",
        ):
            self.assertIn(name, report["files"])
            path = Path(report["files"][name])
            self.assertTrue(path.is_file(), path)
            self.assertNotIn(b"\r", path.read_bytes())
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

        with (export_dir / "verified_records.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            verified_rows = list(csv.DictReader(handle))
        self.assertEqual(len(verified_rows), 1)
        self.assertEqual(verified_rows[0]["status"], "verified")
        self.assertEqual(verified_rows[0]["record_id"], "rec_export_verified")

        with (export_dir / "all_records.csv").open(encoding="utf-8", newline="") as handle:
            all_rows = list(csv.DictReader(handle))
        self.assertEqual(len(all_rows), 3)
        self.assertEqual(
            sorted(row["status"] for row in all_rows),
            ["pending", "rejected", "verified"],
        )

        results = json.loads((export_dir / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(results["counts"]["total"], 3)
        self.assertEqual(results["counts"]["verified"], 1)
        self.assertEqual(results["counts"]["pending"], 1)
        self.assertEqual(results["counts"]["rejected"], 1)
        self.assertEqual(results["canonical_peptides"]["cluster_count"], 1)
        self.assertEqual(results["s_rev"]["count"], 3)
        self.assertIn("c_seq", results["components"])
        self.assertTrue(results["rejection_reasons"])

        qa = (export_dir / "qa_report.md").read_text(encoding="utf-8")
        self.assertIn("| pending | 1 |", qa)
        self.assertIn("| verified | 1 |", qa)
        self.assertIn("| rejected | 1 |", qa)
        self.assertIn("| total | 3 |", qa)
        self.assertIn("canonical peptide clusters: 1", qa)
        self.assertIn("## Rejection reasons", qa)

        # Deterministic bytes: a second export into another directory matches.
        second_dir = self.directory / "exports-2"
        db_compiler.export_run_outputs(self.db_path, second_dir)
        for name in ("verified_records.csv", "all_records.csv", "results.json", "qa_report.md"):
            self.assertEqual(
                (export_dir / name).read_bytes(),
                (second_dir / name).read_bytes(),
                name,
            )

    def test_export_can_exclude_rejected_rows(self) -> None:
        self._seed_export_mix()
        export_dir = self.directory / "exports-no-rejected"
        report = self.gateway.export_outputs(export_dir, include_rejected=False)
        self.assertEqual(report["counts"]["rejected"], 1)
        self.assertEqual(report["exported_counts"]["all_records"], 2)
        with (export_dir / "all_records.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        self.assertNotIn("rejected", {row["status"] for row in rows})
        with (export_dir / "verified_records.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            verified_rows = list(csv.DictReader(handle))
        self.assertEqual([row["record_id"] for row in verified_rows], ["rec_export_verified"])


class SandboxSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name)
        self.contract = contract_dict()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_reset_cleans_stale_files_before_restaging(self) -> None:
        session = SandboxSession(
            "paper-01",
            work_root=self.directory,
            contract=self.contract,
            parsed_markdown="# Parsed paper\n",
        )
        self.assertEqual(session.workspace, session.workdir)
        stray = session.workspace / "agent_scratch.json"
        stray.write_text('{"stale": true}', encoding="utf-8")
        self.assertTrue(stray.is_file())
        self.assertFalse(stat.S_IMODE(session.contract_path.stat().st_mode) & 0o222)

        fresh = SandboxSession(
            "paper-01",
            work_root=self.directory,
            contract=self.contract,
            parsed_markdown="# Parsed paper\n",
            risk_flags={"flags": [{"code": "low_text", "count": 1}]},
            extra_readonly_files={"inputs/notes.md": "# Notes\n"},
            reset=True,
        )
        self.assertFalse(stray.exists())
        self.assertTrue((fresh.workspace / "parsed.md").is_file())
        self.assertFalse(stat.S_IMODE(fresh.contract_path.stat().st_mode) & 0o222)

        risk_path = fresh.risk_flags_path
        self.assertTrue(risk_path.is_file())
        self.assertEqual(
            json.loads(risk_path.read_text(encoding="utf-8")),
            {"flags": [{"code": "low_text", "count": 1}]},
        )
        self.assertFalse(stat.S_IMODE(risk_path.stat().st_mode) & 0o222)

        notes = fresh.workspace / "inputs" / "notes.md"
        self.assertTrue(notes.is_file())
        self.assertEqual(notes.read_text(encoding="utf-8"), "# Notes\n")
        self.assertFalse(stat.S_IMODE(notes.stat().st_mode) & 0o222)
        self.assertEqual(fresh.extra_readonly_paths["inputs/notes.md"], notes)

    def test_path_traversal_is_rejected(self) -> None:
        session = SandboxSession("paper-02", work_root=self.directory, contract=self.contract)
        bad_names = (
            "../escape.json",
            "nested/../../escape.json",
            str(self.directory / "absolute.json"),
        )
        for name in bad_names:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    session.stage_extra_readonly_files({name: {"leak": True}})
        self.assertFalse((self.directory / "escape.json").exists())
        self.assertFalse((session.workspace.parent / "escape.json").exists())
        self.assertFalse((self.directory / "absolute.json").exists())
        self.assertFalse(session.extra_readonly_paths)

    def test_risk_flags_json_string_and_mapping_are_supported(self) -> None:
        session = SandboxSession("paper-03", work_root=self.directory, contract=self.contract)
        session.stage_risk_flags('{"requires_vision": false, "flags": []}')
        self.assertEqual(
            json.loads(session.risk_flags_path.read_text(encoding="utf-8")),
            {"requires_vision": False, "flags": []},
        )
        with self.assertRaises(ValueError):
            session.stage_risk_flags("not-json")

    def test_batch_workspace_reset_does_not_wipe_shared_files(self) -> None:
        batch = SandboxSession(
            "paper-04", per_paper_sandbox=False, work_root=self.directory,
            contract=self.contract,
        )
        shared = batch.workspace / "shared.txt"
        shared.write_text("keep", encoding="utf-8")
        again = SandboxSession(
            "paper-05", per_paper_sandbox=False, work_root=self.directory,
            contract=self.contract, reset=True,
        )
        self.assertEqual(again.workspace, self.directory / "batch")
        self.assertTrue(shared.is_file())

    def test_create_isolated_agent_homes_is_fresh_and_whitelisted(self) -> None:
        profile = self.directory / "profile"
        (profile / ".claude").mkdir(parents=True)
        (profile / ".codex").mkdir(parents=True)
        (profile / ".claude" / "settings.json").write_text('{"model": "test"}\n', encoding="utf-8")
        (profile / ".codex" / "config.toml").write_text('approval = "never"\n', encoding="utf-8")
        (profile / ".claude" / "auth.json").write_text('{"token": "secret"}\n', encoding="utf-8")
        (profile / "secret.txt").write_text("secret", encoding="utf-8")

        homes = self.directory / "homes"
        claude_dir, codex_dir = create_isolated_agent_homes(homes, "slot-1", profile)
        self.assertEqual(claude_dir.name, ".claude")
        self.assertEqual(codex_dir.name, ".codex")
        self.assertTrue(claude_dir.is_dir())
        self.assertTrue(codex_dir.is_dir())
        self.assertEqual(
            sorted(path.name for path in claude_dir.iterdir()), ["settings.json"]
        )
        self.assertEqual(
            sorted(path.name for path in codex_dir.iterdir()), ["config.toml"]
        )
        self.assertFalse((claude_dir / "auth.json").exists())
        self.assertFalse((homes / "slot-1" / "secret.txt").exists())

        # Re-entering the same slot wipes state from the previous paper.
        (claude_dir / "history.jsonl").write_text("stale-history\n", encoding="utf-8")
        (codex_dir / "sessions").mkdir()
        claude_again, codex_again = create_isolated_agent_homes(homes, "slot-1", profile)
        self.assertEqual(claude_again, claude_dir)
        self.assertEqual(codex_again, codex_dir)
        self.assertFalse((claude_again / "history.jsonl").exists())
        self.assertFalse((codex_again / "sessions").exists())
        self.assertTrue((claude_again / "settings.json").is_file())
        self.assertTrue((codex_again / "config.toml").is_file())

        # Different slots are independent and empty apart from templates.
        other_claude, other_codex = create_isolated_agent_homes(homes, "slot-2")
        self.assertNotEqual(other_claude, claude_again)
        self.assertNotEqual(other_codex, codex_again)
        self.assertEqual(list(other_claude.iterdir()), [])
        self.assertEqual(list(other_codex.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
