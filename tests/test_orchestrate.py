"""Hermetic end-to-end tests for the T0-T6 orchestrator.

Every test injects a scripted :class:`AgentBackend`, so the suite never touches
a network, API key, SDK installation or Docker daemon.  Temporary run/cache
directories are created with :mod:`tempfile` and removed automatically.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "skills" / "pepforge" / "scripts"
MCP_DIR = ROOT / "skills" / "pepforge" / "mcp"
for _path in (ROOT, SCRIPTS_DIR, MCP_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

DEPENDENCIES_AVAILABLE = all(
    importlib.util.find_spec(name) is not None for name in ("pydantic", "yaml")
)
IMPORT_ERROR: ImportError | None = None
if DEPENDENCIES_AVAILABLE:
    try:
        import db_compiler
        import knowledge_mcp_template
        import pepforge_db_mcp
        from configs.schema import load_config
        from runner.backends.base import AgentBackend, AgentResult, TraceRecord
        from runner.orchestrate import (
            Orchestrator,
            build_backend,
            build_parser,
            main,
            prepare_contract_draft,
            run_pipeline,
        )
    except ImportError as exc:  # pragma: no cover - minimal host Python
        IMPORT_ERROR = exc
        DEPENDENCIES_AVAILABLE = False

requires_dependencies = unittest.skipUnless(
    DEPENDENCIES_AVAILABLE,
    f"requires Pydantic v2 and PyYAML on the host Python ({IMPORT_ERROR})",
)

QUESTION = "Curate general peptide activity evidence from the supplied papers."
PAPER_TEXT = (
    "Ac-AKR-NH2 showed MIC = 4 uM against E. coli in Mueller-Hinton medium. "
    "A second preparation of Ac-AKR-NH2 gave MIC = 8 mg/L against E. coli "
    "in Mueller-Hinton medium."
)
GOOD_RECORD = {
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
BAD_UNIT_RECORD = {
    **GOOD_RECORD,
    "value_raw": "8 mg/L",
    "metric_unit": "mg/L",
    "quote_snippet": (
        "A second preparation of Ac-AKR-NH2 gave MIC = 8 mg/L against E. coli"
    ),
}


def contract_dict() -> dict:
    return {
        "contract_version": "1.0.0-test",
        "topic": "test_peptides",
        "question": QUESTION,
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
        "criteria": [
            {
                "id": "E01",
                "logic": "include",
                "statement": "The paper reports a peptide activity measurement.",
            }
        ],
        "record_fields": [
            "paper_id",
            "entity_name_raw",
            "sequence",
            "metric_name",
            "metric_value",
            "metric_unit",
            "quote_snippet",
        ],
    }


def _result(
    payload: object = None,
    *,
    success: bool = True,
    output: str | None = None,
    error: str | None = None,
    tool_calls: int = 1,
) -> AgentResult:
    if output is None:
        output = "" if payload is None else json.dumps(payload, sort_keys=True)
    return AgentResult(
        success=success,
        output=output,
        structured_output=payload,
        error=error,
        trace=TraceRecord(
            turns=1,
            tool_calls=tool_calls,
            uncached_input_tokens=11,
            cached_input_tokens=3,
            output_tokens=7,
            cost_usd=0.002,
            duration_sec=0.01,
        ),
    )


class ScriptedBackend(AgentBackend):
    """In-memory backend that records every TaskRequest and returns fixtures."""

    def __init__(self, handler=None) -> None:
        super().__init__(None)
        self.handler = handler
        self.calls = []
        self.closed = False
        self.observations: dict = {}

    def run_task(self, request):
        self.calls.append(request)
        if self.handler is None:
            return _result({"records": [], "verdicts": [], "decisions": []})
        result = self.handler(request, self)
        if isinstance(result, AgentResult):
            return result
        return _result(result)

    def close(self) -> None:
        self.closed = True

    def stage_calls(self, stage: str):
        return [call for call in self.calls if call.metadata.get("stage") == stage]

    def role_calls(self, role: str):
        return [call for call in self.calls if call.metadata.get("role") == role]


@requires_dependencies
class OrchestratorTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.contract = contract_dict()
        self.contract_path = self.root / "contract.json"
        self.contract_path.write_text(
            json.dumps(self.contract, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self._run_counter = 0
        self._backends: list[ScriptedBackend] = []

    def tearDown(self) -> None:
        for backend in self._backends:
            backend.close()
        self._tmp.cleanup()

    # -- fixtures --------------------------------------------------------
    def make_config(self, **overrides):
        values = {
            "experiment.name": "orchestrate_test",
            "backend.kind": "claude_sdk",
            "backend.model": "fake-model",
            "ablation.contract_source": "external",
            "ablation.external_contract_path": str(self.contract_path),
            "ablation.enable_co_design": True,
            "ablation.co_design_max_rounds": 2,
            "ablation.enable_test_refine": False,
            "ablation.enable_screen": True,
            "ablation.review_max_rounds": 2,
            "ablation.vision_mode": "risk_flag",
            "ablation.enable_mcp_gate": True,
            "ablation.per_paper_sandbox": True,
            "prompts.skill_enabled": True,
        }
        values.update(overrides)
        return load_config(overrides=values)

    def write_corpus(self, entries, name: str = "corpus.json") -> Path:
        path = self.root / name
        path.write_text(
            json.dumps(entries, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return path

    def make_images(self, count: int, name: str = "images") -> list[Path]:
        directory = self.root / name
        directory.mkdir(parents=True, exist_ok=True)
        images = []
        for page in range(1, count + 1):
            path = directory / ("page_%04d.png" % page)
            path.write_bytes(b"\x89PNG\r\n\x1a\npage-%d" % page)
            images.append(path)
        return images

    def paper(self, paper_id: str = "paper-1", *, images=None, risk_flags=None) -> dict:
        entry = {
            "paper_id": paper_id,
            "pmid": "12345678",
            "doi": "10.1000/test",
            "title": "A general peptide activity study %s" % paper_id,
            "abstract": "Ac-AKR-NH2 was tested against a bacterial target.",
            "text": PAPER_TEXT,
        }
        if images is not None:
            entry["page_images"] = [str(path) for path in images]
        if risk_flags is not None:
            entry["risk_flags"] = risk_flags
        return entry

    def run_pipeline(
        self,
        backend: ScriptedBackend,
        *,
        overrides=None,
        corpus: Path | None = None,
        contract_path: Path | None = None,
        auto_approve: bool = True,
        wrap_knowledge: bool = True,
        approval_callback=None,
        max_papers: int | None = None,
        run_name: str | None = None,
    ):
        self._backends.append(backend)
        self._run_counter += 1
        name = run_name or ("run_%02d" % self._run_counter)
        run_dir = self.root / name
        cache_dir = self.root / ("cache_" + name)
        cfg = self.make_config(**(overrides or {}))
        with Orchestrator(
            cfg,
            run_dir=run_dir,
            backend=backend,
            cache_dir=cache_dir,
            approval_callback=approval_callback,
        ) as orchestrator:
            summary = orchestrator.run(
                question=QUESTION,
                corpus=corpus,
                contract_path=contract_path,
                auto_approve=auto_approve,
                wrap_knowledge=wrap_knowledge,
                max_papers=max_papers,
            )
        return summary, run_dir, cache_dir

    @staticmethod
    def read_json(path: Path):
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def read_jsonl(path: Path) -> list[dict]:
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    @staticmethod
    def db_rows(run_dir: Path) -> list[dict]:
        connection = db_compiler.connect(run_dir / "pepforge.sqlite", readonly=True)
        try:
            return [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM paper_entity_records ORDER BY record_id"
                ).fetchall()
            ]
        finally:
            connection.close()

    @staticmethod
    def review_logs(run_dir: Path) -> list[dict]:
        connection = db_compiler.connect(run_dir / "pepforge.sqlite", readonly=True)
        try:
            return [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM review_logs ORDER BY rowid"
                ).fetchall()
            ]
        finally:
            connection.close()

    def screening_handler(self, excluded: set[str]):
        def handler(request, _backend):
            stage = request.metadata.get("stage")
            role = request.metadata.get("role")
            if stage == "t3_screen":
                decisions = []
                for paper_id in ("paper-1", "paper-2"):
                    decisions.append(
                        {
                            "paper_id": paper_id,
                            "decision": (
                                "exclude" if paper_id in excluded else "include"
                            ),
                            "reason": (
                                "affirmative violation"
                                if paper_id in excluded
                                else "eligible metadata"
                            ),
                            "criterion_id": "E01",
                        }
                    )
                return _result({"decisions": decisions})
            if stage == "t4_extract":
                return _result({"records": []})
            if role == "03_schema_menu":
                return _result({"aligned": True, "contract": contract_dict()})
            return _result({"aligned": True})

        return handler

    def good_record_handler(self, record=None):
        record = dict(record or GOOD_RECORD)

        def handler(request, _backend):
            stage = request.metadata.get("stage")
            if stage == "t4_extract":
                pending = request.metadata.get("pending_records") or []
                payload = dict(record)
                if pending:
                    payload["record_id"] = pending[0]["record_id"]
                payload["paper_id"] = request.paper_id
                return _result({"records": [payload]})
            if stage == "t4_review":
                return _result(
                    {
                        "verdicts": [
                            {
                                "record_id": item["record_id"],
                                "verdict": "verified",
                                "notes": "fixture review",
                            }
                            for item in request.metadata.get("pending_records") or []
                        ]
                    }
                )
            return _result({"aligned": True, "contract": contract_dict()})

        return handler

    # ==================================================================
    # 1. Full T0-T6 pipeline
    # ==================================================================
    def test_full_t0_t6_pipeline_with_codesign_screening_vision_and_t6(self):
        images = self.make_images(3)
        risk_flags = {
            "requires_vision": True,
            "vision_pages": [2],
            "flags": [
                {
                    "code": "scanned_or_low_text_page",
                    "severity": "high",
                    "pages": [2],
                }
            ],
        }
        corpus = self.write_corpus(
            [
                self.paper("paper-1", images=images, risk_flags=risk_flags),
                self.paper("paper-2"),
            ]
        )

        def handler(request, backend):
            stage = request.metadata.get("stage")
            round_number = request.metadata.get("round")
            if stage == "t1_analysis":
                return _result(
                    {
                        "task_spec": {
                            "question": QUESTION,
                            "entities": ["peptides"],
                            "criteria": [{"id": "E01", "logic": "include"}],
                        }
                    }
                )
            if stage == "t2_evidence":
                return _result(
                    {
                        "aligned": False,
                        "queries": ["peptide activity"],
                        "feedback": ["declare the canonical unit"],
                    }
                )
            if stage in {"t2_data", "t2_proposal"}:
                return _result(
                    {"aligned": True, "contract": contract_dict()}
                )
            if stage == "t2_refine":
                return _result(
                    {"passed": True, "contract": contract_dict()}
                )
            if stage == "t3_screen":
                return _result(
                    {
                        "decisions": [
                            {
                                "paper_id": "paper-1",
                                "decision": "include",
                                "reason": "eligible",
                                "criterion_id": "E01",
                            },
                            {
                                "paper_id": "paper-2",
                                "decision": "exclude",
                                "reason": "not a peptide activity study",
                                "criterion_id": "E01",
                            },
                        ]
                    }
                )
            if stage == "t4_extract":
                backend.observations.setdefault("pages", {})[request.paper_id] = sorted(
                    path.name for path in (request.workspace / "pages").glob("*.png")
                )
                backend.observations.setdefault("extract_prompts", []).append(
                    request.task
                )
                pending = request.metadata.get("pending_records") or []
                if round_number == 1:
                    return _result({"records": [dict(BAD_UNIT_RECORD)]})
                record = dict(GOOD_RECORD)
                if pending:
                    record["record_id"] = pending[0]["record_id"]
                return _result({"records": [record]})
            if stage == "t4_review":
                return _result(
                    {
                        "verdicts": [
                            {
                                "record_id": item["record_id"],
                                "verdict": "verified",
                                "notes": "reviewed verbatim quote",
                            }
                            for item in request.metadata.get("pending_records") or []
                        ]
                    }
                )
            raise AssertionError("unexpected stage: %r" % (stage,))

        backend = ScriptedBackend(handler)
        summary, run_dir, cache_dir = self.run_pipeline(
            backend,
            overrides={
                "ablation.contract_source": "agent_hitl",
                "ablation.external_contract_path": None,
                "ablation.enable_test_refine": True,
                "ablation.test_refine_max_rounds": 2,
                "ablation.review_max_rounds": 2,
            },
            corpus=corpus,
        )

        # T1/T2 co-design and test-refine ran, then froze a contract.
        self.assertTrue(backend.stage_calls("t1_analysis"))
        self.assertTrue(backend.stage_calls("t2_evidence"))
        self.assertTrue(backend.stage_calls("t2_data"))
        self.assertTrue(backend.stage_calls("t2_refine"))
        self.assertTrue((run_dir / "contract.json").is_file())
        self.assertTrue((run_dir / "traces" / "t1_t2.jsonl").is_file())

        # Stage 1 exclusion was actually applied; only paper-1 reached parsing.
        self.assertEqual(summary["counts"]["candidates"], 2)
        self.assertEqual(summary["counts"]["screened_in"], 1)
        self.assertEqual(summary["counts"]["parsed_papers"], 1)
        screened = self.read_json(run_dir / "screened.json")
        self.assertEqual(
            sorted(item["decision"] for item in screened["decisions"]),
            ["exclude", "include"],
        )
        self.assertFalse((run_dir / "prepared" / "paper-2").exists())

        # risk_flag vision attaches exactly page 2.
        self.assertEqual(backend.observations["pages"]["paper-1"], ["page_0002.png"])

        # The rank-1 invalid unit stayed pending and fed targeted feedback into
        # round 2, where the corrected uM record was verified in place.
        self.assertEqual(summary["counts"]["verified_records"], 1)
        self.assertEqual(summary["counts"]["rejected_records"], 0)
        self.assertEqual(summary["counts"]["pending_records"], 0)
        extract_calls = backend.stage_calls("t4_extract")
        self.assertEqual(len(extract_calls), 2)
        self.assertIn("mg/L", extract_calls[1].task)
        self.assertIn("convertible", extract_calls[1].task)
        self.assertIn("record_id", extract_calls[1].task)
        rows = self.db_rows(run_dir)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "verified")
        self.assertEqual(rows[0]["metric_unit_canonical"], "uM")
        self.assertAlmostEqual(rows[0]["value_canonical"], 4.0)

        # MCP gate is mounted for non-pure backends.
        mounted = extract_calls[0].mcp_servers
        self.assertIn("pepforge-curation", mounted)
        server = mounted["pepforge-curation"]
        self.assertIn("--db", server["args"])
        self.assertIn(str(run_dir / "pepforge.sqlite"), server["args"])
        self.assertIn("--contract", server["args"])
        self.assertEqual(
            server["env"]["PEPFORGE_DB_PATH"], str(run_dir / "pepforge.sqlite")
        )
        self.assertEqual(
            server["env"]["PEPFORGE_CONTRACT_PATH"], str(run_dir / "contract.json")
        )
        self.assertEqual(extract_calls[0].setting_sources, [])
        self.assertEqual(extract_calls[0].disallowed_tools, [])

        # Skill content is present when skill_enabled is true.
        self.assertIn("Non-negotiable controls", extract_calls[0].task)
        self.assertIn("Review-round contract", extract_calls[0].task)
        self.assertIn("You are Agent 6", extract_calls[0].task)

        # T5 deterministic exports: CSV, JSON and QA report.
        exports = run_dir / "exports"
        for name in (
            "verified_records.csv",
            "all_records.csv",
            "experiment_records.csv",
            "results.json",
            "qa_report.md",
        ):
            self.assertTrue((exports / name).is_file(), name)
        with (exports / "verified_records.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            verified_rows = list(csv.DictReader(handle))
        self.assertEqual(len(verified_rows), 1)
        self.assertEqual(verified_rows[0]["status"], "verified")
        self.assertEqual(verified_rows[0]["metric_unit_canonical"], "uM")
        results = self.read_json(exports / "results.json")
        self.assertEqual(results["counts"]["verified"], 1)
        self.assertEqual(results["counts"]["pending"], 0)
        qa = (exports / "qa_report.md").read_text(encoding="utf-8")
        self.assertIn("| verified | 1 |", qa)

        # Traces record usage and per-round pending/verified counts.
        pipeline = self.read_jsonl(run_dir / "traces" / "pipeline.jsonl")
        self.assertTrue(any(event.get("stage") == "t1_analysis" for event in pipeline))
        round_one = self.read_jsonl(
            run_dir / "traces" / "paper-1" / "round_01.jsonl"
        )
        round_two = self.read_jsonl(
            run_dir / "traces" / "paper-1" / "round_02.jsonl"
        )
        summary_one = [event for event in round_one if event.get("event") == "round_summary"][-1]
        summary_two = [event for event in round_two if event.get("event") == "round_summary"][-1]
        self.assertEqual(summary_one["pending_count"], 1)
        self.assertEqual(summary_one["verified_count"], 0)
        self.assertEqual(summary_two["pending_count"], 0)
        self.assertEqual(summary_two["verified_count"], 1)
        self.assertEqual(summary_one["vision_pages_attached"], 1)
        self.assertGreater(summary_one["uncached_input_tokens"], 0)
        self.assertEqual(
            summary_one["uncached_input_tokens"],
            summary_one["usage"]["uncached_input_tokens"],
        )
        self.assertIn("total_tokens", summary_one["usage"])
        self.assertIn("input_tokens", summary_one["usage"])
        agent_events = [
            event for event in round_one if event.get("event") == "agent_call"
        ]
        for key in (
            "uncached_input_tokens",
            "cached_input_tokens",
            "output_tokens",
            "tool_calls",
            "turns",
            "cost_usd",
            "duration_sec",
        ):
            self.assertIn(key, agent_events[0])

        # T6 package plus a read-only knowledge MCP query.
        self.assertIsNotNone(summary["knowledge_package"])
        package = Path(summary["knowledge_package"]["path"])
        self.assertTrue(package.is_dir())
        manifest = self.read_json(package / "manifest.json")
        self.assertEqual(manifest["counts"]["verified_records"], 1)
        snapshot = package / manifest["database"]
        self.assertTrue(snapshot.is_file())
        database = knowledge_mcp_template.ReadOnlyDatabase(snapshot)
        result = database.query(
            "SELECT sequence_normalized, metric_unit_canonical, value_canonical "
            "FROM paper_entity_records"
        )
        self.assertEqual(result["row_count"], 1)
        self.assertEqual(result["rows"][0][0], "AKR")
        self.assertEqual(result["rows"][0][1], "uM")
        self.assertAlmostEqual(result["rows"][0][2], 4.0)
        provenance = database.get_peptide_provenance("AKR")
        self.assertEqual(provenance["count"], 1)

        # run_meta reconciles counts and totals, and records the package digest.
        meta = self.read_json(run_dir / "run_meta.json")
        self.assertEqual(meta["status"], "completed")
        self.assertFalse(meta["dry_run"])
        self.assertEqual(meta["counts"]["verified_records"], 1)
        self.assertGreater(meta["usage"]["uncached_input_tokens"], 0)
        self.assertGreater(meta["usage"]["output_tokens"], 0)
        self.assertGreater(meta["usage"]["total_tokens"], 0)
        self.assertGreater(meta["usage"]["input_tokens"], 0)
        self.assertGreater(meta["usage"]["cost_usd"], 0)
        self.assertEqual(
            meta["knowledge_package"]["sha256"],
            summary["knowledge_package"]["sha256"],
        )
        self.assertEqual(
            summary["knowledge_package"]["sha256"], manifest["snapshot"]["sha256"]
        )
        self.assertTrue((run_dir / "resolved_config.json").is_file())

    # ==================================================================
    # 2. Round-3 quarantine
    # ==================================================================
    def test_round_three_failure_is_quarantined_and_never_exported(self):
        corpus = self.write_corpus([self.paper("paper-1")])

        def handler(request, _backend):
            stage = request.metadata.get("stage")
            if stage == "t4_extract":
                pending = request.metadata.get("pending_records") or []
                record = dict(BAD_UNIT_RECORD)
                if pending:
                    record["record_id"] = pending[0]["record_id"]
                return _result({"records": [record]})
            if stage == "t4_review":
                # Omit every verdict: the orchestrator reconciliation gate
                # submits "verified" and the deterministic rubric decides.
                return _result({"verdicts": []})
            raise AssertionError("unexpected stage: %r" % (stage,))

        backend = ScriptedBackend(handler)
        summary, run_dir, _cache = self.run_pipeline(
            backend,
            overrides={"ablation.review_max_rounds": 3},
            corpus=corpus,
        )

        self.assertEqual(len(backend.stage_calls("t4_extract")), 3)
        self.assertEqual(len(backend.stage_calls("t4_review")), 3)
        logs = self.review_logs(run_dir)
        self.assertEqual(
            [log["verdict"] for log in logs], ["pending", "pending", "rejected"]
        )
        self.assertEqual({log["reviewer"] for log in logs}, {"agent_07_auto_gate"})
        rows = self.db_rows(run_dir)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "rejected")
        self.assertEqual(summary["counts"]["verified_records"], 0)
        self.assertEqual(summary["counts"]["rejected_records"], 1)
        self.assertEqual(summary["counts"]["pending_records"], 0)

        with (run_dir / "exports" / "verified_records.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            self.assertEqual(list(csv.DictReader(handle)), [])
        with (run_dir / "exports" / "all_records.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["status"] for row in rows], ["rejected"])

        self.assertFalse((run_dir / "dist").exists())
        self.assertIsNone(summary["knowledge_package"])
        self.assertNotIn("knowledge_package", self.read_json(run_dir / "run_meta.json"))

    # ==================================================================
    # 3. Ablation matrix
    # ==================================================================
    def test_a1_no_codesign_runs_one_schema_proposal_only(self):
        corpus = self.write_corpus([self.paper("paper-1")])

        def handler(request, _backend):
            stage = request.metadata.get("stage")
            if stage == "t2_proposal":
                return _result({"contract": contract_dict()})
            if stage == "t3_screen":
                return _result(
                    {
                        "decisions": [
                            {
                                "paper_id": "paper-1",
                                "decision": "include",
                                "reason": "eligible",
                            }
                        ]
                    }
                )
            if stage == "t4_extract":
                return _result({"records": []})
            raise AssertionError("unexpected stage: %r" % (stage,))

        backend = ScriptedBackend(handler)
        summary, run_dir, _cache = self.run_pipeline(
            backend,
            overrides={
                "ablation.contract_source": "agent_hitl",
                "ablation.external_contract_path": None,
                "ablation.enable_co_design": False,
                "ablation.enable_test_refine": True,
            },
            corpus=corpus,
        )
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(len(backend.stage_calls("t2_proposal")), 1)
        self.assertFalse(backend.stage_calls("t1_analysis"))
        self.assertFalse(backend.stage_calls("t2_evidence"))
        self.assertFalse(backend.stage_calls("t2_data"))
        self.assertFalse(backend.stage_calls("t2_refine"))
        trace = self.read_jsonl(run_dir / "traces" / "t1_t2.jsonl")
        self.assertEqual(trace[-1]["mode"], "proposal")

    def test_a2_no_screen_advances_every_candidate(self):
        corpus = self.write_corpus(
            [self.paper("paper-1"), self.paper("paper-2")]
        )
        backend = ScriptedBackend(self.good_record_handler())
        summary, run_dir, _cache = self.run_pipeline(
            backend,
            overrides={"ablation.enable_screen": False},
            corpus=corpus,
            contract_path=self.contract_path,
        )
        self.assertFalse(backend.stage_calls("t3_screen"))
        screened = self.read_json(run_dir / "screened.json")
        self.assertFalse(screened["screen_enabled"])
        self.assertEqual(screened["counts"]["advanced"], 2)
        self.assertEqual(summary["counts"]["screened_in"], 2)
        self.assertEqual(summary["counts"]["parsed_papers"], 2)
        self.assertEqual(summary["counts"]["verified_records"], 2)

    def test_a3_vision_never_and_always_control_staged_pages(self):
        images = self.make_images(3)
        risk_flags = {
            "requires_vision": True,
            "vision_pages": [2],
            "flags": [{"code": "dense_table", "severity": "medium", "pages": [2]}],
        }
        corpus = self.write_corpus(
            [self.paper("paper-1", images=images, risk_flags=risk_flags)]
        )

        for mode in ("never", "always"):
            with self.subTest(mode=mode):
                def handler(request, backend):
                    if request.metadata.get("stage") == "t4_extract":
                        backend.observations["pages"] = sorted(
                            path.name
                            for path in (request.workspace / "pages").glob("*.png")
                        )
                        return _result({"records": []})
                    raise AssertionError("unexpected stage")

                backend = ScriptedBackend(handler)
                summary, run_dir, _cache = self.run_pipeline(
                    backend,
                    overrides={"ablation.vision_mode": mode},
                    corpus=corpus,
                    contract_path=self.contract_path,
                    run_name="vision_" + mode,
                )
                self.assertEqual(summary["status"], "completed")
                expected = [] if mode == "never" else ["page_0001.png", "page_0002.png", "page_0003.png"]
                self.assertEqual(backend.observations["pages"], expected)

    def test_a4_no_review_loop_skips_agent_7_and_gates_at_round_one(self):
        corpus = self.write_corpus([self.paper("paper-1")])
        backend = ScriptedBackend(self.good_record_handler())
        summary, run_dir, _cache = self.run_pipeline(
            backend,
            overrides={"ablation.enable_review_loop": False},
            corpus=corpus,
            contract_path=self.contract_path,
        )
        self.assertFalse(backend.stage_calls("t4_review"))
        self.assertFalse(backend.role_calls("07_review"))
        self.assertEqual(summary["counts"]["verified_records"], 1)
        logs = self.review_logs(run_dir)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["reviewer"], "deterministic_no_review_loop")
        feedback = json.loads(logs[0]["feedback_json"])
        self.assertEqual(feedback["round_number"], 1)
        self.assertEqual(feedback["max_rounds"], 1)

        # A failing record is rejected immediately under the same gate.
        bad_backend = ScriptedBackend(self.good_record_handler(BAD_UNIT_RECORD))
        bad_summary, bad_run_dir, _cache = self.run_pipeline(
            bad_backend,
            overrides={"ablation.enable_review_loop": False},
            corpus=corpus,
            contract_path=self.contract_path,
            run_name="no_review_bad",
        )
        self.assertFalse(bad_backend.stage_calls("t4_review"))
        self.assertEqual(bad_summary["counts"]["verified_records"], 0)
        self.assertEqual(bad_summary["counts"]["rejected_records"], 1)
        logs = self.review_logs(bad_run_dir)
        self.assertEqual(logs[0]["verdict"], "rejected")
        self.assertEqual(json.loads(logs[0]["feedback_json"])["round_number"], 1)

    def test_a5_no_mcp_passes_empty_server_map(self):
        corpus = self.write_corpus([self.paper("paper-1")])
        backend = ScriptedBackend(self.good_record_handler())
        summary, run_dir, _cache = self.run_pipeline(
            backend,
            overrides={"ablation.enable_mcp_gate": False},
            corpus=corpus,
            contract_path=self.contract_path,
            wrap_knowledge=False,
        )
        self.assertEqual(summary["counts"]["verified_records"], 1)
        self.assertTrue(backend.stage_calls("t4_extract"))
        self.assertTrue(backend.stage_calls("t4_review"))
        for call in backend.calls:
            self.assertEqual(call.mcp_servers, {})
        self.assertIsNone(summary["knowledge_package"])
        self.assertFalse((run_dir / "dist").exists())

    def test_a6_shared_sandbox_uses_batch_workspace_and_home(self):
        corpus = self.write_corpus(
            [self.paper("paper-1"), self.paper("paper-2")]
        )
        backend = ScriptedBackend(self.good_record_handler())
        summary, run_dir, _cache = self.run_pipeline(
            backend,
            overrides={"ablation.per_paper_sandbox": False},
            corpus=corpus,
            contract_path=self.contract_path,
        )
        expected_workspace = run_dir / "sandboxes" / "batch"
        for call in [
            *backend.stage_calls("t4_extract"),
            *backend.stage_calls("t4_review"),
        ]:
            self.assertEqual(call.workspace, expected_workspace)
        homes = sorted(
            path.name for path in (run_dir / "agent_homes").iterdir() if path.is_dir()
        )
        self.assertEqual(homes, ["shared_batch"])
        self.assertEqual(summary["counts"]["verified_records"], 2)

    def test_per_paper_sandbox_uses_distinct_workspaces_and_home_slots(self):
        corpus = self.write_corpus(
            [self.paper("paper-1"), self.paper("paper-2")]
        )
        backend = ScriptedBackend(self.good_record_handler())
        summary, run_dir, _cache = self.run_pipeline(
            backend,
            corpus=corpus,
            contract_path=self.contract_path,
        )
        workspaces = {
            call.workspace for call in backend.stage_calls("t4_extract")
        }
        self.assertEqual(
            workspaces,
            {
                run_dir / "sandboxes" / "paper_paper-1",
                run_dir / "sandboxes" / "paper_paper-2",
            },
        )
        homes = sorted(
            path.name for path in (run_dir / "agent_homes").iterdir() if path.is_dir()
        )
        for paper_id in ("paper-1", "paper-2"):
            self.assertIn("extract_%s_r1" % paper_id, homes)
            self.assertIn("review_%s_r1" % paper_id, homes)
        self.assertEqual(summary["counts"]["verified_records"], 2)

    # ==================================================================
    # 4. Gates, prompt baselines and backend isolation
    # ==================================================================
    def test_agent_hitl_without_auto_approve_stops_at_gate_g1(self):
        corpus = self.write_corpus([self.paper("paper-1")])

        def handler(request, _backend):
            stage = request.metadata.get("stage")
            if stage == "t1_analysis":
                return _result({"task_spec": {"question": QUESTION}})
            if stage == "t2_evidence":
                return _result({"aligned": True})
            if stage == "t2_data":
                return _result({"aligned": True, "contract": contract_dict()})
            raise AssertionError("unexpected stage after G1: %r" % (stage,))

        backend = ScriptedBackend(handler)
        summary, run_dir, _cache = self.run_pipeline(
            backend,
            overrides={
                "ablation.contract_source": "agent_hitl",
                "ablation.external_contract_path": None,
                "ablation.co_design_max_rounds": 1,
            },
            corpus=corpus,
            auto_approve=False,
        )
        self.assertEqual(summary["status"], "awaiting_approval")
        self.assertTrue((run_dir / "contract_draft.json").is_file())
        self.assertFalse((run_dir / "contract.json").exists())
        self.assertFalse((run_dir / "candidates.json").exists())
        self.assertFalse((run_dir / "pepforge.sqlite").exists())
        meta = self.read_json(run_dir / "run_meta.json")
        self.assertEqual(meta["status"], "awaiting_approval")
        self.assertFalse(backend.stage_calls("t3_screen"))
        self.assertFalse(backend.stage_calls("t4_extract"))

    def test_agent_hitl_approval_callback_true_freezes_contract(self):
        corpus = self.write_corpus([self.paper("paper-1")])

        def handler(request, _backend):
            stage = request.metadata.get("stage")
            if stage == "t1_analysis":
                return _result({"task_spec": {"question": QUESTION}})
            if stage == "t2_evidence":
                return _result({"aligned": True})
            if stage == "t2_data":
                return _result({"aligned": True, "contract": contract_dict()})
            if stage == "t3_screen":
                return _result(
                    {
                        "decisions": [
                            {"paper_id": "paper-1", "decision": "include"}
                        ]
                    }
                )
            if stage == "t4_extract":
                return _result({"records": []})
            raise AssertionError("unexpected stage: %r" % (stage,))

        backend = ScriptedBackend(handler)
        summary, run_dir, _cache = self.run_pipeline(
            backend,
            overrides={
                "ablation.contract_source": "agent_hitl",
                "ablation.external_contract_path": None,
                "ablation.co_design_max_rounds": 1,
            },
            corpus=corpus,
            auto_approve=False,
            approval_callback=lambda _payload: True,
        )
        self.assertEqual(summary["status"], "completed")
        self.assertTrue((run_dir / "contract.json").is_file())
        self.assertFalse((run_dir / "contract_draft.json").exists())

    def test_blank_baseline_omits_skill_and_agent_reference_instructions(self):
        corpus = self.write_corpus([self.paper("paper-1")])
        backend = ScriptedBackend(self.good_record_handler())
        summary, _run_dir, _cache = self.run_pipeline(
            backend,
            overrides={
                "prompts.skill_enabled": False,
                "docker.profile": "blank",
            },
            corpus=corpus,
            contract_path=self.contract_path,
        )
        self.assertEqual(summary["counts"]["verified_records"], 1)
        extract_prompt = backend.stage_calls("t4_extract")[0].task
        for marker in (
            "Non-negotiable controls",
            "Review-round contract",
            "You are Agent 6",
            "Per-Paper Extraction",
            "SKILL.md",
            "sql_contract.md",
        ):
            self.assertNotIn(marker, extract_prompt)
        self.assertTrue(extract_prompt.startswith("Task:"))

    def test_pure_api_requests_never_carry_tools_mcp_skills_or_settings(self):
        corpus = self.write_corpus([self.paper("paper-1")])
        backend = ScriptedBackend(self.good_record_handler())
        summary, _run_dir, _cache = self.run_pipeline(
            backend,
            overrides={
                "backend.kind": "pure_api",
                "backend.provider": "anthropic",
                "prompts.skill_enabled": False,
                "docker.profile": "blank",
                "ablation.contract_source": "zero_shot",
                "ablation.external_contract_path": None,
                "ablation.enable_co_design": False,
                "ablation.enable_test_refine": False,
                "ablation.enable_screen": False,
                "ablation.enable_review_loop": False,
                "ablation.enable_mcp_gate": False,
                "ablation.per_paper_sandbox": False,
            },
            corpus=corpus,
            contract_path=self.contract_path,
        )
        self.assertEqual(summary["counts"]["verified_records"], 1)
        self.assertTrue(backend.calls)
        for call in backend.calls:
            self.assertEqual(call.mcp_servers, {})
            self.assertIsNone(call.tools)
            self.assertIsNone(call.allowed_tools)
            self.assertIsNone(call.skills)
            self.assertIsNone(call.setting_sources)
            self.assertEqual(call.disallowed_tools, [])
            self.assertIsNone(call.json_schema)
            self.assertIsNone(call.claude_config_dir)
            self.assertIsNone(call.codex_home)
        extract_prompt = backend.stage_calls("t4_extract")[0].task
        self.assertTrue(extract_prompt.startswith("Task:"))
        self.assertNotIn("Non-negotiable controls", extract_prompt)

    # ==================================================================
    # 5. Provider-strict schemas and live MCP instructions
    # ==================================================================
    def assert_openai_strict_schema(self, schema, path: str = "root") -> None:
        self.assertIsInstance(schema, dict, path)
        node_type = schema.get("type")
        if node_type == "object":
            self.assertIs(
                schema.get("additionalProperties"),
                False,
                "%s must set additionalProperties: false" % path,
            )
            properties = schema.get("properties")
            self.assertIsInstance(properties, dict, path)
            self.assertEqual(
                set(properties),
                set(schema.get("required") or []),
                "%s must require every declared property" % path,
            )
            for key, value in properties.items():
                self.assert_openai_strict_schema(value, "%s.%s" % (path, key))
        elif node_type == "array":
            items = schema.get("items")
            self.assertIsInstance(items, dict, path)
            self.assert_openai_strict_schema(items, path + "[]")

    def test_json_schemas_are_openai_strict_and_mcp_prompts_are_gated(self):
        corpus = self.write_corpus([self.paper("paper-1")])
        backend = ScriptedBackend(self.good_record_handler())
        summary, _run_dir, _cache = self.run_pipeline(
            backend,
            overrides={
                "ablation.contract_source": "agent_hitl",
                "ablation.external_contract_path": None,
                "ablation.co_design_max_rounds": 1,
                "ablation.review_max_rounds": 1,
                "ablation.enable_mcp_gate": True,
            },
            corpus=corpus,
        )
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["counts"]["verified_records"], 1)

        calls = {call.metadata.get("stage"): call for call in backend.calls}
        for stage in (
            "t1_analysis",
            "t2_evidence",
            "t2_data",
            "t3_screen",
            "t4_extract",
            "t4_review",
        ):
            self.assertIn(stage, calls)
        # Only the two closed-vocabulary payloads use provider-enforced schemas.
        self.assertIsNotNone(calls["t3_screen"].json_schema)
        self.assertIsNotNone(calls["t4_review"].json_schema)
        for stage in ("t1_analysis", "t2_evidence", "t2_data", "t4_extract"):
            self.assertIsNone(calls[stage].json_schema)
        for call in backend.calls:
            if call.json_schema is not None:
                self.assert_openai_strict_schema(
                    call.json_schema, "%s schema" % call.metadata.get("stage")
                )

        extract_prompt = calls["t4_extract"].task
        self.assertIn("MCP curation tool (required)", extract_prompt)
        self.assertIn("pepforge-curation", extract_prompt)
        self.assertIn("write_pending_record(record=", extract_prompt)
        self.assertIn("c_seq", extract_prompt)
        self.assertIn("{\"records\": [...]}", extract_prompt)
        for field in (
            "paper_id",
            "pmid",
            "doi",
            "entity_name_raw",
            "sequence",
            "metric_name",
            "value_op",
            "value_raw",
            "metric_unit",
            "quote_snippet",
            "components",
        ):
            self.assertIn(field, extract_prompt)
        review_prompt = calls["t4_review"].task
        self.assertIn("MCP review tools (required)", review_prompt)
        self.assertIn("read_pending_records", review_prompt)
        self.assertIn("submit_review_verdict(record_id=", review_prompt)
        self.assertIn('reviewer="agent_07"', review_prompt)

        no_mcp = ScriptedBackend(self.good_record_handler())
        no_mcp_summary, _run_dir, _cache = self.run_pipeline(
            no_mcp,
            overrides={
                "ablation.contract_source": "agent_hitl",
                "ablation.external_contract_path": None,
                "ablation.co_design_max_rounds": 1,
                "ablation.review_max_rounds": 1,
                "ablation.enable_mcp_gate": False,
            },
            corpus=corpus,
            run_name="run_without_mcp",
        )
        self.assertEqual(no_mcp_summary["counts"]["verified_records"], 1)
        no_mcp_extract = no_mcp.stage_calls("t4_extract")[0].task
        self.assertNotIn("MCP curation tool (required)", no_mcp_extract)
        self.assertNotIn("write_pending_record(record=", no_mcp_extract)
        self.assertIn("No curation MCP tool is mounted", no_mcp_extract)
        no_mcp_review = no_mcp.stage_calls("t4_review")[0].task
        self.assertNotIn("MCP review tools (required)", no_mcp_review)
        self.assertNotIn("submit_review_verdict(record_id=", no_mcp_review)

    def test_missing_agent_variant_raises_clear_error(self):
        skill_root = self.root / "partial_skill"
        (skill_root / "references").mkdir(parents=True)
        (skill_root / "SKILL.md").write_text("# Minimal skill\n", encoding="utf-8")
        (skill_root / "references" / "sql_contract.md").write_text(
            "# Contract\n", encoding="utf-8"
        )
        corpus = self.write_corpus([self.paper("paper-1")])
        cfg = self.make_config(
            **{
                "ablation.contract_source": "agent_hitl",
                "ablation.external_contract_path": None,
                "ablation.co_design_max_rounds": 1,
            }
        )
        with Orchestrator(
            cfg,
            run_dir=self.root / "missing_variant_run",
            backend=ScriptedBackend(lambda request, backend: _result({})),
            cache_dir=self.root / "missing_variant_cache",
            skill_root=skill_root,
        ) as orchestrator:
            with self.assertRaisesRegex(ValueError, "role guide"):
                orchestrator.run(
                    question=QUESTION,
                    corpus=corpus,
                    auto_approve=True,
                )

    def test_supplied_page_metadata_drives_risk_flag_vision(self):
        images = self.make_images(3)
        pages = [
            {"page": 1, "text": "x" * 200, "characters": 200, "images": 0},
            {"page": 2, "text": "", "characters": 0, "images": 3,
             "image_area_ratio": 0.9},
            {"page": 3, "text": "y" * 120, "characters": 120, "images": 0},
        ]
        paper = self.paper("paper-1", images=images)
        paper["pages"] = pages
        corpus = self.write_corpus([paper])

        def handler(request, backend):
            if request.metadata.get("stage") == "t4_extract":
                backend.observations["pages"] = sorted(
                    path.name for path in (request.workspace / "pages").glob("*.png")
                )
                return _result({"records": []})
            raise AssertionError("unexpected stage")

        backend = ScriptedBackend(handler)
        summary, _run_dir, _cache = self.run_pipeline(
            backend,
            overrides={"ablation.enable_screen": False},
            corpus=corpus,
            contract_path=self.contract_path,
            run_name="risk_from_pages",
        )
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(backend.observations["pages"], ["page_0002.png"])

        # An explicit requires_vision=false suppresses attachment even when
        # vision_pages is populated.
        explicit_paper = self.paper("paper-2", images=images)
        explicit_paper["risk_flags"] = {
            "requires_vision": False,
            "vision_pages": [2],
            "flags": [],
        }
        explicit_corpus = self.write_corpus(
            [explicit_paper], name="corpus_explicit.json"
        )

        def no_vision_handler(request, backend):
            if request.metadata.get("stage") == "t4_extract":
                backend.observations["pages"] = sorted(
                    path.name for path in (request.workspace / "pages").glob("*.png")
                )
                return _result({"records": []})
            raise AssertionError("unexpected stage")

        explicit_backend = ScriptedBackend(no_vision_handler)
        self.run_pipeline(
            explicit_backend,
            overrides={"ablation.enable_screen": False},
            corpus=explicit_corpus,
            contract_path=self.contract_path,
            run_name="risk_explicit_false",
        )
        self.assertEqual(explicit_backend.observations["pages"], [])

    def test_extractor_and_reviewer_direct_mcp_writes_are_not_duplicated(self):
        corpus = self.write_corpus([self.paper("paper-1")])

        def handler(request, _backend):
            stage = request.metadata.get("stage")
            gateway = pepforge_db_mcp.DatabaseGateway(
                request.metadata["database_path"],
                contract=request.metadata["contract_path"],
            )
            if stage == "t4_extract":
                record = dict(GOOD_RECORD)
                record["paper_id"] = request.paper_id
                gateway.write_pending_record(
                    record,
                    {"paper_id": request.paper_id, "text": PAPER_TEXT},
                    paper={"paper_id": request.paper_id},
                )
                # This competing JSON draft must be ignored because the agent
                # already wrote through MCP during the turn.
                return _result(
                    {
                        "records": [
                            {
                                **GOOD_RECORD,
                                "paper_id": request.paper_id,
                                "sequence": "KRK",
                                "entity_name_raw": "KRK peptide",
                            }
                        ]
                    }
                )
            if stage == "t4_review":
                pending = request.metadata.get("pending_records") or []
                if pending:
                    gateway.submit_review_verdict(
                        pending[0]["record_id"],
                        "verified",
                        "direct_agent_07",
                        notes="direct MCP review",
                        paper_text={"paper_id": request.paper_id, "text": PAPER_TEXT},
                        round_number=1,
                        max_rounds=2,
                    )
                return _result({"verdicts": []})
            raise AssertionError("unexpected stage: %r" % (stage,))

        backend = ScriptedBackend(handler)
        summary, run_dir, _cache = self.run_pipeline(
            backend,
            corpus=corpus,
            contract_path=self.contract_path,
        )
        self.assertEqual(summary["counts"]["verified_records"], 1)
        rows = self.db_rows(run_dir)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sequence_normalized"], "AKR")
        logs = self.review_logs(run_dir)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["reviewer"], "direct_agent_07")
        round_trace = self.read_jsonl(run_dir / "traces" / "paper-1" / "round_01.jsonl")
        summary_event = [
            event for event in round_trace if event.get("event") == "round_summary"
        ][-1]
        self.assertTrue(summary_event["direct_extraction_write"])

    def test_contract_aliases_and_defaults_survive_pydantic_validation(self):
        cfg = self.make_config()
        draft = {
            "version": "2.0.0-test",
            "name": "alias_topic",
            "activity_metrics": [
                {
                    "name": "mic",
                    "canonical_unit": "uM",
                    "units": [{"symbol": "uM", "canonical": True}],
                }
            ],
            "condition_fields": ["target_strain", "medium"],
            "entity": {"pattern": "^[AKR]+$", "min_len": 2, "max_len": 20},
        }
        prepared = prepare_contract_draft(draft, cfg, question=QUESTION)
        self.assertEqual(prepared["contract_version"], "2.0.0-test")
        self.assertEqual(prepared["topic"], "alias_topic")
        self.assertIn("activity_metrics", prepared)
        self.assertIn("condition_fields", prepared)
        compiled = db_compiler.normalize_contract(prepared)
        self.assertIn("mic", compiled.metrics)
        self.assertEqual(
            [condition.name for condition in compiled.core_conditions],
            ["target_strain", "medium"],
        )
        self.assertEqual(compiled.sequence_pattern, "^[AKR]+$")
        self.assertEqual(compiled.sequence_min, 2)
        self.assertEqual(compiled.sequence_max, 20)
        self.assertAlmostEqual(prepared["thresholds"]["min_s_rev"], 0.90)

    def test_contract_thresholds_follow_review_gate_only_when_missing(self):
        implicit = contract_dict()
        implicit.pop("thresholds", None)
        implicit_path = self.root / "implicit_contract.json"
        implicit_path.write_text(
            json.dumps(implicit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        corpus = self.write_corpus([self.paper("paper-1")])

        def handler(request, _backend):
            if request.metadata.get("stage") == "t4_extract":
                return _result({"records": []})
            raise AssertionError("unexpected stage")

        self.run_pipeline(
            ScriptedBackend(handler),
            overrides={
                "ablation.enable_screen": False,
                "ablation.review_gate.min_s_rev": 0.97,
                "ablation.review_gate.min_c_comp": 0.66,
            },
            corpus=corpus,
            contract_path=implicit_path,
            run_name="implicit_thresholds",
        )
        frozen = self.read_json(self.root / "implicit_thresholds" / "contract.json")
        self.assertAlmostEqual(frozen["thresholds"]["min_s_rev"], 0.97)
        self.assertAlmostEqual(frozen["thresholds"]["min_c_comp"], 0.66)

        explicit = contract_dict()
        explicit["thresholds"] = {
            "min_s_rev": 0.80,
            "min_c_comp": 0.40,
            "quote_match_threshold": 0.88,
        }
        explicit_path = self.root / "explicit_contract.json"
        explicit_path.write_text(
            json.dumps(explicit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        self.run_pipeline(
            ScriptedBackend(handler),
            overrides={
                "ablation.enable_screen": False,
                "ablation.review_gate.min_s_rev": 0.97,
                "ablation.review_gate.min_c_comp": 0.66,
            },
            corpus=corpus,
            contract_path=explicit_path,
            run_name="explicit_thresholds",
        )
        frozen = self.read_json(self.root / "explicit_thresholds" / "contract.json")
        self.assertAlmostEqual(frozen["thresholds"]["min_s_rev"], 0.80)
        self.assertAlmostEqual(frozen["thresholds"]["min_c_comp"], 0.40)
        self.assertAlmostEqual(frozen["thresholds"]["quote_match_threshold"], 0.88)

    def test_jsonl_corpus_and_max_papers_cap_processed_papers(self):
        corpus = self.root / "corpus.jsonl"
        corpus.write_text(
            "\n".join(
                json.dumps(entry, sort_keys=True)
                for entry in [self.paper("paper-1"), self.paper("paper-2")]
            )
            + "\n",
            encoding="utf-8",
        )
        backend = ScriptedBackend(self.good_record_handler())
        summary, run_dir, _cache = self.run_pipeline(
            backend,
            overrides={"ablation.enable_screen": False},
            corpus=corpus,
            contract_path=self.contract_path,
            max_papers=1,
        )
        self.assertEqual(summary["counts"]["candidates"], 2)
        self.assertEqual(summary["counts"]["screened_in"], 2)
        self.assertEqual(summary["counts"]["selected_papers"], 1)
        self.assertEqual(summary["counts"]["parsed_papers"], 1)
        self.assertEqual(summary["counts"]["verified_records"], 1)
        self.assertFalse((run_dir / "prepared" / "paper-2").exists())

    # ==================================================================
    # 5. CLI, factory and lifecycle
    # ==================================================================
    def test_dry_run_cli_validates_without_building_a_backend(self):
        run_dir = self.root / "dry_run"
        with mock.patch(
            "runner.orchestrate.build_backend",
            side_effect=AssertionError("dry-run must not build a backend"),
        ):
            with mock.patch("sys.stdout") as stdout:
                code = main(
                    [
                        "--config",
                        str(ROOT / "configs" / "presets" / "full_claude.yaml"),
                        "--run-dir",
                        str(run_dir),
                        "--dry-run",
                        "--override",
                        "experiment.seed=7",
                    ]
                )
        self.assertEqual(code, 0)
        self.assertTrue(stdout.write.called)
        resolved = self.read_json(run_dir / "resolved_config.json")
        self.assertEqual(resolved["experiment"]["seed"], 7)
        meta = self.read_json(run_dir / "run_meta.json")
        self.assertEqual(meta["status"], "validated")
        self.assertTrue(meta["dry_run"])
        self.assertEqual(meta["seed"], 7)

    def test_cli_parser_live_flags_and_t6_toggle(self):
        parser = build_parser()
        default = parser.parse_args(["--dry-run"])
        self.assertTrue(default.wrap_knowledge)
        self.assertEqual(default.cache_dir, Path("cache"))
        self.assertIsNone(default.profile_dir)
        self.assertIsNone(default.max_papers)
        self.assertFalse(default.auto_approve)
        skipped = parser.parse_args(["--skip-t6", "--max-papers", "2", "--auto-approve"])
        self.assertFalse(skipped.wrap_knowledge)
        self.assertEqual(skipped.max_papers, 2)
        self.assertTrue(skipped.auto_approve)
        wrapped = parser.parse_args(["--wrap-knowledge"])
        self.assertTrue(wrapped.wrap_knowledge)
        brief = parser.parse_args(["--brief", "question text"])
        self.assertEqual(brief.question, "question text")

    def test_runner_package_exports_public_entry_points(self):
        import runner

        self.assertIs(runner.Orchestrator, Orchestrator)
        self.assertIs(runner.build_backend, build_backend)
        self.assertIs(runner.run_pipeline, run_pipeline)
        for name in ("Orchestrator", "build_backend", "run_pipeline"):
            self.assertIn(name, dir(runner))
        with self.assertRaises(AttributeError):
            getattr(runner, "not_a_real_entry_point")

    def test_build_backend_factory_selects_every_backend(self):
        cases = (
            ("full_claude.yaml", "ClaudeSDKBackend"),
            ("full_codex.yaml", "CodexSDKBackend"),
            ("b0_pure_api_claude.yaml", "PureAPIBackend"),
        )
        for preset, expected in cases:
            with self.subTest(preset=preset):
                cfg = load_config(ROOT / "configs" / "presets" / preset)
                backend = build_backend(cfg)
                self.assertEqual(type(backend).__name__, expected)
                backend.close()

    def test_run_pipeline_returns_summary_and_closes_owned_backend(self):
        corpus = self.write_corpus([self.paper("paper-1")])
        backend = ScriptedBackend(self.good_record_handler())
        cfg = self.make_config()
        with mock.patch("runner.orchestrate.build_backend", return_value=backend):
            summary = run_pipeline(
                cfg,
                question=QUESTION,
                corpus=corpus,
                contract_path=self.contract_path,
                run_dir=self.root / "owned_run",
                cache_dir=self.root / "owned_cache",
            )
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["counts"]["verified_records"], 1)
        self.assertTrue(backend.closed)

    def test_backend_errors_are_redacted_in_traces_and_metadata(self):
        corpus = self.write_corpus([self.paper("paper-1")])

        def handler(request, _backend):
            if request.metadata.get("stage") == "t4_extract":
                return _result(
                    success=False,
                    output="",
                    error="provider failed with api_key=supersecret-token",
                )
            return _result({"verdicts": []})

        backend = ScriptedBackend(handler)
        summary, run_dir, _cache = self.run_pipeline(
            backend,
            corpus=corpus,
            contract_path=self.contract_path,
            wrap_knowledge=False,
        )
        self.assertEqual(summary["counts"]["verified_records"], 0)
        trace_text = (run_dir / "traces" / "pipeline.jsonl").read_text(
            encoding="utf-8"
        )
        meta_text = (run_dir / "run_meta.json").read_text(encoding="utf-8")
        self.assertNotIn("supersecret-token", trace_text)
        self.assertNotIn("supersecret-token", meta_text)
        self.assertIn("[REDACTED]", trace_text)


if __name__ == "__main__":
    unittest.main()
