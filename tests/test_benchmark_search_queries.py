"""Offline contracts for the eight-arm query benchmark (no Docker or network)."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import benchmark_search_queries as benchmark
from eval.run_matrix import assert_no_leak_mounts

try:
    from runner.backends.base import AgentResult, TraceRecord
except ImportError as exc:
    # The minimal evaluation venv has no pipeline dependencies.  Import only the
    # dependency-free base contracts, bypassing the SDK adapters' package-level
    # eager imports; production containers use the normal import above.
    if "configuration requires" not in str(exc):
        raise
    base_module = sys.modules.get("runner.backends.base")
    if base_module is None:
        spec = importlib.util.spec_from_file_location(
            "runner.backends.base", ROOT / "runner" / "backends" / "base.py"
        )
        base_module = importlib.util.module_from_spec(spec)
        sys.modules["runner.backends.base"] = base_module
        spec.loader.exec_module(base_module)
    for name in (
        "runner.backends.claude_sdk_backend",
        "runner.backends.codex_sdk_backend",
        "runner.backends.pure_api_backend",
    ):
        sys.modules.pop(name, None)
    package = types.ModuleType("runner.backends")
    package.__path__ = [str(ROOT / "runner" / "backends")]
    package.base = base_module
    sys.modules["runner.backends"] = package
    AgentResult = base_module.AgentResult
    TraceRecord = base_module.TraceRecord

from runner import query_worker


class _FakeBackend:
    def __init__(self, request_sink, response, *, audit=False):
        self.request_sink = request_sink
        self.response = response
        self.audit = audit
        self.closed = False

    def run_task(self, request):
        self.request_sink.append(request)
        if self.audit:
            server = request.mcp_servers["pepforge-search"]
            audit_path = Path(server["args"][server["args"].index("--audit-log") + 1])
            audit_path.write_text(
                json.dumps(
                    {
                        "valid": False,
                        "hit_count": 0,
                        "api_warnings": ["draft warning"],
                        "error": "authorization: audit-secret",
                    }
                )
                + "\n"
                + json.dumps({"valid": True, "hit_count": 42, "api_warnings": []})
                + "\n",
                encoding="utf-8",
            )
        return self.response

    def close(self):
        self.closed = True


class QueryWorkerTests(unittest.TestCase):
    def test_blank_never_reads_skills_and_has_no_mcp(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for backend in ("claude_sdk", "codex_sdk"):
                with self.subTest(backend=backend):
                    requests = []
                    output_dir = root / backend
                    response = AgentResult(
                        success=True,
                        output='{"query":"kinase[tiab]","rationale":"structured"}',
                        structured_output={"query": "kinase[tiab]", "rationale": "structured"},
                        trace=TraceRecord(
                            turns=2,
                            tool_calls=0,
                            uncached_input_tokens=2,
                            cached_input_tokens=3,
                            output_tokens=4,
                            duration_sec=1.25,
                        ),
                    )
                    backend_instance = _FakeBackend(requests, response)
                    result = query_worker.run_query_task(
                        backend,
                        "blank",
                        "pubmed",
                        "task-blank",
                        "Find relevant studies",
                        output_dir=output_dir,
                        skill_root=root / "skills" / "must-not-exist",
                        backend_factory=lambda name: backend_instance,
                    )
                    self.assertTrue(backend_instance.closed)
                    self.assertEqual(len(requests), 1)
                    request = requests[0]
                    self.assertEqual(request.mcp_servers, {})
                    self.assertEqual(request.skills, [])
                    self.assertEqual(request.add_dirs, [])
                    self.assertEqual(request.sandbox_mode, "read_only")
                    self.assertNotIn("search_syntax", request.system_prompt)
                    self.assertIn("PubMed", request.system_prompt)
                    self.assertEqual(request.json_schema, query_worker.QUERY_OUTPUT_SCHEMA)
                    if backend == "claude_sdk":
                        self.assertEqual(request.tools, [])
                        self.assertEqual(request.allowed_tools, [])
                        self.assertEqual(request.setting_sources, [])
                        self.assertIsNotNone(request.claude_config_dir)
                        self.assertFalse(request.claude_config_dir.exists())
                    self.assertFalse(request.workspace.exists())
                    self.assertTrue(result["success"])
                    self.assertEqual(result["query"], "kinase[tiab]")
                    self.assertEqual(result["trace"]["total_tokens"], 9)
                    self.assertEqual(result["audit_events"], [])
                    self.assertEqual(
                        sorted(path.name for path in output_dir.iterdir()), ["result.json"]
                    )

    def test_pepforge_inlines_references_mcp_audit_fallback_and_redaction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            skill_root = root / "skills" / "pepforge"
            agent_reference = skill_root / "references" / "agents" / "02_search_screen"
            agent_reference.mkdir(parents=True)
            (skill_root / "references" / "search_syntax.md").write_text(
                "SYNTAX_SENTINEL\ncustom dialect guidance", encoding="utf-8"
            )
            (agent_reference / "default.md").write_text(
                "AGENT_SENTINEL\ncustom search guidance", encoding="utf-8"
            )
            requests = []
            response = AgentResult(
                success=True,
                output=(
                    '```json\n{"query":"TITLE:kinase","rationale":'
                    '"token=visible-secret"}\n```\nAPI_KEY=super-secret\n'
                )
                + "x" * 2500,
                trace=TraceRecord(turns=3, tool_calls=2, output_tokens=5),
            )
            instance = _FakeBackend(requests, response, audit=True)
            with mock.patch.dict(
                os.environ, {"PEPFORGE_TEST_TOKEN": "environment-secret"}, clear=False
            ):
                result = query_worker.run_query_task(
                    "claude_sdk",
                    "pepforge",
                    "europepmc",
                    "task-pepforge",
                    "Research need",
                    output_dir=root / "run",
                    skill_root=skill_root,
                    backend_factory=lambda name: instance,
                )
            request = requests[0]
            self.assertIn("SYNTAX_SENTINEL", request.system_prompt)
            self.assertIn("AGENT_SENTINEL", request.system_prompt)
            self.assertIn("validate_search_query", request.system_prompt)
            self.assertIn("Europe PMC", request.system_prompt)
            self.assertEqual(request.tools, ["Read"])
            self.assertEqual(
                request.allowed_tools,
                [
                    "Read",
                    "mcp__pepforge-search__validate_search_query",
                    "mcp__pepforge-search__check_search_dialect",
                ],
            )
            self.assertEqual(request.add_dirs, [skill_root])
            self.assertEqual(request.setting_sources, [])
            self.assertEqual(request.sandbox_mode, "workspace_write")
            server = request.mcp_servers["pepforge-search"]
            self.assertEqual(server["command"], sys.executable)
            self.assertEqual(
                server["approved_tools"], ["validate_search_query", "check_search_dialect"]
            )
            self.assertEqual(
                Path(server["args"][0]), skill_root / "mcp" / "pepforge_search_mcp.py"
            )
            self.assertEqual(result["query"], "TITLE:kinase")
            self.assertNotIn("visible-secret", result["rationale"])
            self.assertNotIn("super-secret", result["raw_output"])
            self.assertNotIn("audit-secret", json.dumps(result))
            self.assertLessEqual(len(result["raw_output"]), 2000)
            self.assertEqual(len(result["audit_events"]), 2)
            self.assertTrue((root / "run" / "audit.jsonl").is_file())

    def test_pepforge_codex_uses_workspace_write_and_mcp(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            skill_root = root / "skill"
            (skill_root / "references" / "agents" / "02_search_screen").mkdir(parents=True)
            (skill_root / "references" / "search_syntax.md").write_text("syntax", encoding="utf-8")
            (skill_root / "references" / "agents" / "02_search_screen" / "default.md").write_text(
                "agent", encoding="utf-8"
            )
            requests = []
            response = AgentResult(
                success=True,
                structured_output={"query": "TITLE:test", "rationale": "ok"},
            )
            with mock.patch.dict(
                os.environ,
                {"PEPFORGE_SEARCH_PROXY": "http://host.docker.internal:7890"},
                clear=False,
            ):
                query_worker.run_query_task(
                    "codex_sdk",
                    "pepforge",
                    "pubmed",
                    "codex-pepforge",
                    "Need",
                    output_dir=root / "run",
                    skill_root=skill_root,
                    backend_factory=lambda name: _FakeBackend(requests, response),
                )
            request = requests[0]
            self.assertEqual(request.sandbox_mode, "workspace_write")
            self.assertIn("pepforge-search", request.mcp_servers)
            self.assertEqual(
                request.mcp_servers["pepforge-search"]["env"]["PEPFORGE_SEARCH_PROXY"],
                "http://host.docker.internal:7890",
            )
            self.assertEqual(request.add_dirs, [])
            self.assertIsNotNone(request.codex_home)
            self.assertFalse(request.codex_home.exists())

    def test_worker_source_is_domain_neutral_and_host_independent(self):
        source = (ROOT / "runner" / "query_worker.py").read_text(encoding="utf-8").casefold()
        for forbidden in ("hydroxy" + "apatite", "ena" + "mel", "den" + "tin", "h" + "ap"):
            self.assertNotIn(forbidden, source)
        self.assertNotIn("from eval", source)
        self.assertNotIn("import eval", source)
        self.assertNotIn("benchmarks/", source)


class DockerCommandTests(unittest.TestCase):
    def test_all_eight_arms_have_exact_leak_checked_mounts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / ".env").write_text("DO_NOT_MOUNT=1\n", encoding="utf-8")
            for arm in benchmark.DEFAULT_ARMS:
                with self.subTest(arm=arm):
                    mode, _, _ = benchmark.parse_arm(arm)
                    trial_dir = root / "out" / arm / "task1"
                    command = benchmark.build_trial_docker_command(
                        arm,
                        "task1",
                        "A neutral research need",
                        trial_dir,
                        repo_root=root,
                    )
                    volumes = [
                        command[index + 1]
                        for index, value in enumerate(command)
                        if value == "-v"
                    ]
                    checked = assert_no_leak_mounts(volumes, repo_root=root)
                    targets = {mount["target"] for mount in checked}
                    expected = {
                        "/opt/pepforge/configs",
                        "/opt/pepforge/runner",
                        "/templates/profile",
                        "/run",
                    }
                    if mode == "pepforge":
                        expected.add("/opt/pepforge/skills")
                    self.assertEqual(targets, expected)
                    self.assertEqual(len(volumes), len(expected))
                    self.assertEqual(
                        any(mount["target"] == "/opt/pepforge/skills" for mount in checked),
                        mode == "pepforge",
                    )
                    self.assertNotIn(
                        "skills",
                        " ".join(
                            mount["source"]
                            for mount in checked
                            if mode == "blank" and mount["target"] == "/templates/profile"
                        ).split(os.sep)[-1:],
                    )
                    joined = "\n".join(volumes)
                    self.assertNotIn("benchmarks", joined)
                    self.assertNotIn("eval", joined)
                    self.assertNotIn(".env", joined)
                    self.assertIn("--env-file", command)
                    self.assertEqual(command[command.index("--prompt") + 1], "A neutral research need")
                    self.assertIn("--rm", command)
                    self.assertIn("1536m", command)
                    self.assertIn("1.0", command)
                    self.assertIn("no-new-privileges", command)

    def test_blank_command_never_contains_oracle_or_identifier_arguments(self):
        with tempfile.TemporaryDirectory() as temporary:
            command = benchmark.build_trial_docker_command(
                "blank_codex_epmc",
                "safe-task",
                "Generate a query from this research prompt",
                Path(temporary) / "trial",
                repo_root=Path(temporary),
            )
            joined = " ".join(command)
            for forbidden in ("--seed", "--trap", "--oracle", "12345678", "87654321"):
                self.assertNotIn(forbidden, joined)
            self.assertNotIn("/opt/pepforge/skills:ro", joined)

    def test_loopback_proxy_is_rewritten_for_search_only(self):
        args = benchmark._docker_proxy_args(
            {"HTTPS_PROXY": "http://127.0.0.1:7890"}
        )
        self.assertEqual(
            args,
            [
                "-e",
                "PEPFORGE_SEARCH_PROXY=http://host.docker.internal:7890",
                "--add-host",
                "host.docker.internal:host-gateway",
            ],
        )
        self.assertEqual(benchmark._docker_proxy_args({}), [])

    def test_repeat_k_expands_stability_tasks(self):
        tasks = [
            {"task_id": "t1", "prompt": "one"},
            {"task_id": "t2", "prompt": "two"},
        ]
        expanded = benchmark.expand_tasks(tasks, ["t1"], repeat_task="t1", repeat_k=2)
        self.assertEqual(
            [task["task_id"] for task in expanded], ["t1", "t1_rep1", "t1_rep2"]
        )
        self.assertEqual(
            [task["_base_task_id"] for task in expanded], ["t1", "t1", "t1"]
        )


class EvaluationTests(unittest.TestCase):
    def test_four_layers_cache_oracles_and_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            out_dir = root / "out"
            epmc_query = "(AMP OR TITLE:kinase[tiab])"
            pubmed_query = '(AMP AND "antimicrobial peptide")'
            task = {
                "task_id": "task1",
                "prompt": "Neutral research need",
                "seed_pmids": ["2", "1"],
                "trap_pmids": ["9"],
                "min_hits": 10,
                "max_hits": 100,
                "oracle": {
                    "pubmed_query": pubmed_query,
                    "europepmc_query": epmc_query,
                },
            }
            tasks_path = root / "tasks.json"
            tasks_path.write_text(json.dumps([task]), encoding="utf-8")

            epmc_dir = out_dir / "trials" / "pepforge_claude_epmc" / "task1_rep1"
            pubmed_dir = out_dir / "trials" / "blank_claude_pubmed" / "task1"
            epmc_dir.mkdir(parents=True)
            pubmed_dir.mkdir(parents=True)
            epmc_result = {
                "task_id": "task1_rep1",
                "backend": "claude_sdk",
                "mode": "pepforge",
                "source": "europepmc",
                "model": "test-model",
                "success": True,
                "query": epmc_query,
                "trace": {
                    "duration_sec": 8.0,
                    "turns": 4,
                    "tool_calls": 2,
                    "total_tokens": 25,
                    "cost_usd": 0.02,
                },
                "audit_events": [
                    {"valid": False, "hit_count": 0, "api_warnings": ["bad draft"]},
                    {"valid": True, "hit_count": 50, "api_warnings": []},
                ],
            }
            pubmed_result = {
                "task_id": "task1",
                "backend": "claude_sdk",
                "mode": "blank",
                "source": "pubmed",
                "success": True,
                "query": pubmed_query,
                "trace": {"duration_sec": 3, "turns": 1, "total_tokens": 10},
                "audit_events": [],
            }
            (epmc_dir / "result.json").write_text(json.dumps(epmc_result), encoding="utf-8")
            (pubmed_dir / "result.json").write_text(
                json.dumps(pubmed_result), encoding="utf-8"
            )
            calls = []

            def fake_validate(query, *, source, seed_pmids, trap_pmids):
                calls.append((query, source, tuple(seed_pmids), tuple(trap_pmids)))
                is_epmc = source == "europepmc"
                return {
                    "query": query,
                    "source": source,
                    "valid": True,
                    "dialect_valid": True,
                    "dialect_errors": [],
                    "api_syntax_valid": True,
                    "api_warnings": ["quotedphrasesnotfound"] if is_epmc else [],
                    "hit_count": 50 if is_epmc else 5,
                    "seed_recall": 1.0 if is_epmc else 0.5,
                    "trap_exclusion_rate": 1.0 if is_epmc else 0.0,
                }

            outcome = benchmark.evaluate_benchmark(
                tasks_path,
                out_dir,
                validator=fake_validate,
                request_interval_sec=0,
                concurrency=3,
            )
            self.assertEqual(len(calls), 2, "identical query/source/identifier tuples must share cache")
            self.assertTrue(all(call[2] == ("1", "2") for call in calls))
            self.assertTrue(all(call[3] == ("9",) for call in calls))
            rows = {row["arm"]: row for row in outcome["trials"] if row["arm"] in (
                "pepforge_claude_epmc", "blank_claude_pubmed"
            )}
            epmc = rows["pepforge_claude_epmc"]
            self.assertEqual(epmc["base_task_id"], "task1")
            self.assertEqual(epmc["strict_svr"], 1.0)
            self.assertTrue(epmc["cross_dialect_leak"])
            self.assertTrue(epmc["has_warnings"])
            self.assertTrue(epmc["has_bare_acronym_trap"])
            self.assertTrue(epmc["nonempty"])
            self.assertTrue(epmc["sane_hits"])
            self.assertEqual(epmc["seed_recall"], 1.0)
            self.assertEqual(epmc["trap_exclusion_rate"], 1.0)
            self.assertTrue(epmc["joint_pass"])
            self.assertTrue(epmc["used_mcp"])
            self.assertEqual(epmc["mcp_calls"], 2)
            self.assertTrue(epmc["self_corrected"])
            self.assertEqual(epmc["total_tokens"], 25)

            pubmed = rows["blank_claude_pubmed"]
            self.assertFalse(pubmed["has_bare_acronym_trap"])
            self.assertFalse(pubmed["sane_hits"])
            self.assertFalse(pubmed["perfect_seed_recall"])
            self.assertFalse(pubmed["perfect_trap_exclusion"])
            self.assertFalse(pubmed["joint_pass"])
            self.assertFalse(pubmed["self_corrected"])
            summary = outcome["summary"]
            self.assertEqual(summary["n_trials"], 4)
            self.assertIn("oracle_pubmed", summary["arms"])
            self.assertIn("oracle_epmc", summary["arms"])
            self.assertEqual(
                summary["arms"]["pepforge_claude_epmc"]["joint_pass_rate"], 1.0
            )
            self.assertEqual(summary["cache"]["misses"], 2)
            self.assertEqual(summary["cache"]["hits"], 2)

            cache = json.loads((out_dir / "eval_cache.json").read_text(encoding="utf-8"))
            self.assertEqual(len(cache), 2)
            expected_key = benchmark.LiveQueryEvaluator.cache_key(
                "europepmc", epmc_query, ["1", "2"], ["9"]
            )
            self.assertIn(expected_key, cache)
            with (out_dir / "eval_trials.csv").open(encoding="utf-8", newline="") as handle:
                csv_rows = list(csv.DictReader(handle))
            self.assertEqual(len(csv_rows), 4)
            self.assertIn("joint_pass", csv_rows[0])
            markdown = (out_dir / "eval_tables.md").read_text(encoding="utf-8")
            self.assertIn("# Search query benchmark evaluation", markdown)
            self.assertIn("pepforge_claude_epmc", markdown)
            self.assertIn("oracle_epmc", markdown)

            second_validator = mock.Mock(side_effect=AssertionError("cache was not reused"))
            second = benchmark.evaluate_benchmark(
                tasks_path,
                out_dir,
                validator=second_validator,
                request_interval_sec=0,
            )
            second_validator.assert_not_called()
            self.assertEqual(second["summary"]["cache"]["hits"], 4)
            self.assertEqual(second["summary"]["cache"]["misses"], 0)

    def test_invalid_query_and_purity_edge_cases(self):
        result = {
            "task_id": "bad",
            "source": "pubmed",
            "success": False,
            "query": "TITLE:test",
            "trace": {},
            "audit_events": [],
        }
        validation = {
            "valid": False,
            "dialect_valid": False,
            "dialect_errors": ["Europe PMC field prefix 'TITLE:' is not valid in PubMed queries"],
            "api_syntax_valid": False,
            "api_warnings": [],
            "hit_count": 0,
            "seed_recall": None,
            "trap_exclusion_rate": 1.0,
        }
        row = benchmark.evaluate_trial(result, {"task_id": "bad", "min_hits": 1}, validation)
        self.assertEqual(row["strict_svr"], 0.0)
        self.assertFalse(row["valid"])
        self.assertTrue(row["cross_dialect_leak"])
        self.assertFalse(row["nonempty"])
        self.assertFalse(row["sane_hits"])
        self.assertFalse(row["joint_pass"])
        self.assertTrue(benchmark.detect_cross_dialect_leak("TITLE:test", "pubmed"))
        self.assertTrue(benchmark.has_bare_acronym_trap("HAp AND calcium"))
        self.assertTrue(benchmark.has_bare_acronym_trap("HAp OR hydroxyapatite"))
        self.assertTrue(
            benchmark.has_bare_acronym_trap('("HAp"[tiab] OR "hydroxyapatite"[tiab]) AND "peptide"[tiab]')
        )
        self.assertTrue(
            benchmark.has_bare_acronym_trap("BBB OR blood-brain barrier")
        )
        self.assertFalse(
            benchmark.has_bare_acronym_trap('("HAp"[tiab] AND "hydroxyapatite"[tiab]) AND "peptide"[tiab]')
        )
        self.assertFalse(
            benchmark.has_bare_acronym_trap('"HAp-binding"[tiab] OR "hydroxyapatite"[tiab]')
        )
        self.assertFalse(
            benchmark.has_bare_acronym_trap('"RGD peptide"[tiab] OR "Arg-Gly-Asp"[tiab]')
        )
        self.assertTrue(
            benchmark.has_bare_acronym_trap('"RGD"[tiab] OR "Arg-Gly-Asp"[tiab]')
        )
        self.assertFalse(
            benchmark.has_bare_acronym_trap('("RGD"[tiab] AND "peptide"[tiab]) OR "Arg-Gly-Asp"[tiab]')
        )
        self.assertFalse(
            benchmark.has_bare_acronym_trap('"collagen-mimetic peptide" AND CMP')
        )
        self.assertFalse(
            benchmark.has_bare_acronym_trap('"HIV-1 TAT" AND "TAT peptide"')
        )

    def test_cache_key_is_identifier_order_independent(self):
        first = benchmark.LiveQueryEvaluator.cache_key(
            "pubmed", "kinase", ["2", "1"], ["9", "8"]
        )
        second = benchmark.LiveQueryEvaluator.cache_key(
            "pubmed", "kinase", ["1", "2"], ["8", "9"]
        )
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
