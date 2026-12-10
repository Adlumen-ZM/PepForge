"""Host-only eight-arm query-generation benchmark and four-layer evaluator.

``run`` executes isolated Docker workers with only explicitly allow-listed
mounts. ``evaluate`` validates final and oracle queries against each live API,
using a deterministic on-disk cache, then writes trial CSV, per-arm JSON and a
Markdown report. Seed/trap identifiers and oracle queries stay on the host.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from eval.common import REPO_ROOT, mean, median, utc_now, write_json_atomic
from eval.eval_retrieval import svr_breakdown
from eval.run_matrix import assert_no_leak_mounts

_SCRIPTS_DIR = REPO_ROOT / "skills" / "pepforge" / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from search_fetch import validate_query  # noqa: E402  (skill script, not a package)

DEFAULT_IMAGE = "pepforge-runner:v0.1.0"
DEFAULT_ARMS: tuple[str, ...] = (
    "blank_claude_pubmed",
    "blank_claude_epmc",
    "blank_codex_pubmed",
    "blank_codex_epmc",
    "pepforge_claude_pubmed",
    "pepforge_claude_epmc",
    "pepforge_codex_pubmed",
    "pepforge_codex_epmc",
)
_ARM_SPECS: dict[str, tuple[str, str, str]] = {
    "blank_claude_pubmed": ("blank", "claude_sdk", "pubmed"),
    "blank_claude_epmc": ("blank", "claude_sdk", "europepmc"),
    "blank_codex_pubmed": ("blank", "codex_sdk", "pubmed"),
    "blank_codex_epmc": ("blank", "codex_sdk", "europepmc"),
    "pepforge_claude_pubmed": ("pepforge", "claude_sdk", "pubmed"),
    "pepforge_claude_epmc": ("pepforge", "claude_sdk", "europepmc"),
    "pepforge_codex_pubmed": ("pepforge", "codex_sdk", "pubmed"),
    "pepforge_codex_epmc": ("pepforge", "codex_sdk", "europepmc"),
}

_EPMC_PREFIX_RE = re.compile(
    r"\b(?:TITLE|ABSTRACT|AUTH|JOURNAL|PUB_YEAR|FIRST_PDATE|PUB_TYPE|SRC|"
    r"OPEN_ACCESS|HAS_FT|EXT_ID|DOI|LANG|KW|FULL_TEXT)\s*:",
    re.IGNORECASE,
)
_PUBMED_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_EPMC_DATE_RANGE_RE = re.compile(
    r"^\s*\d{4}(?:[-/]\d{1,2}[-/]\d{1,2})?\s+TO\s+"
    r"\d{4}(?:[-/]\d{1,2}[-/]\d{1,2})?\s*$"
)
_AMBIGUOUS_ACRONYM_RE = re.compile(r"\b(HAp|HAP|BBB|CMP|CBP|AMP|CPP|TAT|RGD)\b")
_ACRONYM_PHRASE_QUALIFIER_RE = re.compile(
    r"\b(?:peptides?|motifs?|domains?|sequences?|fusions?|transduction|hiv(?:\s*-\s*1)?|conjugat\w*|modif\w*|mediated|functionalized|binding)\b",
    re.IGNORECASE,
)
_ACRONYM_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "HAp": ("hydroxyapatite", "hydroxylapatite"),
    "HAP": ("hydroxyapatite", "hydroxylapatite"),
    "BBB": ("blood-brain barrier", "blood brain barrier"),
    "CMP": (
        "collagen-mimetic peptide",
        "collagen mimetic peptide",
        "casein macropeptide",
        "caseinophosphopeptide",
        "cytidine monophosphate",
        "calcium metaphosphate",
    ),
    "CBP": (
        "collagen-binding peptide",
        "collagen binding peptide",
        "calcium-binding protein",
        "calcium binding protein",
        "calcium-binding peptide",
        "calcium binding peptide",
        "CREB-binding protein",
        "CREB binding protein",
    ),
    "AMP": ("antimicrobial peptide", "adenosine monophosphate"),
    "CPP": (
        "cell-penetrating peptide",
        "cell penetrating peptide",
        "casein phosphopeptide",
        "caseinophosphopeptide",
    ),
    "TAT": (
        "transactivator of transcription",
        "trans-activator of transcription",
        "tyrosine aminotransferase",
    ),
    "RGD": (
        "Arg-Gly-Asp",
        "arginine-glycine-aspartic acid",
        "arginine glycine aspartic acid",
        "integrin",
        "peptide",
        "peptides",
    ),
}

TRIAL_COLUMNS: tuple[str, ...] = (
    "arm",
    "task_id",
    "base_task_id",
    "backend",
    "mode",
    "source",
    "model",
    "success",
    "error",
    "query",
    "strict_svr",
    "valid",
    "api_syntax_valid",
    "dialect_valid",
    "cross_dialect_leak",
    "has_warnings",
    "has_bare_acronym_trap",
    "nonempty",
    "sane_hits",
    "hit_count",
    "seed_recall",
    "perfect_seed_recall",
    "trap_exclusion_rate",
    "perfect_trap_exclusion",
    "joint_pass",
    "duration_sec",
    "turns",
    "tool_calls",
    "total_tokens",
    "cost_usd",
    "mcp_calls",
    "used_mcp",
    "self_corrected",
)


def parse_arm(arm: str) -> tuple[str, str, str]:
    """Return ``(mode, backend, source)`` for one of the eight fixed arms."""

    try:
        return _ARM_SPECS[arm]
    except KeyError as exc:
        raise ValueError(f"Unknown benchmark arm: {arm}") from exc


def _trial_path_component(value: str) -> str:
    text = str(value).strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", text) or text in {".", ".."}:
        raise ValueError(f"Unsafe task identifier for trial path: {value!r}")
    return text


def _rewrite_loopback_proxy(proxy_url: str) -> str:
    """Translate host loopback proxies (127.0.0.1/localhost) for Docker containers."""

    text = str(proxy_url or "").strip()
    if not text:
        return ""
    parsed = urllib.parse.urlparse(text) if "://" in text else urllib.parse.urlparse(f"http://{text}")
    host = (parsed.hostname or "").lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        return text
    auth = ""
    if parsed.username is not None:
        auth = urllib.parse.quote(parsed.username, safe="")
        if parsed.password is not None:
            auth += ":" + urllib.parse.quote(parsed.password, safe="")
        auth += "@"
    port = f":{parsed.port}" if parsed.port else ""
    netloc = f"{auth}host.docker.internal{port}"
    return urllib.parse.urlunparse(parsed._replace(netloc=netloc))


def _docker_proxy_args(env: Mapping[str, str] | None = None) -> list[str]:
    """Pass ``PEPFORGE_SEARCH_PROXY`` so external literature APIs work behind local proxies."""

    source_env = os.environ if env is None else env
    raw_proxy = (
        source_env.get("PEPFORGE_SEARCH_PROXY")
        or source_env.get("HTTPS_PROXY")
        or source_env.get("https_proxy")
        or source_env.get("HTTP_PROXY")
        or source_env.get("http_proxy")
        or ""
    ).strip()
    rewritten = _rewrite_loopback_proxy(raw_proxy)
    if not rewritten:
        return []
    args = ["-e", f"PEPFORGE_SEARCH_PROXY={rewritten}"]
    if "host.docker.internal" in rewritten:
        args.extend(["--add-host", "host.docker.internal:host-gateway"])
    return args


def build_trial_docker_command(
    arm: str,
    task_id: str,
    prompt: str,
    trial_dir: str | Path,
    *,
    repo_root: str | Path = REPO_ROOT,
    image: str = DEFAULT_IMAGE,
    env_file: str | Path | None = None,
    model: str = "",
    reasoning_effort: str = "low",
    timeout_sec: int = 300,
    max_turns: int = 8,
) -> list[str]:
    """Build one leak-checked command without exposing evaluation-only inputs."""

    mode, backend, source = parse_arm(arm)
    root = Path(repo_root).expanduser().resolve()
    run_dir = Path(trial_dir).expanduser().resolve()
    safe_task_id = _trial_path_component(task_id)
    if not str(prompt).strip():
        raise ValueError("Trial prompt must not be empty")

    volumes = [
        f"{(root / 'configs').resolve()}:/opt/pepforge/configs:ro",
        f"{(root / 'runner').resolve()}:/opt/pepforge/runner:ro",
        f"{(root / 'docker' / 'profiles' / mode).resolve()}:/templates/profile:ro",
        f"{run_dir}:/run:rw",
    ]
    if mode == "pepforge":
        volumes.insert(3, f"{(root / 'skills').resolve()}:/opt/pepforge/skills:ro")
    assert_no_leak_mounts(volumes, repo_root=root)

    command = [
        "docker",
        "run",
        "--rm",
        "--memory",
        "1536m",
        "--cpus",
        "1.0",
        "--pids-limit",
        "256",
        "--security-opt",
        "no-new-privileges",
        "-e",
        "PYTHONUNBUFFERED=1",
    ]
    command.extend(_docker_proxy_args())
    selected_env = Path(env_file).expanduser() if env_file is not None else root / ".env"
    if selected_env.is_file():
        command.extend(["--env-file", str(selected_env.resolve())])
    for volume in volumes:
        command.extend(["-v", volume])
    command.extend(
        [
            image,
            "python",
            "-m",
            "runner.query_worker",
            "--backend",
            backend,
            "--mode",
            mode,
            "--source",
            source,
            "--task-id",
            safe_task_id,
            "--prompt",
            prompt,
            "--output-dir",
            "/run",
            "--model",
            model,
            "--reasoning-effort",
            reasoning_effort,
            "--timeout-sec",
            str(int(timeout_sec)),
            "--max-turns",
            str(int(max_turns)),
            "--skill-root",
            "/opt/pepforge/skills/pepforge",
        ]
    )
    # Validate the final mount sequence as well as the source list above.
    assert_no_leak_mounts(
        [command[index + 1] for index, value in enumerate(command) if value == "-v"],
        repo_root=root,
    )
    return command


def load_tasks(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate a task list without exposing its oracle fields to workers."""

    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8-sig"))
    if isinstance(payload, Mapping):
        payload = payload.get("tasks")
    if not isinstance(payload, Sequence) or isinstance(payload, (str, bytes, bytearray)):
        raise ValueError("tasks.json must contain a task array or an object with a tasks array")
    tasks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in payload:
        if not isinstance(raw, Mapping):
            raise ValueError("Each query benchmark task must be a JSON object")
        task = dict(raw)
        task_id = _trial_path_component(str(task.get("task_id") or task.get("id") or ""))
        if task_id in seen:
            raise ValueError(f"Duplicate task_id: {task_id}")
        if not isinstance(task.get("prompt"), str) or not task["prompt"].strip():
            raise ValueError(f"Task {task_id} needs a non-empty prompt")
        task["task_id"] = task_id
        tasks.append(task)
        seen.add(task_id)
    return tasks


def expand_tasks(
    tasks: Sequence[Mapping[str, Any]],
    task_ids: Sequence[str] | None = None,
    *,
    repeat_task: str | None = None,
    repeat_k: int = 1,
) -> list[dict[str, Any]]:
    """Select tasks and append ``_rep1`` ... ``_repk`` stability trials."""

    if repeat_k < 1:
        raise ValueError("repeat_k must be at least one")
    by_id = {str(task.get("task_id") or task.get("id")): dict(task) for task in tasks}
    selected_ids = list(task_ids) if task_ids else list(by_id)
    missing = [task_id for task_id in selected_ids if task_id not in by_id]
    if missing:
        raise ValueError(f"Unknown task id(s): {', '.join(missing)}")
    if repeat_task is not None and repeat_task not in by_id:
        raise ValueError(f"Unknown repeat task id: {repeat_task}")

    expanded: list[dict[str, Any]] = []
    for task_id in selected_ids:
        task = by_id[task_id]
        task["task_id"] = task_id
        task["_base_task_id"] = task_id
        expanded.append(task)
    if repeat_task is not None and repeat_task in selected_ids:
        for repetition in range(1, repeat_k + 1):
            task = dict(by_id[repeat_task])
            task["task_id"] = f"{repeat_task}_rep{repetition}"
            task["_base_task_id"] = repeat_task
            expanded.append(task)
    return expanded


def _read_result(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return dict(payload) if isinstance(payload, Mapping) else None


def run_benchmark(
    tasks_path: str | Path,
    out_dir: str | Path,
    *,
    arms: Sequence[str] = DEFAULT_ARMS,
    task_ids: Sequence[str] | None = None,
    repeat_task: str | None = None,
    repeat_k: int = 1,
    concurrency: int = 4,
    resume: bool = False,
    rerun_failed: bool = False,
    dry_run: bool = False,
    repo_root: str | Path = REPO_ROOT,
    image: str = DEFAULT_IMAGE,
    env_file: str | Path | None = None,
    model: str = "",
    reasoning_effort: str = "low",
    timeout_sec: int = 300,
    max_turns: int = 8,
    echo: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Expand and execute trials, checkpointing each completion under a lock."""

    if concurrency < 1:
        raise ValueError("concurrency must be at least one")
    selected_arms = list(arms)
    for arm in selected_arms:
        parse_arm(arm)
    root = Path(repo_root).expanduser().resolve()
    destination = Path(out_dir).expanduser().resolve()
    tasks = expand_tasks(
        load_tasks(tasks_path), task_ids, repeat_task=repeat_task, repeat_k=repeat_k
    )
    plans = [
        {
            "arm": arm,
            "task_id": task["task_id"],
            "base_task_id": task["_base_task_id"],
            "prompt": task["prompt"],
            "trial_dir": destination / "trials" / arm / task["task_id"],
        }
        for arm in selected_arms
        for task in tasks
    ]

    if dry_run:
        for plan in plans:
            command = build_trial_docker_command(
                plan["arm"],
                plan["task_id"],
                plan["prompt"],
                plan["trial_dir"],
                repo_root=root,
                image=image,
                env_file=env_file,
                model=model,
                reasoning_effort=reasoning_effort,
                timeout_sec=timeout_sec,
                max_turns=max_turns,
            )
            echo(shlex.join(command))
        return {"planned": len(plans), "completed": 0, "skipped": 0, "dry_run": True}

    destination.mkdir(parents=True, exist_ok=True)
    progress_path = destination / "progress.jsonl"
    progress_lock = threading.Lock()

    def checkpoint(record: Mapping[str, Any]) -> None:
        with progress_lock:
            with progress_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True, default=str) + "\n")
                handle.flush()

    def execute(plan: Mapping[str, Any]) -> dict[str, Any]:
        arm = str(plan["arm"])
        task_id = str(plan["task_id"])
        trial_dir = Path(plan["trial_dir"])
        result_path = trial_dir / "result.json"
        existing = _read_result(result_path)
        if resume and existing is not None:
            if existing.get("success") is True or not rerun_failed:
                record = {
                    "timestamp_utc": utc_now(),
                    "arm": arm,
                    "task_id": task_id,
                    "base_task_id": plan["base_task_id"],
                    "status": "skipped",
                    "trial_dir": str(trial_dir),
                }
                checkpoint(record)
                return record

        command = build_trial_docker_command(
            arm,
            task_id,
            str(plan["prompt"]),
            trial_dir,
            repo_root=root,
            image=image,
            env_file=env_file,
            model=model,
            reasoning_effort=reasoning_effort,
            timeout_sec=timeout_sec,
            max_turns=max_turns,
        )
        trial_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
                timeout=max(60, int(timeout_sec) + 60),
            )
            returncode = completed.returncode
            status = "completed" if returncode == 0 else "failed"
            error = None
            if completed.stdout:
                (trial_dir / "docker.stdout.log").write_text(
                    completed.stdout, encoding="utf-8", newline="\n"
                )
            if completed.stderr:
                (trial_dir / "docker.stderr.log").write_text(
                    completed.stderr, encoding="utf-8", newline="\n"
                )
        except subprocess.TimeoutExpired:
            returncode = 124
            status = "timeout"
            error = f"Docker trial exceeded {max(60, int(timeout_sec) + 60)} seconds"
        except OSError as exc:
            returncode = 1
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
        record = {
            "timestamp_utc": utc_now(),
            "arm": arm,
            "task_id": task_id,
            "base_task_id": plan["base_task_id"],
            "status": status,
            "returncode": returncode,
            "duration_sec": time.monotonic() - started,
            "result_exists": result_path.is_file(),
            "error": error,
            "trial_dir": str(trial_dir),
        }
        checkpoint(record)
        return record

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        records = list(pool.map(execute, plans))
    return {
        "planned": len(plans),
        "completed": sum(record["status"] == "completed" for record in records),
        "skipped": sum(record["status"] == "skipped" for record in records),
        "failed": sum(record["status"] in {"failed", "timeout"} for record in records),
        "dry_run": False,
        "records": records,
    }


class LiveQueryEvaluator:
    """Serialize polite live requests and atomically maintain a deterministic cache."""

    def __init__(
        self,
        cache_path: str | Path,
        *,
        validator: Callable[..., Mapping[str, Any]] | None = None,
        request_interval_sec: float = 0.34,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.validator = validator
        self.request_interval_sec = max(0.0, float(request_interval_sec))
        self._lock = threading.Lock()
        self._last_request_started: float | None = None
        self._last_request_by_source: dict[str, float] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        try:
            loaded = json.loads(self.cache_path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            loaded = {}
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read evaluation cache {self.cache_path}: {exc}") from exc
        if not isinstance(loaded, Mapping):
            raise ValueError("Evaluation cache must be a JSON object keyed by query hashes")
        self.cache: dict[str, Any] = dict(loaded)

    @staticmethod
    def cache_key(
        source: str,
        query: str,
        seed_pmids: Sequence[str],
        trap_pmids: Sequence[str],
    ) -> str:
        material = json.dumps(
            {
                "source": source,
                "query": query,
                "seed_pmids": sorted(str(item) for item in seed_pmids),
                "trap_pmids": sorted(str(item) for item in trap_pmids),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def evaluate(
        self,
        query: str,
        *,
        source: str,
        seed_pmids: Sequence[str] = (),
        trap_pmids: Sequence[str] = (),
    ) -> dict[str, Any]:
        key = self.cache_key(source, query, seed_pmids, trap_pmids)
        with self._lock:
            if key in self.cache:
                self.cache_hits += 1
                cached = self.cache[key]
                return dict(cached) if isinstance(cached, Mapping) else {"valid": False}
            interval = self.request_interval_sec
            if self.validator is None and interval > 0 and source == "europepmc":
                interval = max(interval, 1.1)
            last_started = self._last_request_by_source.get(source, self._last_request_started)
            if last_started is not None:
                remaining = interval - (time.monotonic() - last_started)
                if remaining > 0:
                    time.sleep(remaining)
            now = time.monotonic()
            self._last_request_started = now
            self._last_request_by_source[source] = now
            self.cache_misses += 1
            validator = self.validator or validate_query
            try:
                validation = validator(
                    query,
                    source=source,
                    seed_pmids=list(seed_pmids),
                    trap_pmids=list(trap_pmids),
                )
            except Exception as exc:
                # Network failures remain visible but are not cached permanently.
                return {
                    "query": query,
                    "source": source,
                    "valid": False,
                    "dialect_valid": False,
                    "dialect_errors": [],
                    "api_syntax_valid": False,
                    "api_errors": [f"{type(exc).__name__}: {exc}"],
                    "api_warnings": [],
                    "hit_count": None,
                    "seed_recall": None,
                    "trap_exclusion_rate": None,
                }
            clean = dict(validation) if isinstance(validation, Mapping) else {"valid": False}
            self.cache[key] = clean
            write_json_atomic(self.cache_path, self.cache)
            return dict(clean)


def detect_cross_dialect_leak(
    query: str,
    source: str,
    dialect_errors: Any = (),
) -> bool:
    """Detect source-inappropriate tags in either syntax or validator diagnostics."""

    errors = " ".join(str(item) for item in _string_list(dialect_errors)).casefold()
    if source == "europepmc":
        for match in _PUBMED_BRACKET_RE.finditer(query):
            content = match.group(1)
            if content.strip().startswith("[") or _EPMC_DATE_RANGE_RE.fullmatch(content):
                continue
            if re.match(r"^\s*[A-Za-z]", content):
                return True
        return "pubmed" in errors and ("tag" in errors or "cross_dialect" in errors)
    if source == "pubmed":
        return bool(_EPMC_PREFIX_RE.search(query)) or "europe pmc field prefix" in errors
    return False


def _normalized_words(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.casefold()).split())


def _split_top_level_or(expr: str) -> list[tuple[int, int]]:
    """Return ``(start, end)`` spans for top-level ``OR`` branches outside quotes."""

    spans: list[tuple[int, int]] = []
    depth = 0
    in_quotes = False
    branch_start = 0
    length = len(expr)
    index = 0
    while index < length:
        char = expr[index]
        if char == '"' and (index == 0 or expr[index - 1] != "\\"):
            in_quotes = not in_quotes
        elif not in_quotes:
            if char == "(":
                depth += 1
            elif char == ")":
                depth = max(0, depth - 1)
            elif (
                depth == 0
                and expr[index : index + 2] == "OR"
                and (index == 0 or not (expr[index - 1].isalnum() or expr[index - 1] == "_"))
                and (index + 2 == length or not (expr[index + 2].isalnum() or expr[index + 2] == "_"))
            ):
                spans.append((branch_start, index))
                index += 2
                branch_start = index
                continue
        index += 1
    spans.append((branch_start, length))
    return spans


def _narrow_or_branch(expr: str, pos: int) -> str:
    """Keep only the active ``OR`` branch at each nesting level containing ``pos``."""

    spans = _split_top_level_or(expr)
    if len(spans) > 1:
        for start, end in spans:
            if start <= pos <= end:
                return _narrow_or_branch(expr[start:end], pos - start)
    # Descend into any parenthesized group wrapping `pos` so sibling OR branches
    # inside nested clauses do not mask an unqualified bare acronym branch.
    in_quotes = False
    stack: list[int] = []
    groups: list[tuple[int, int]] = []
    for index, char in enumerate(expr):
        if char == '"' and (index == 0 or expr[index - 1] != "\\"):
            in_quotes = not in_quotes
        elif not in_quotes:
            if char == "(":
                stack.append(index)
            elif char == ")" and stack:
                start = stack.pop()
                if start < pos < index:
                    groups.append((start, index))
    if not groups:
        return expr
    # Pick outermost parenthesized group around pos, narrow its interior, and splice back.
    start, end = max(groups, key=lambda pair: pair[1] - pair[0])
    narrowed_inner = _narrow_or_branch(expr[start + 1 : end], pos - (start + 1))
    return f"{expr[:start]}({narrowed_inner}){expr[end + 1:]}"


def _is_phrase_or_hyphen_qualified(query: str, start: int, end: int) -> bool:
    if (start > 0 and query[start - 1] == "-") or (end < len(query) and query[end] == "-"):
        return True
    # Check enclosing double-quoted phrase literal, if any.
    in_quotes = False
    quote_start = -1
    for index, char in enumerate(query):
        if char == '"' and (index == 0 or query[index - 1] != "\\"):
            if not in_quotes:
                in_quotes = True
                quote_start = index
            else:
                if quote_start < start and end <= index:
                    phrase = query[quote_start + 1 : index]
                    return bool(_ACRONYM_PHRASE_QUALIFIER_RE.search(phrase))
                in_quotes = False
    return False


def has_bare_acronym_trap(query: str) -> bool:
    """Return true for an ambiguous acronym left bare or inside an unqualified OR branch."""

    for match in _AMBIGUOUS_ACRONYM_RE.finditer(query):
        if _is_phrase_or_hyphen_qualified(query, match.start(), match.end()):
            continue
        acronym = match.group(1)
        expansions = _ACRONYM_EXPANSIONS.get(acronym, ())
        active_context = _normalized_words(_narrow_or_branch(query, match.start()))
        if not any(_normalized_words(expansion) in active_context for expansion in expansions):
            return True
    return False


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [str(item) for item in value.values()]
    if isinstance(value, Sequence):
        return [str(item) for item in value]
    return [str(value)]


def _has_warnings(validation: Mapping[str, Any]) -> bool:
    warnings = _string_list(validation.get("api_warnings")) + _string_list(
        validation.get("warning_list")
    )
    text = " ".join(warnings).casefold()
    return bool(warnings) or "pmc open access" in text or "quotedphrasesnotfound" in text


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _task_hit_bounds(task: Mapping[str, Any]) -> tuple[float, float]:
    limits = task.get("hit_count_bounds")
    if not isinstance(limits, Mapping):
        limits = task.get("sanity_bounds")
    limits = limits if isinstance(limits, Mapping) else {}
    minimum = _number(task.get("min_hits", limits.get("min_hits", limits.get("min", 1))))
    maximum = _number(task.get("max_hits", limits.get("max_hits", limits.get("max"))))
    return (
        1.0 if minimum is None else minimum,
        math.inf if maximum is None else maximum,
    )


def _audit_attempt_passed(event: Mapping[str, Any]) -> bool:
    hits = _number(event.get("hit_count"))
    return bool(event.get("valid")) and hits is not None and hits > 0 and not bool(
        event.get("api_warnings")
    )


def _self_corrected(events: Sequence[Any]) -> bool:
    if len(events) < 2:
        return False
    final = events[-1]
    if not isinstance(final, Mapping) or not _audit_attempt_passed(final):
        return False
    for event in events[:-1]:
        if not isinstance(event, Mapping):
            continue
        hits = _number(event.get("hit_count"))
        if not event.get("valid") or hits == 0 or bool(event.get("api_warnings")):
            return True
    return False


def evaluate_trial(
    result: Mapping[str, Any],
    task: Mapping[str, Any],
    validation: Mapping[str, Any],
    *,
    arm: str | None = None,
    base_task_id: str | None = None,
) -> dict[str, Any]:
    """Compute L1-L4 metrics for one generated query or oracle reference row."""

    query = str(result.get("query") or "")
    source = str(result.get("source") or validation.get("source") or "")
    strict_svr = svr_breakdown([validation] if query else [])["svr"]
    valid = strict_svr == 1.0
    hit_count = _number(validation.get("hit_count"))
    minimum, maximum = _task_hit_bounds(task)
    nonempty = hit_count is not None and hit_count > 0
    sane_hits = hit_count is not None and minimum <= hit_count <= maximum
    seed_recall = _number(validation.get("seed_recall"))
    trap_exclusion_rate = _number(validation.get("trap_exclusion_rate"))
    joint_pass = bool(
        valid
        and sane_hits
        and (seed_recall or 0) >= 0.6
        and (trap_exclusion_rate or 0) == 1.0
    )

    trace = result.get("trace")
    trace = trace if isinstance(trace, Mapping) else {}
    total_tokens = _number(trace.get("total_tokens"))
    if total_tokens is None:
        total_tokens = sum(
            _number(trace.get(key)) or 0
            for key in ("uncached_input_tokens", "cached_input_tokens", "output_tokens")
        )
    raw_events = result.get("audit_events")
    events = list(raw_events) if isinstance(raw_events, Sequence) and not isinstance(
        raw_events, (str, bytes, bytearray)
    ) else []
    mcp_calls = len(events)
    row = {
        "arm": arm or result.get("arm") or "",
        "task_id": result.get("task_id") or task.get("task_id"),
        "base_task_id": base_task_id or task.get("task_id"),
        "backend": result.get("backend") or "oracle",
        "mode": result.get("mode") or "oracle",
        "source": source,
        "model": result.get("model") or "",
        "success": bool(result.get("success")),
        "error": result.get("error"),
        "query": query,
        "strict_svr": strict_svr,
        "valid": valid,
        "api_syntax_valid": bool(validation.get("api_syntax_valid")),
        "dialect_valid": bool(validation.get("dialect_valid")),
        "cross_dialect_leak": detect_cross_dialect_leak(
            query, source, validation.get("dialect_errors")
        ),
        "has_warnings": _has_warnings(validation),
        "has_bare_acronym_trap": has_bare_acronym_trap(query),
        "nonempty": nonempty,
        "sane_hits": sane_hits,
        "hit_count": int(hit_count) if hit_count is not None and hit_count.is_integer() else hit_count,
        "seed_recall": seed_recall,
        "perfect_seed_recall": seed_recall == 1.0,
        "trap_exclusion_rate": trap_exclusion_rate,
        "perfect_trap_exclusion": trap_exclusion_rate == 1.0,
        "joint_pass": joint_pass,
        "duration_sec": _number(trace.get("duration_sec")),
        "turns": _number(trace.get("turns")),
        "tool_calls": _number(trace.get("tool_calls")),
        "total_tokens": total_tokens,
        "cost_usd": _number(trace.get("cost_usd")),
        "mcp_calls": mcp_calls,
        "used_mcp": mcp_calls >= 1,
        "self_corrected": _self_corrected(events),
    }
    return row


def _boolean_rate(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    if not rows:
        return None
    return mean(1.0 if row.get(key) else 0.0 for row in rows)


def aggregate_arm(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate all four metric layers for one arm."""

    def metric_mean(key: str) -> float | None:
        return mean(_number(row.get(key)) for row in rows)

    def metric_median(key: str) -> float | None:
        return median(_number(row.get(key)) for row in rows)

    return {
        "n_trials": len(rows),
        "n_success": sum(bool(row.get("success")) for row in rows),
        "strict_svr": metric_mean("strict_svr"),
        "api_syntax_rate": _boolean_rate(rows, "api_syntax_valid"),
        "dialect_valid_rate": _boolean_rate(rows, "dialect_valid"),
        "cross_dialect_leak_rate": _boolean_rate(rows, "cross_dialect_leak"),
        "warning_rate": _boolean_rate(rows, "has_warnings"),
        "bare_acronym_trap_rate": _boolean_rate(rows, "has_bare_acronym_trap"),
        "nonempty_rate": _boolean_rate(rows, "nonempty"),
        "sane_hits_rate": _boolean_rate(rows, "sane_hits"),
        "hit_count_mean": metric_mean("hit_count"),
        "hit_count_median": metric_median("hit_count"),
        "seed_recall_mean": metric_mean("seed_recall"),
        "seed_recall_median": metric_median("seed_recall"),
        "perfect_seed_recall_rate": _boolean_rate(rows, "perfect_seed_recall"),
        "trap_exclusion_mean": metric_mean("trap_exclusion_rate"),
        "trap_exclusion_median": metric_median("trap_exclusion_rate"),
        "perfect_trap_exclusion_rate": _boolean_rate(rows, "perfect_trap_exclusion"),
        "joint_pass_rate": _boolean_rate(rows, "joint_pass"),
        "duration_sec_mean": metric_mean("duration_sec"),
        "duration_sec_median": metric_median("duration_sec"),
        "turns_mean": metric_mean("turns"),
        "tool_calls_mean": metric_mean("tool_calls"),
        "total_tokens_mean": metric_mean("total_tokens"),
        "cost_usd_mean": metric_mean("cost_usd"),
        "mcp_calls_mean": metric_mean("mcp_calls"),
        "used_mcp_rate": _boolean_rate(rows, "used_mcp"),
        "self_corrected_rate": _boolean_rate(rows, "self_corrected"),
    }


def _task_identifiers(task: Mapping[str, Any], key: str) -> list[str]:
    value = task.get(key, [])
    if value is None:
        return []
    if isinstance(value, (str, int)):
        value = [value]
    if not isinstance(value, Sequence):
        raise ValueError(f"Task {key} must be an array of identifiers")
    return sorted({str(item).strip() for item in value if str(item).strip()})


def _base_task_id(task_id: str, tasks_by_id: Mapping[str, Any]) -> str:
    if task_id in tasks_by_id:
        return task_id
    match = re.fullmatch(r"(.+)_rep\d+", task_id)
    if match and match.group(1) in tasks_by_id:
        return match.group(1)
    raise ValueError(f"No base task found for trial {task_id}")


def _empty_validation(source: str) -> dict[str, Any]:
    return {
        "source": source,
        "valid": False,
        "dialect_valid": False,
        "dialect_errors": ["Query must be a non-empty string"],
        "api_syntax_valid": False,
        "api_errors": [],
        "api_warnings": [],
        "hit_count": None,
        "seed_recall": None,
        "trap_exclusion_rate": None,
    }


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _write_csv_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRIAL_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _csv_cell(row.get(column)) for column in TRIAL_COLUMNS})
    os.replace(temporary, path)


def _format_metric(value: Any, digits: int = 3) -> str:
    number = _number(value)
    if number is None:
        return "—"
    return f"{number:.{digits}f}"


def _markdown_table(arms: Mapping[str, Any]) -> str:
    lines = [
        "# Search query benchmark evaluation",
        "",
        "| Arm | N | Strict SVR | API syntax | Dialect valid | Sane hits | Seed recall | Perfect seed | Trap exclusion | Perfect traps | Joint pass | Used MCP | Self-corrected |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in sorted(arms):
        row = arms[arm]
        lines.append(
            "| {arm} | {n} | {svr} | {api} | {dialect} | {sane} | {seed} | {perfect_seed} | {trap} | {perfect_trap} | {joint} | {mcp} | {corrected} |".format(
                arm=arm,
                n=row["n_trials"],
                svr=_format_metric(row["strict_svr"]),
                api=_format_metric(row["api_syntax_rate"]),
                dialect=_format_metric(row["dialect_valid_rate"]),
                sane=_format_metric(row["sane_hits_rate"]),
                seed=_format_metric(row["seed_recall_mean"]),
                perfect_seed=_format_metric(row["perfect_seed_recall_rate"]),
                trap=_format_metric(row["trap_exclusion_mean"]),
                perfect_trap=_format_metric(row["perfect_trap_exclusion_rate"]),
                joint=_format_metric(row["joint_pass_rate"]),
                mcp=_format_metric(row["used_mcp_rate"]),
                corrected=_format_metric(row["self_corrected_rate"]),
            )
        )
    lines.extend(
        [
            "",
            "L1: syntax/purity; L2: hit-count sanity; L3: seed recall/trap exclusion; "
            "L4: efficiency/self-correction.",
            "",
        ]
    )
    return "\n".join(lines)


def evaluate_benchmark(
    tasks_path: str | Path,
    out_dir: str | Path,
    *,
    validator: Callable[..., Mapping[str, Any]] | None = None,
    request_interval_sec: float = 0.34,
    concurrency: int = 4,
) -> dict[str, Any]:
    """Evaluate all available trials and both oracle queries for every task."""

    if concurrency < 1:
        raise ValueError("concurrency must be at least one")
    destination = Path(out_dir).expanduser().resolve()
    tasks = load_tasks(tasks_path)
    tasks_by_id = {task["task_id"]: task for task in tasks}
    evaluator = LiveQueryEvaluator(
        destination / "eval_cache.json",
        validator=validator,
        request_interval_sec=request_interval_sec,
    )
    specs: list[dict[str, Any]] = []
    for path in sorted((destination / "trials").glob("*/*/result.json")):
        arm = path.parent.parent.name
        trial_task_id = path.parent.name
        base_task_id = _base_task_id(trial_task_id, tasks_by_id)
        result = _read_result(path)
        if result is None:
            raise ValueError(f"Invalid trial result JSON: {path}")
        result.setdefault("task_id", trial_task_id)
        result.setdefault("source", parse_arm(arm)[2])
        specs.append(
            {
                "arm": arm,
                "task": tasks_by_id[base_task_id],
                "base_task_id": base_task_id,
                "result": result,
            }
        )
    for task in tasks:
        oracle = task.get("oracle")
        oracle = oracle if isinstance(oracle, Mapping) else {}
        for arm, source, key in (
            ("oracle_pubmed", "pubmed", "pubmed_query"),
            ("oracle_epmc", "europepmc", "europepmc_query"),
        ):
            query = oracle.get(key)
            if not isinstance(query, str) or not query.strip():
                continue
            specs.append(
                {
                    "arm": arm,
                    "task": task,
                    "base_task_id": task["task_id"],
                    "result": {
                        "task_id": task["task_id"],
                        "backend": "oracle",
                        "mode": "oracle",
                        "source": source,
                        "model": "",
                        "success": True,
                        "query": query,
                        "trace": {},
                        "audit_events": [],
                    },
                }
            )

    def evaluate_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
        result = spec["result"]
        task = spec["task"]
        query = str(result.get("query") or "").strip()
        source = str(result.get("source") or "")
        seeds = _task_identifiers(task, "seed_pmids")
        traps = _task_identifiers(task, "trap_pmids")
        validation = (
            evaluator.evaluate(
                query, source=source, seed_pmids=seeds, trap_pmids=traps
            )
            if query
            else _empty_validation(source)
        )
        return evaluate_trial(
            result,
            task,
            validation,
            arm=str(spec["arm"]),
            base_task_id=str(spec["base_task_id"]),
        )

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(evaluate_spec, specs))
    rows.sort(key=lambda row: (str(row["arm"]), str(row["task_id"])))
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["arm"]), []).append(row)
    arms = {arm: aggregate_arm(grouped[arm]) for arm in sorted(grouped)}
    summary = {
        "schema_version": 1,
        "timestamp_utc": utc_now(),
        "n_trials": len(rows),
        "arms": arms,
        "cache": {
            "path": str(destination / "eval_cache.json"),
            "entries": len(evaluator.cache),
            "hits": evaluator.cache_hits,
            "misses": evaluator.cache_misses,
        },
    }

    destination.mkdir(parents=True, exist_ok=True)
    write_json_atomic(destination / "eval_summary.json", summary)
    _write_csv_atomic(destination / "eval_trials.csv", rows)
    markdown_path = destination / "eval_tables.md"
    temporary = markdown_path.with_name(markdown_path.name + ".tmp")
    temporary.write_text(_markdown_table(arms), encoding="utf-8", newline="\n")
    os.replace(temporary, markdown_path)
    return {"summary": summary, "trials": rows}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run isolated Docker query trials")
    run_parser.add_argument("--tasks", type=Path, required=True)
    run_parser.add_argument("--out-dir", type=Path, required=True)
    run_parser.add_argument("--arms", nargs="+", choices=DEFAULT_ARMS, default=list(DEFAULT_ARMS))
    run_parser.add_argument("--task-ids", nargs="+", default=None)
    run_parser.add_argument("--repeat-task")
    run_parser.add_argument("--repeat-k", type=int, default=1)
    run_parser.add_argument("--concurrency", type=int, default=4)
    run_parser.add_argument("--resume", action="store_true")
    run_parser.add_argument("--rerun-failed", action="store_true")
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    run_parser.add_argument("--image", default=DEFAULT_IMAGE)
    run_parser.add_argument("--env-file", type=Path)
    run_parser.add_argument("--model", default="")
    run_parser.add_argument("--reasoning-effort", default="low")
    run_parser.add_argument("--timeout-sec", type=int, default=300)
    run_parser.add_argument("--max-turns", type=int, default=8)

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate cached/live queries")
    evaluate_parser.add_argument("--tasks", type=Path, required=True)
    evaluate_parser.add_argument("--out-dir", type=Path, required=True)
    evaluate_parser.add_argument("--request-interval-sec", type=float, default=0.34)
    evaluate_parser.add_argument("--concurrency", type=int, default=4)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "run":
            outcome = run_benchmark(
                args.tasks,
                args.out_dir,
                arms=args.arms,
                task_ids=args.task_ids,
                repeat_task=args.repeat_task,
                repeat_k=args.repeat_k,
                concurrency=args.concurrency,
                resume=args.resume,
                rerun_failed=args.rerun_failed,
                dry_run=args.dry_run,
                repo_root=args.repo_root,
                image=args.image,
                env_file=args.env_file,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                timeout_sec=args.timeout_sec,
                max_turns=args.max_turns,
            )
        else:
            outcome = evaluate_benchmark(
                args.tasks,
                args.out_dir,
                request_interval_sec=args.request_interval_sec,
                concurrency=args.concurrency,
            )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
        return 2
    print(json.dumps(outcome, ensure_ascii=False, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
