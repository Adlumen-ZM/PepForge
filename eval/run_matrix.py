"""Experiment matrix orchestration for PepForge host-only evaluation.

The matrix runner loads every ``configs/presets/*.yaml`` preset, refuses to run
from a dirty git worktree unless ``--allow-dirty`` is given, builds an isolated
``docker run --rm`` command whose mounts can never include ``benchmarks/`` or
``eval/``, and can score completed runs into ``experiments.csv`` with atomic
upserts.

CLI::

    python -m eval.run_matrix --all --allow-dirty            # plan only
    python -m eval.run_matrix --preset full_claude --execute
    python -m eval.run_matrix --evaluate-run runs/full_claude/<run>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable

from eval.common import (
    REPO_ROOT,
    as_mapping,
    deep_merge,
    first_present,
    load_yaml,
    utc_now,
)
from eval.eval_extraction import evaluate_run_extraction
from eval.eval_field_importance import (
    DEFAULT_CATALOG_PATH,
    compute_coverage_and_wic,
    load_menu_catalog,
)
from eval.eval_retrieval import compute_downstream_pool_metrics

__all__ = [
    "EXPERIMENTS_HEADER",
    "assert_no_leak_mounts",
    "build_docker_command",
    "build_volumes",
    "check_git_clean",
    "collect_run_metrics",
    "evaluate_completed_run",
    "git_state",
    "load_preset_config",
    "load_presets",
    "main",
    "run_matrix",
    "upsert_experiment_row",
]

EXPERIMENTS_HEADER: tuple[str, ...] = (
    "exp_id",
    "timestamp_utc",
    "git_commit",
    "git_dirty",
    "preset",
    "profile",
    "backend",
    "model",
    "contract_source",
    "n_cand",
    "n_ver",
    "n_eff",
    "ephr",
    "vrpp",
    "record_precision",
    "record_recall",
    "record_f1",
    "ncns_strict",
    "ncns_relaxed",
    "s_rev_spearman",
    "s_rev_auroc",
    "drift_slope",
    "wic",
    "total_tokens",
    "cost_usd",
    "duration_sec",
    "run_dir",
    "status",
)

#: Container mount targets that must never be used by an experiment container.
_LEAK_PATH_COMPONENTS = frozenset({"benchmarks", "eval"})
_LEAK_TARGETS = frozenset({"/benchmarks", "/eval", "/opt/pepforge/benchmarks", "/opt/pepforge/eval"})
_BLOCKED_SOURCE_FILES = frozenset({".env"})
_ALLOWED_HOST_ROOTS = (
    "configs",
    "docker",
    "runner",
    "skills",
    "cache",
    "runs",
)


# ---------------------------------------------------------------------------
# Configuration loading (validated when Pydantic is available)
# ---------------------------------------------------------------------------


class _AttrDict(dict):
    """Small attribute-access mapping used when Pydantic is unavailable."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as error:  # pragma: no cover - defensive
            raise AttributeError(name) from error

    def model_dump(self, mode: str = "json") -> dict[str, Any]:
        return _plain_dict(self)


def _plain_dict(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain_dict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_dict(item) for item in value]
    return value


def _attr_config(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _AttrDict({str(key): _attr_config(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return [_attr_config(item) for item in value]
    return value


def _parse_override_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        pass
    lowered = raw.strip().casefold()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if lowered in {"null", "~", "none"}:
        return None
    try:
        if "." in raw:
            return float(raw)
        return int(raw)
    except ValueError:
        return raw


def _apply_overrides(config: dict[str, Any], overrides: Sequence[str]) -> None:
    for item in overrides or []:
        key, separator, raw = str(item).partition("=")
        if not separator or not key.strip():
            raise ValueError(f"invalid override {item!r}; expected a.b=value")
        parts = key.strip().split(".")
        target: dict[str, Any] = config
        for part in parts[:-1]:
            current = target.get(part)
            if not isinstance(current, dict):
                current = {}
                target[part] = current
            target = current
        target[parts[-1]] = _parse_override_value(raw)


def _fallback_load_config(
    preset_path: str | Path | None,
    overrides: Sequence[str] | None,
    repo_root: Path,
) -> _AttrDict:
    base_path = repo_root / "configs" / "base.yaml"
    merged = as_mapping(load_yaml(base_path))
    if preset_path is not None:
        merged = deep_merge(merged, as_mapping(load_yaml(preset_path)))
    _apply_overrides(merged, list(overrides or []))
    return _attr_config(merged)


def load_preset_config(
    preset_path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
    *,
    repo_root: str | Path = REPO_ROOT,
) -> Any:
    """Load a preset through ``configs.schema.load_config`` when possible.

    On a bare host without PyYAML/Pydantic, a deterministic YAML deep-merge of
    ``configs/base.yaml`` plus the preset reproduces the same configuration
    shape for command construction.
    """

    root = Path(repo_root)
    try:
        from configs.schema import load_config  # type: ignore[import-not-found]
    except ImportError:
        return _fallback_load_config(preset_path, overrides, root)
    return load_config(preset_path=preset_path, overrides=list(overrides or []))


def config_to_mapping(config: Any) -> dict[str, Any]:
    """Return a plain nested dict for a Pydantic config or fallback mapping."""

    if isinstance(config, Mapping):
        return _plain_dict(config)
    dump = getattr(config, "model_dump", None)
    if callable(dump):
        return _plain_dict(dump(mode="json"))
    raw = getattr(config, "raw", None)
    if isinstance(raw, Mapping):
        return _plain_dict(raw)
    return _plain_dict(as_mapping(config))


def _config_get(config: Mapping[str, Any], dotted: str, default: Any = None) -> Any:
    current: Any = config
    for part in dotted.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return default
        current = current[part]
    return current


def load_presets(
    presets_dir: str | Path | None = None,
    *,
    repo_root: str | Path = REPO_ROOT,
    overrides: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Load every preset YAML in deterministic filename order."""

    root = Path(repo_root)
    directory = Path(presets_dir) if presets_dir is not None else root / "configs" / "presets"
    presets: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.yaml")):
        config = load_preset_config(path, overrides, repo_root=root)
        mapping = config_to_mapping(config)
        name = str(_config_get(mapping, "experiment.name", path.stem) or path.stem)
        presets.append(
            {
                "name": name,
                "preset": path.stem,
                "path": path,
                "config": config,
                "mapping": mapping,
            }
        )
    return presets


# ---------------------------------------------------------------------------
# Git cleanliness
# ---------------------------------------------------------------------------


def _run_git(repo_root: Path, arguments: Sequence[str]) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, ValueError):
        return -1, ""
    return completed.returncode, completed.stdout


def git_state(repo_root: str | Path = REPO_ROOT) -> dict[str, Any]:
    """Return commit SHA, dirty flag and porcelain status lines."""

    root = Path(repo_root)
    commit_code, commit_output = _run_git(root, ["rev-parse", "HEAD"])
    status_code, status_output = _run_git(root, ["status", "--porcelain"])
    status_lines = [line for line in status_output.splitlines() if line.strip()]
    available = commit_code == 0 or status_code == 0
    return {
        "repo_root": str(root),
        "git_available": available,
        "commit": commit_output.strip() if commit_code == 0 else None,
        "dirty": bool(status_lines) if status_code == 0 else False,
        "status": status_lines,
    }


def check_git_clean(
    repo_root: str | Path = REPO_ROOT,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Raise unless the worktree is clean or ``allow_dirty`` is set."""

    state = git_state(repo_root)
    if state["dirty"] and not allow_dirty:
        preview = ", ".join(state["status"][:5])
        raise RuntimeError(
            "git worktree is dirty (%s); commit/stash changes or pass --allow-dirty"
            % (preview or "uncommitted changes")
        )
    return state


# ---------------------------------------------------------------------------
# Mount safety
# ---------------------------------------------------------------------------


def _resolve_host_path(raw: str | Path, root: Path) -> Path:
    text = str(raw).strip()
    if (
        os.name == "posix"
        and len(text) >= 3
        and text[0].isalpha()
        and text[1] == ":"
        and text[2] in ("/", "\\")
    ):
        drive = text[0].lower()
        rest = text[3:].replace("\\", "/").lstrip("/")
        text = f"/mnt/{drive}/{rest}" if rest else f"/mnt/{drive}"
    path = Path(text).expanduser()
    if not path.is_absolute():
        return (root / path).resolve()
    return path.resolve()


def _parse_mount(spec: Any) -> dict[str, str]:
    if isinstance(spec, Mapping):
        source = str(first_present(spec, "source", "src", "host", default=""))
        target = str(first_present(spec, "target", "dst", "container", default=""))
        mode = str(first_present(spec, "mode", "options", default="ro"))
        return {"source": source, "target": target, "mode": mode}
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        parts = [str(part) for part in spec]
        return {
            "source": parts[0] if parts else "",
            "target": parts[1] if len(parts) > 1 else "",
            "mode": parts[2] if len(parts) > 2 else "ro",
        }
    text = str(spec)
    separator = text.rfind(":/")
    if separator < 0:
        raise ValueError(f"unsupported mount specification: {text!r}")
    source = text[:separator]
    remainder = text[separator + 1 :]
    if ":" in remainder:
        target, _, mode = remainder.partition(":")
    else:
        target, mode = remainder, "ro"
    return {"source": source, "target": target, "mode": mode}


def assert_no_leak_mounts(
    volumes: Sequence[Any],
    *,
    repo_root: str | Path = REPO_ROOT,
) -> list[dict[str, str]]:
    """Validate volume mounts and reject any benchmark/eval/secret exposure.

    Returns the parsed mounts.  Raises ``ValueError`` when a host source is the
    repository root, resolves inside ``benchmarks/`` or ``eval/``, contains a
    ``benchmarks``/``eval`` path component, is an ``.env`` file, or when a
    container target is one of the protected evaluation paths.
    """

    root = _resolve_host_path(repo_root, REPO_ROOT)
    checked: list[dict[str, str]] = []
    for spec in volumes:
        mount = _parse_mount(spec)
        source = _resolve_host_path(mount["source"], root)
        target = mount["target"].replace("\\", "/").rstrip("/") or "/"
        components = {part.casefold() for part in source.parts}
        blocked_component = components & _LEAK_PATH_COMPONENTS
        if blocked_component:
            raise ValueError(
                "refusing to mount host path containing protected component %s: %s"
                % (sorted(blocked_component)[0], source)
            )
        if source == root:
            raise ValueError(
                "refusing to mount the repository root into an experiment container: %s"
                % source
            )
        if source.name.casefold() in _BLOCKED_SOURCE_FILES:
            raise ValueError(f"refusing to mount secret file: {source}")
        lowered_target = target.casefold()
        if lowered_target in _LEAK_TARGETS or any(
            lowered_target.startswith(path + "/") for path in _LEAK_TARGETS
        ):
            raise ValueError(f"refusing protected container target: {target}")
        checked.append({"source": str(source), "target": target, "mode": mount["mode"]})
    return checked


# ---------------------------------------------------------------------------
# Docker command construction
# ---------------------------------------------------------------------------


def build_volumes(
    config: Any,
    preset_path: str | Path,
    run_dir: str | Path,
    *,
    repo_root: str | Path = REPO_ROOT,
    cache_dir: str | Path | None = None,
) -> list[str]:
    """Build the explicit allow-listed volume list for one experiment."""

    root = _resolve_host_path(repo_root, REPO_ROOT)
    mapping = config_to_mapping(config)
    profile = str(_config_get(mapping, "docker.profile", "pepforge") or "pepforge")
    profile_dir = root / "docker" / "profiles" / profile
    if not profile_dir.is_dir():
        raise ValueError(f"docker profile does not exist: {profile_dir}")
    run_path = _resolve_host_path(run_dir, root)
    root_resolved = root.resolve()
    try:
        run_path.relative_to(root_resolved / "runs")
    except ValueError:
        # Runs outside the repository are allowed (e.g. a scratch disk), but the
        # path must not contain protected benchmark/eval components.
        pass

    volumes = [
        f"{profile_dir.resolve()}:/templates/profile:ro",
        f"{(root / 'configs').resolve()}:/opt/pepforge/configs:ro",
        f"{(root / 'runner').resolve()}:/opt/pepforge/runner:ro",
        f"{(root / 'skills').resolve()}:/opt/pepforge/skills:ro",
        f"{run_path}:/run:rw",
    ]
    cache_path = Path(cache_dir).expanduser().resolve() if cache_dir is not None else root / "cache"
    if cache_path.is_dir():
        volumes.append(f"{cache_path}:/cache:rw")
    assert_no_leak_mounts(volumes, repo_root=root)
    return volumes


def build_docker_command(
    config: Any,
    preset_path: str | Path,
    run_dir: str | Path,
    *,
    repo_root: str | Path = REPO_ROOT,
    cache_dir: str | Path | None = None,
    env_file: str | Path | None = None,
    question: str | None = None,
    question_file: str | Path | None = None,
    max_papers: int | None = None,
    skip_t6: bool = False,
    extra_args: Sequence[str] | None = None,
    container_name: str | None = None,
) -> list[str]:
    """Build a safe ``docker run --rm`` command for one preset.

    The preset must live under ``configs/presets`` so the container can read it
    from the read-only code mount.  Benchmark/eval mounts are rejected before
    the command is returned.
    """

    root = _resolve_host_path(repo_root, REPO_ROOT)
    mapping = config_to_mapping(config)
    image = str(_config_get(mapping, "docker.image", "pepforge-runner:v0.1.0"))
    memory = str(_config_get(mapping, "docker.memory", "2g"))
    cpus = str(_config_get(mapping, "docker.cpus", "2.0"))
    experiment = str(
        _config_get(mapping, "experiment.name", Path(preset_path).stem)
        or Path(preset_path).stem
    )

    preset_resolved = _resolve_host_path(preset_path, root)
    presets_root = (root / "configs" / "presets").resolve()
    try:
        relative_preset = preset_resolved.relative_to(presets_root)
    except ValueError as error:
        raise ValueError(
            f"preset must live under {presets_root} to be mounted safely: {preset_resolved}"
        ) from error

    run_path = Path(run_dir).expanduser().resolve()
    volumes = build_volumes(config, preset_resolved, run_path, repo_root=root, cache_dir=cache_dir)
    if question_file is not None:
        question_path = Path(question_file).expanduser().resolve()
        if not question_path.is_file():
            raise FileNotFoundError(f"question file does not exist: {question_path}")
        volumes.append(f"{question_path}:/inputs/question.txt:ro")
        assert_no_leak_mounts(volumes, repo_root=root)

    name = container_name or "pepforge-%s-%s" % (
        "".join(
            character if character.isalnum() or character in {"-", "_"} else "-"
            for character in experiment
        )[:40],
        hashlib.sha256(str(run_path).encode("utf-8")).hexdigest()[:8],
    )
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--memory",
        memory,
        "--cpus",
        cpus,
        "--pids-limit",
        "256",
        "--security-opt",
        "no-new-privileges",
        "-e",
        "PYTHONUNBUFFERED=1",
    ]
    if env_file is not None:
        env_path = Path(env_file).expanduser().resolve()
        if env_path.is_file():
            command.extend(["--env-file", str(env_path)])
    for volume in volumes:
        command.extend(["-v", volume])
    command.extend(
        [
            image,
            "python",
            "-m",
            "runner.orchestrate",
            "--config",
            "/opt/pepforge/configs/presets/%s" % relative_preset.as_posix(),
            "--run-dir",
            "/run",
            "--cache-dir",
            "/cache",
            "--profile-dir",
            "/templates/profile",
            "--auto-approve",
        ]
    )
    if question_file is not None:
        command.extend(["--question-file", "/inputs/question.txt"])
    if question:
        command.extend(["--question", question])
    if max_papers is not None:
        command.extend(["--max-papers", str(int(max_papers))])
    if skip_t6:
        command.append("--skip-t6")
    command.extend(list(extra_args or []))
    assert_no_leak_mounts(volumes, repo_root=root)
    return command


# ---------------------------------------------------------------------------
# experiments.csv upsert
# ---------------------------------------------------------------------------


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value != value:
            return ""
        return format(value, ".6g")
    if isinstance(value, Path):
        return str(value)
    return str(value)


def upsert_experiment_row(
    csv_path: str | Path,
    row: Mapping[str, Any],
    header: Sequence[str] = EXPERIMENTS_HEADER,
) -> dict[str, Any]:
    """Atomically append or replace one row keyed by ``exp_id``."""

    target = Path(csv_path)
    expected = [str(column) for column in header]
    existing: list[dict[str, str]] = []
    if target.is_file() and target.stat().st_size > 0:
        with target.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if list(reader.fieldnames or []) != expected:
                raise ValueError(
                    "experiments.csv header mismatch: expected %s, found %s"
                    % (expected, list(reader.fieldnames or []))
                )
            existing = [dict(record) for record in reader]

    exp_id = _format_cell(row.get("exp_id"))
    if not exp_id:
        raise ValueError("experiment row needs a non-empty exp_id")
    normalized: dict[str, str] = {column: _format_cell(row.get(column)) for column in expected}
    normalized["exp_id"] = exp_id

    replaced = 0
    updated_rows: list[dict[str, str]] = []
    inserted = False
    for record in existing:
        if record.get("exp_id") == exp_id:
            if not inserted:
                updated_rows.append(normalized)
                replaced += 1
                inserted = True
            continue
        updated_rows.append({column: record.get(column, "") for column in expected})
    if not inserted:
        updated_rows.append(normalized)

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=expected, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        for record in updated_rows:
            writer.writerow(record)
    os.replace(temporary, target)
    return {
        "path": str(target),
        "rows": len(updated_rows),
        "appended": 0 if inserted and replaced else 1,
        "replaced": replaced,
        "exp_id": exp_id,
    }


# ---------------------------------------------------------------------------
# Metric collection
# ---------------------------------------------------------------------------


def _status_override(status: str | None, bundle_status: Any) -> str:
    if status:
        return status
    return str(bundle_status or "unknown")


def collect_run_metrics(
    run_dir: str | Path,
    *,
    preset: str | None = None,
    exp_id: str | None = None,
    gold_path: str | Path | None = None,
    catalog_path: str | Path | None = None,
    repo_root: str | Path = REPO_ROOT,
    timestamp_utc: str | None = None,
    status: str | None = None,
    git: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect one ``experiments.csv`` row from a completed run."""

    directory = Path(run_dir).expanduser().resolve()
    from eval.common import load_run_bundle

    run_bundle = load_run_bundle(directory, include_db=False)
    pool = compute_downstream_pool_metrics(directory)
    extraction = evaluate_run_extraction(
        directory, gold_path, include_fields=False, pred_source="verified"
    )
    resolved = as_mapping(run_bundle["resolved_config"])
    meta = as_mapping(run_bundle["run_meta"])
    contract = as_mapping(run_bundle["contract"])

    preset_name = (
        preset
        or str(as_mapping(resolved.get("experiment")).get("name") or "")
        or str(meta.get("experiment") or directory.parent.name)
    )
    catalog = load_menu_catalog(catalog_path or DEFAULT_CATALOG_PATH)
    wic = compute_coverage_and_wic(
        run_bundle["verified_records"], None, catalog
    )["wic"]

    review = as_mapping(extraction.get("review"))
    drift = as_mapping(extraction.get("drift"))
    efficiency = as_mapping(extraction.get("efficiency"))
    state = dict(git) if git is not None else git_state(repo_root)
    backend = as_mapping(resolved.get("backend"))
    docker_cfg = as_mapping(resolved.get("docker"))
    ablation = as_mapping(resolved.get("ablation"))
    contract_source = (
        first_present(ablation, "contract_source", default=None)
        or first_present(contract, "contract_source", default=None)
        or "unknown"
    )

    row: dict[str, Any] = {
        "exp_id": exp_id or preset_name,
        "timestamp_utc": timestamp_utc or utc_now(),
        "git_commit": state.get("commit"),
        "git_dirty": bool(state.get("dirty")),
        "preset": preset_name,
        "profile": docker_cfg.get("profile"),
        "backend": backend.get("kind") or meta.get("backend_kind"),
        "model": backend.get("model") or meta.get("model"),
        "contract_source": contract_source,
        "n_cand": pool.get("n_cand"),
        "n_ver": pool.get("n_ver"),
        "n_eff": pool.get("n_eff"),
        "ephr": pool.get("ephr"),
        "vrpp": pool.get("vrpp"),
        "record_precision": extraction.get("record_precision"),
        "record_recall": extraction.get("record_recall"),
        "record_f1": extraction.get("record_f1"),
        "ncns_strict": extraction.get("ncns_strict"),
        "ncns_relaxed": extraction.get("ncns_relaxed"),
        "s_rev_spearman": review.get("spearman"),
        "s_rev_auroc": review.get("auroc"),
        "drift_slope": drift.get("beta_drift"),
        "wic": wic,
        "total_tokens": efficiency.get("total_tokens"),
        "cost_usd": efficiency.get("cost_usd"),
        "duration_sec": efficiency.get("duration_sec"),
        "run_dir": str(directory),
        "status": _status_override(status, meta.get("status")),
    }
    return {column: row.get(column) for column in EXPERIMENTS_HEADER}


def evaluate_completed_run(
    run_dir: str | Path,
    *,
    preset: str | None = None,
    exp_id: str | None = None,
    gold_path: str | Path | None = None,
    catalog_path: str | Path | None = None,
    repo_root: str | Path = REPO_ROOT,
    allow_dirty: bool = False,
    append: bool = True,
    experiments_csv: str | Path | None = None,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Score one completed run and optionally upsert its matrix row."""

    git = check_git_clean(repo_root, allow_dirty=allow_dirty)
    row = collect_run_metrics(
        run_dir,
        preset=preset,
        exp_id=exp_id,
        gold_path=gold_path,
        catalog_path=catalog_path,
        repo_root=repo_root,
        timestamp_utc=timestamp_utc,
        git=git,
    )
    result: dict[str, Any] = {"row": row, "git": git, "upsert": None}
    if append:
        destination = (
            Path(experiments_csv)
            if experiments_csv is not None
            else Path(repo_root) / "experiments.csv"
        )
        result["upsert"] = upsert_experiment_row(destination, row)
    return result


# ---------------------------------------------------------------------------
# Matrix execution
# ---------------------------------------------------------------------------


def run_matrix(
    preset_names: Sequence[str] | None = None,
    *,
    all_presets: bool = False,
    repo_root: str | Path = REPO_ROOT,
    presets_dir: str | Path | None = None,
    run_root: str | Path | None = None,
    experiments_csv: str | Path | None = None,
    allow_dirty: bool = False,
    execute: bool = False,
    append: bool = True,
    gold_path: str | Path | None = None,
    question: str | None = None,
    question_file: str | Path | None = None,
    env_file: str | Path | None = None,
    max_papers: int | None = None,
    skip_t6: bool = False,
    exp_id_prefix: str | None = None,
    timestamp: str | None = None,
    echo: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Plan (and optionally execute + score) a matrix of presets."""

    root = Path(repo_root).resolve()
    git = check_git_clean(root, allow_dirty=allow_dirty)
    presets = load_presets(presets_dir, repo_root=root)
    if preset_names:
        wanted = {str(name) for name in preset_names}
        presets = [
            item
            for item in presets
            if item["preset"] in wanted or item["name"] in wanted or item["path"].stem in wanted
        ]
        found = {
            item["preset"] for item in presets
        } | {item["name"] for item in presets}
        missing = wanted - found
        if missing:
            raise ValueError(f"unknown preset(s): {', '.join(sorted(missing))}")
    elif not all_presets:
        raise ValueError("select presets with preset_names/--preset or pass all_presets/--all")

    run_base = Path(run_root).expanduser().resolve() if run_root is not None else root / "runs"
    stamp = timestamp or utc_now().replace(":", "").replace("-", "")
    plans: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    upserts: list[dict[str, Any]] = []

    for item in presets:
        config = item["config"]
        mapping = item["mapping"]
        experiment = str(_config_get(mapping, "experiment.name", item["preset"]) or item["preset"])
        run_dir = run_base / experiment / stamp
        command = build_docker_command(
            config,
            item["path"],
            run_dir,
            repo_root=root,
            env_file=env_file,
            question=question,
            question_file=question_file,
            max_papers=max_papers,
            skip_t6=skip_t6,
        )
        plan = {
            "preset": item["preset"],
            "name": experiment,
            "run_dir": str(run_dir),
            "command": command,
            "volumes": build_volumes(
                config,
                item["path"],
                run_dir,
                repo_root=root,
                cache_dir=None,
            ),
        }
        plans.append(plan)
        echo(" ".join(command))
        if execute:
            run_dir.mkdir(parents=True, exist_ok=True)
            completed = subprocess.run(command, cwd=str(root), check=False)
            status = "completed" if completed.returncode == 0 else "failed"
            try:
                row = collect_run_metrics(
                    run_dir,
                    preset=experiment,
                    exp_id=(f"{exp_id_prefix}{experiment}" if exp_id_prefix else experiment),
                    gold_path=gold_path,
                    repo_root=root,
                    timestamp_utc=utc_now(),
                    status=status,
                    git=git,
                )
            except (OSError, ValueError) as error:
                echo(f"evaluation failed for {experiment}: {error}")
                continue
            rows.append(row)
            if append:
                destination = (
                    Path(experiments_csv)
                    if experiments_csv is not None
                    else root / "experiments.csv"
                )
                upserts.append(upsert_experiment_row(destination, row))

    return {
        "git": git,
        "presets": [item["preset"] for item in presets],
        "plans": plans,
        "rows": rows,
        "upserts": upserts,
        "executed": bool(execute),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.run_matrix",
        description="Plan/execute PepForge presets and upsert experiments.csv.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--preset",
        action="append",
        default=[],
        help="Preset stem/experiment name; repeatable.",
    )
    selection.add_argument("--all", action="store_true", help="Select every preset.")
    parser.add_argument(
        "--evaluate-run",
        type=Path,
        default=None,
        help="Score an existing run instead of planning new ones.",
    )
    parser.add_argument("--execute", action="store_true", help="Actually run docker.")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow a dirty worktree.")
    parser.add_argument("--append", dest="append", action="store_true", default=True)
    parser.add_argument("--no-append", dest="append", action="store_false")
    parser.add_argument("--experiments", type=Path, default=None, help="experiments.csv path.")
    parser.add_argument("--run-root", type=Path, default=None, help="Runs root (default runs/).")
    parser.add_argument("--gold", type=Path, default=None, help="Host-only gold records.")
    parser.add_argument("--catalog", type=Path, default=None, help="Menu catalog override.")
    parser.add_argument("--question", default=None, help="Research question text.")
    parser.add_argument("--question-file", type=Path, default=None, help="Question file.")
    parser.add_argument("--env-file", type=Path, default=None, help="Docker --env-file (not printed).")
    parser.add_argument("--max-papers", type=int, default=None, help="Cap processed papers.")
    parser.add_argument("--skip-t6", action="store_true", help="Skip knowledge packaging.")
    parser.add_argument("--exp-id", default=None, help="Explicit exp_id for --evaluate-run.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for :mod:`eval.run_matrix`."""

    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.evaluate_run is not None:
            preset = args.preset[0] if args.preset else None
            result = evaluate_completed_run(
                args.evaluate_run,
                preset=preset,
                exp_id=args.exp_id,
                gold_path=args.gold,
                catalog_path=args.catalog,
                allow_dirty=args.allow_dirty,
                append=args.append,
                experiments_csv=args.experiments,
            )
        else:
            result = run_matrix(
                args.preset or None,
                all_presets=bool(args.all),
                experiments_csv=args.experiments,
                allow_dirty=args.allow_dirty,
                execute=bool(args.execute),
                append=bool(args.append),
                gold_path=args.gold,
                question=args.question,
                question_file=args.question_file,
                env_file=args.env_file,
                max_papers=args.max_papers,
                skip_t6=bool(args.skip_t6),
            )
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
        return 2
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True, default=str))
    else:
        if "row" in result:
            print(json.dumps(result["row"], indent=2, sort_keys=True, default=str))
            if result.get("upsert"):
                print(
                    "Upserted %s (%d rows) into %s"
                    % (
                        result["upsert"]["exp_id"],
                        result["upsert"]["rows"],
                        result["upsert"]["path"],
                    )
                )
        else:
            print(f"Presets: {', '.join(result['presets'])}")
            print(f"Executed: {result['executed']}")
            if result.get("upserts"):
                for upsert in result["upserts"]:
                    print(f"Upserted {upsert['exp_id']} -> {upsert['path']}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    sys.exit(main())
