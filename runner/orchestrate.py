"""Full PepForge T0-T6 orchestration for one validated experiment.

The module is deliberately peptide-general: nothing about a particular paper,
material or benchmark is embedded here.  A run is driven entirely by the
validated :class:`~configs.schema.PepForgeConfig`, the user's ``--question`` /
``--corpus`` / ``--contract`` inputs, and the domain-neutral skill assets under
``skills/pepforge``.

Design guarantees
-----------------
* ``--dry-run`` keeps the Step 1 contract: validate, materialize
  ``resolved_config.json`` / ``run_meta.json`` and exit without constructing or
  calling a backend.
* Live runs stay inside ``run_dir`` and ``cache_dir``.  Code, skill files and
  profile templates are only ever read, so the orchestrator works unchanged
  from a read-only ``/opt/pepforge:ro`` container mount.
* ``prompts.skill_enabled`` strictly gates every skill/agent-reference block;
  a disabled baseline receives only a clean minimal task prompt.
* ``pure_api`` requests never carry ``mcp_servers``, ``tools``,
  ``setting_sources`` or ``skills`` (the stateless backend rejects them).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from configs.schema import PepForgeConfig, dump_resolved_config, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SKILL_ROOT = REPO_ROOT / "skills" / "pepforge"
DEFAULT_MCP_DIR = DEFAULT_SKILL_ROOT / "mcp"

# The skill scripts and MCP server are plain modules that never import runner.
# Adding their directories mirrors how the skill CLI invokes them and keeps the
# orchestration importable from both a checkout and a read-only /opt mount.
for _skill_dir in (DEFAULT_SKILL_ROOT / "scripts", DEFAULT_MCP_DIR):
    if str(_skill_dir) not in sys.path:
        sys.path.insert(0, str(_skill_dir))

import db_compiler  # noqa: E402  (resolved from the skill directory above)
import package_knowledge  # noqa: E402
import parse_md  # noqa: E402
import pepforge_db_mcp  # noqa: E402
import search_fetch  # noqa: E402

from runner.backends.base import (  # noqa: E402
    AgentBackend,
    AgentResult,
    TaskRequest,
    TraceRecord,
    _redact,
)
from runner.backends.claude_sdk_backend import ClaudeSDKBackend  # noqa: E402
from runner.backends.codex_sdk_backend import CodexSDKBackend  # noqa: E402
from runner.backends.pure_api_backend import PureAPIBackend  # noqa: E402
from runner.sandbox import SandboxSession, create_isolated_agent_homes  # noqa: E402

ROLE_ANALYSIS = "01_analysis"
ROLE_SEARCH = "02_search_screen"
ROLE_SCHEMA = "03_schema_menu"
ROLE_REFINE = "04_test_refine"
ROLE_EXTRACT = "06_extraction"
ROLE_REVIEW = "07_review"

MCP_SERVER_NAME = "pepforge-curation"
_SENSITIVE_KEY_PARTS = ("API_KEY", "APIKEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
_STATUSES = ("pending", "verified", "rejected")
_DEFAULT_THRESHOLDS = {
    "min_s_rev": 0.90,
    "min_c_comp": 0.50,
    "quote_match_threshold": 0.90,
}


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_text(path: str | os.PathLike[str]) -> str:
    return Path(path).read_text(encoding="utf-8-sig")


def _write_text(path: str | os.PathLike[str], text: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(temporary, target)
    return target


def _write_json(path: str | os.PathLike[str], value: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    payload = json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n"
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
    os.replace(temporary, target)
    return target


def _write_jsonl(path: str | os.PathLike[str], events: Sequence[Mapping[str, Any]]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for event in events:
            handle.write(
                json.dumps(event, ensure_ascii=False, sort_keys=True, default=str) + "\n"
            )
    os.replace(temporary, target)
    return target


def _append_jsonl(path: str | os.PathLike[str], event: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True, default=str) + "\n")
    return target


def _secrets_from_environment() -> list[str]:
    secrets: list[str] = []
    for key, value in os.environ.items():
        upper = key.upper()
        if any(part in upper for part in _SENSITIVE_KEY_PARTS) and value and len(value) >= 4:
            secrets.append(str(value))
    return secrets


def _sanitize(value: Any, secrets: Sequence[str] = ()) -> Any:
    if isinstance(value, str):
        return _redact(value, secrets)
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item, secrets) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item, secrets) for item in value]
    return value


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = completed.stdout.strip()
    return commit if completed.returncode == 0 and commit else None


def _command_line() -> list[str]:
    """Return a persisted command line with obvious credentials redacted."""

    return [
        _redact(token, _secrets_from_environment())
        for token in [sys.executable, *sys.argv]
    ]


def _default_run_directory(cfg: PepForgeConfig) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    return Path("runs") / cfg.experiment.name / f"{timestamp}_{uuid.uuid4().hex[:8]}"


def _run_directory(cfg: PepForgeConfig, requested: Path | None) -> Path:
    return requested if requested is not None else _default_run_directory(cfg)


def _parse_json_blob(value: Any) -> Any:
    """Parse JSON, a fenced JSON block, or an embedded JSON object/array."""

    if isinstance(value, (Mapping, list)):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    decoder = json.JSONDecoder()
    for candidate in [text, *blocks]:
        candidate = candidate.strip()
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except (TypeError, ValueError):
            pass
        for match in re.finditer(r"[\[{]", candidate):
            try:
                parsed, _end = decoder.raw_decode(candidate[match.start():])
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, (Mapping, list)):
                return parsed
    return None


def _as_mapping(value: Any) -> dict[str, Any] | None:
    parsed = _parse_json_blob(value)
    return dict(parsed) if isinstance(parsed, Mapping) else None


def _result_payload(result: AgentResult) -> Any:
    structured = result.structured_output
    if structured is not None:
        parsed = _parse_json_blob(structured)
        if parsed is not None:
            if not isinstance(parsed, (Mapping, list)) or len(parsed) > 0:
                return parsed
            if not str(result.output or "").strip():
                return parsed
    return _parse_json_blob(result.output)


def _records_from_payload(payload: Any) -> list[dict[str, Any]]:
    """Normalize extractor output into a list of record mappings."""

    records: Any = payload
    if isinstance(payload, Mapping):
        for key in (
            "records",
            "extracted_records",
            "extractions",
            "entities",
            "drafts",
            "results",
            "data",
            "record",
        ):
            value = payload.get(key)
            if isinstance(value, (list, Mapping)):
                records = value
                break
        else:
            records = payload if "sequence" in payload or "entity_name_raw" in payload else []
    if isinstance(records, Mapping):
        nested_records = records.get("records", records.get("items"))
        records = nested_records if isinstance(nested_records, (list, Mapping)) else [records]
    if not isinstance(records, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in records:
        if not isinstance(item, Mapping):
            continue
        candidate = dict(item)
        nested = candidate.get("record")
        if isinstance(nested, Mapping):
            merged = {**dict(nested), **{k: v for k, v in candidate.items() if k != "record"}}
            candidate = merged
        normalized.append(candidate)
    return normalized


def _decisions_from_payload(payload: Any) -> list[dict[str, Any]]:
    decisions: Any = payload
    if isinstance(payload, Mapping):
        for key in ("decisions", "screening", "results", "papers", "screen"):
            value = payload.get(key)
            if isinstance(value, list):
                decisions = value
                break
            if isinstance(value, Mapping):
                decisions = value
                break
        else:
            if (
                ("paper_id" in payload or "paperId" in payload)
                and "decision" in payload
            ):
                decisions = [payload]
            else:
                decisions = []
    if isinstance(decisions, Mapping):
        nested_decisions = decisions.get("decisions", decisions.get("items"))
        if isinstance(nested_decisions, list):
            decisions = nested_decisions
        else:
            # Allow {"paper-id": "exclude", ...} mappings.
            decisions = [
                (
                    {"paper_id": key, "decision": value}
                    if isinstance(value, str)
                    else {"paper_id": key, **dict(value)}
                )
                for key, value in decisions.items()
                if isinstance(value, (str, Mapping))
            ]
    if not isinstance(decisions, list):
        return []
    return [dict(item) for item in decisions if isinstance(item, Mapping)]


def _verdicts_from_payload(payload: Any) -> list[dict[str, Any]]:
    verdicts: Any = payload
    if isinstance(payload, Mapping):
        for key in ("verdicts", "reviews", "results", "records"):
            value = payload.get(key)
            if isinstance(value, list):
                verdicts = value
                break
        else:
            if "record_id" in payload or "verdict" in payload:
                verdicts = [payload]
            else:
                verdicts = []
    if isinstance(verdicts, Mapping):
        nested_verdicts = verdicts.get("verdicts", verdicts.get("items"))
        if isinstance(nested_verdicts, list):
            verdicts = nested_verdicts
        elif "record_id" in verdicts or "verdict" in verdicts:
            verdicts = [verdicts]
        else:
            verdicts = [
                {"record_id": key, "verdict": value}
                for key, value in verdicts.items()
                if isinstance(value, str)
            ]
    if not isinstance(verdicts, list):
        return []
    return [dict(item) for item in verdicts if isinstance(item, Mapping)]


def _safe_id(paper_id: str) -> str:
    return SandboxSession._safe_paper_id(paper_id)


# ---------------------------------------------------------------------------
# Contract normalization
# ---------------------------------------------------------------------------


class _ContractEnvelope(BaseModel):
    """Strict shape check for an agent-produced contract draft.

    ``db_compiler`` remains the authority for rubric semantics; this model only
    rejects structurally unusable drafts before they reach the compiler.
    """

    model_config = ConfigDict(extra="allow")

    contract_version: str = "1.0.0"
    topic: str = "peptide_curation"
    question: str | None = None
    thresholds: dict[str, Any] = Field(default_factory=dict)
    metrics: Any = Field(default_factory=list)
    core_conditions: Any = Field(default_factory=list)
    sequence: dict[str, Any] = Field(default_factory=dict)
    criteria: Any = Field(default_factory=list)
    record_fields: Any = Field(default_factory=list)

    @field_validator("thresholds", "sequence", mode="before")
    @classmethod
    def _mapping_fields(cls, value: Any) -> Any:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError("contract section must be a JSON object")
        return dict(value)

    @field_validator("metrics", mode="before")
    @classmethod
    def _metrics_field(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, Mapping):
            return dict(value)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return [dict(item) if isinstance(item, Mapping) else item for item in value]
        raise ValueError("contract.metrics must be an object or array")

    @field_validator("core_conditions", "record_fields", mode="before")
    @classmethod
    def _sequence_fields(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, Mapping):
            return dict(value)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return list(value)
        if isinstance(value, str):
            return [value]
        raise ValueError("contract section must be an object or array")

    @field_validator("criteria", mode="before")
    @classmethod
    def _criteria_field(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, Mapping):
            return [dict(value)]
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return list(value)
        raise ValueError("contract.criteria must be an array")


def _threshold_holder(
    prepared: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return a mutable contract dict and its active threshold section."""

    for key in ("thresholds", "review_thresholds", "gate_thresholds"):
        value = prepared.get(key)
        if isinstance(value, Mapping):
            section = dict(value)
            prepared[key] = section
            return prepared, section
    for key in ("rubric", "review", "gates"):
        value = prepared.get(key)
        if isinstance(value, Mapping) and isinstance(value.get("thresholds"), Mapping):
            parent = dict(value)
            section = dict(parent["thresholds"])
            parent["thresholds"] = section
            prepared[key] = parent
            return prepared, section
    return prepared, None


def _apply_threshold_defaults(
    contract: Mapping[str, Any], cfg: PepForgeConfig
) -> dict[str, Any]:
    """Fill missing rubric thresholds from ``cfg.ablation.review_gate``.

    Explicit contract thresholds always win.  A contract that only declares a
    top-level ``min_s_rev`` keeps that value instead of being shadowed by a new
    ``thresholds`` block.
    """

    prepared = dict(contract)
    defaults = {
        "min_s_rev": float(cfg.ablation.review_gate.min_s_rev),
        "min_c_comp": float(cfg.ablation.review_gate.min_c_comp),
        "quote_match_threshold": _DEFAULT_THRESHOLDS["quote_match_threshold"],
    }
    prepared, section = _threshold_holder(prepared)
    if section is None:
        explicit_top = {
            key: prepared[key]
            for key in defaults
            if key in prepared and prepared[key] is not None
        }
        section = {**defaults, **explicit_top}
        prepared["thresholds"] = section
    else:
        for key, value in defaults.items():
            section.setdefault(key, value)
    return prepared


def _alias_value(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def prepare_contract_draft(
    raw: Mapping[str, Any] | str,
    cfg: PepForgeConfig,
    *,
    topic: str | None = None,
    question: str | None = None,
) -> dict[str, Any]:
    """Add safe structural defaults, then validate the draft with Pydantic."""

    mapping = _as_mapping(raw)
    if mapping is None:
        raise ValueError("contract draft must be a JSON object")
    nested = _as_mapping(mapping.get("contract"))
    if nested is not None:
        mapping = nested
    prepared = _apply_threshold_defaults(mapping, cfg)
    if "contract_version" not in prepared:
        version_alias = _alias_value(prepared, ("version",))
        if version_alias is not None:
            prepared["contract_version"] = str(version_alias)
    prepared.setdefault("contract_version", "1.0.0")
    if "topic" not in prepared:
        topic_alias = _alias_value(prepared, ("name", "title"))
        if topic_alias is not None:
            prepared["topic"] = str(topic_alias)
    prepared.setdefault("topic", topic or cfg.experiment.name or "peptide_curation")
    if question is not None:
        prepared.setdefault("question", question)
    if "metrics" not in prepared:
        metrics_alias = _alias_value(
            prepared, ("activity_metrics", "measurements", "metric_definitions")
        )
        if metrics_alias is not None:
            prepared["metrics"] = copy.deepcopy(metrics_alias)
    prepared.setdefault("metrics", [])
    if "core_conditions" not in prepared:
        conditions_alias = _alias_value(
            prepared,
            (
                "core_condition_fields",
                "condition_fields",
                "required_conditions",
                "context_fields",
                "comp_fields",
                "c_comp_fields",
                "conditions",
            ),
        )
        if conditions_alias is not None:
            prepared["core_conditions"] = copy.deepcopy(conditions_alias)
    prepared.setdefault("core_conditions", [])
    if "sequence" not in prepared:
        sequence_alias = _alias_value(prepared, ("entity", "sequence_rules"))
        if isinstance(sequence_alias, Mapping):
            prepared["sequence"] = dict(sequence_alias)
    sequence = prepared.get("sequence")
    if not isinstance(sequence, Mapping):
        sequence = {}
    sequence = dict(sequence)
    if not any(key in sequence for key in ("syntax_regex", "pattern", "regex")):
        sequence["syntax_regex"] = db_compiler.DEFAULT_SEQUENCE_PATTERN
    if not any(key in sequence for key in ("min_length", "min_len")):
        sequence["min_length"] = db_compiler.DEFAULT_SEQUENCE_MIN
    if not any(key in sequence for key in ("max_length", "max_len")):
        sequence["max_length"] = db_compiler.DEFAULT_SEQUENCE_MAX
    prepared["sequence"] = sequence
    prepared.setdefault("criteria", [])
    prepared.setdefault("record_fields", [])
    validated = _ContractEnvelope.model_validate(prepared)
    dumped = validated.model_dump()
    dumped.update(prepared)
    return dumped


def _normalize_compiled_contract(
    prepared: Mapping[str, Any],
) -> db_compiler.CompiledContract:
    try:
        return db_compiler.normalize_contract(prepared)
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid frozen contract: %s" % error) from error


def _contract_from_payload(payload: Any) -> dict[str, Any] | None:
    if not isinstance(payload, Mapping):
        return None
    for key in ("contract", "contract_json", "draft_contract", "proposed_contract"):
        nested = _as_mapping(payload.get(key))
        if nested is not None:
            return nested
    contract_keys = {
        "contract_version",
        "thresholds",
        "metrics",
        "core_conditions",
        "sequence",
    }
    if contract_keys & set(payload):
        return dict(payload)
    return None


def _load_contract_file(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(_read_text(path))
    except OSError as error:
        raise ValueError("Cannot read contract file %s: %s" % (path, error)) from error
    except ValueError as error:
        raise ValueError("Contract file is not valid JSON (%s): %s" % (path, error)) from error
    if not isinstance(payload, Mapping):
        raise ValueError("Contract file must contain a JSON object: %s" % path)
    nested = _as_mapping(payload.get("contract"))
    return nested if nested is not None else dict(payload)


# OpenAI Responses enforces strict JSON Schema for ``response_format``: every
# object node must declare ``additionalProperties: false`` and list every
# property as required.  Only the two closed-vocabulary payloads below qualify;
# contracts and extraction records are open-ended (menu-driven fields, nested
# ``components``) and reach the orchestrator as JSON text instead.
_SCREEN_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "paper_id": {"type": "string"},
                    "decision": {"type": "string"},
                    "reason": {"type": "string"},
                    "criterion_id": {"type": ["string", "null"]},
                },
                "required": ["paper_id", "decision", "reason", "criterion_id"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["decisions"],
    "additionalProperties": False,
}

_VERDICTS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "record_id": {"type": "string"},
                    "verdict": {"type": "string"},
                    "notes": {"type": "string"},
                },
                "required": ["record_id", "verdict", "notes"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Backend factory
# ---------------------------------------------------------------------------


def build_backend(cfg: PepForgeConfig) -> AgentBackend:
    """Return the backend selected by ``cfg.backend.kind``.

    Construction is lazy: no SDK import, credential lookup or network call
    happens here, which keeps ``--dry-run`` and factory tests hermetic.
    """

    kind = cfg.backend.kind
    if kind == "claude_sdk":
        return ClaudeSDKBackend(cfg.backend)
    if kind == "codex_sdk":
        return CodexSDKBackend(cfg.backend)
    if kind == "pure_api":
        return PureAPIBackend(cfg.backend)
    raise ValueError("Unsupported backend kind: %r" % (kind,))


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class Orchestrator:
    """Drive the full T0-T6 pipeline for one validated configuration."""

    def __init__(
        self,
        cfg: PepForgeConfig,
        *,
        run_dir: Path | None = None,
        backend: AgentBackend | None = None,
        cache_dir: Path | None = None,
        profile_dir: Path | None = None,
        skill_root: Path | None = None,
        approval_callback: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        if not isinstance(cfg, PepForgeConfig):
            raise TypeError("cfg must be a validated PepForgeConfig instance")
        self.cfg = cfg
        self.run_dir = Path(run_dir) if run_dir is not None else _default_run_directory(cfg)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path("cache")
        self.skill_root = (
            Path(skill_root) if skill_root is not None else DEFAULT_SKILL_ROOT
        )
        self.profile_dir = (
            Path(profile_dir) if profile_dir is not None else self._resolve_profile_dir()
        )
        self.approval_callback = approval_callback
        self.backend = backend if backend is not None else build_backend(cfg)
        self._owns_backend = backend is None
        self._secrets = _secrets_from_environment()
        self._role_cache: dict[str, str] = {}
        self._usage: dict[str, dict[str, float]] = {}
        self._usage_by_stage: dict[str, dict[str, float]] = {}
        self._candidates: list[dict[str, Any]] = []
        self._screened_advanced: list[dict[str, Any]] = []
        self._screen_decisions: list[dict[str, Any]] = []
        self._prepared_papers: list[dict[str, Any]] = []
        self._paper_results: list[dict[str, Any]] = []
        self._contract_events: list[dict[str, Any]] = []
        self._question = ""
        self._topic = cfg.experiment.name
        self._db_path: Path | None = None
        self._contract_path: Path | None = None
        self._corpus_root: Path | None = None
        self._extraction_failures = 0
        self._initialised = False

    # -- lifecycle -------------------------------------------------------
    def __enter__(self) -> "Orchestrator":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_backend and self.backend is not None:
            try:
                self.backend.close()
            finally:
                self._owns_backend = False

    # -- profile / prompt assembly --------------------------------------
    def _resolve_profile_dir(self) -> Path | None:
        profile_name = str(self.cfg.docker.profile or "").strip()
        container_profile = Path("/templates/profile")
        if container_profile.is_dir():
            return container_profile
        if profile_name:
            candidate = REPO_ROOT / "docker" / "profiles" / profile_name
            if candidate.is_dir():
                return candidate
        return None

    def _role_guide(self, role: str) -> str:
        cached = self._role_cache.get(role)
        if cached is not None:
            return cached
        variant = self.cfg.prompts.agent_variant
        path = (
            self.skill_root
            / "references"
            / "agents"
            / role
            / ("%s.md" % variant)
        )
        if not path.is_file():
            raise ValueError(
                "Agent role guide not found for role %r variant %r: %s"
                % (role, variant, path)
            )
        text = _read_text(path)
        self._role_cache[role] = text
        return text

    def _skill_document(self, name: str) -> str:
        path = self.skill_root / "references" / name
        if not path.is_file():
            raise ValueError("PepForge skill reference not found: %s" % path)
        return _read_text(path)

    def build_prompt(
        self,
        role: str,
        *,
        task: str,
        context: str,
        question: str | None = None,
    ) -> str:
        """Assemble a prompt, gated strictly by ``prompts.skill_enabled``."""

        if not self.cfg.prompts.skill_enabled:
            research_question = (question or self._question or "").strip()
            parts = ["Task: %s" % task]
            if research_question:
                parts.extend(["", "Research question:", research_question])
            parts.extend(
                [
                    "",
                    context,
                    "",
                    "Return your answer as instructed. When JSON is requested, return only a "
                    "single JSON object with no prose or Markdown fences.",
                ]
            )
            return "\n".join(parts).strip()

        skill_doc = _read_text(self.skill_root / "SKILL.md")
        sql_contract = self._skill_document("sql_contract.md")
        role_guide = self._role_guide(role)
        parts = [
            "# PepForge orchestration task (%s)" % role,
            "",
            "## Skill overview",
            "",
            skill_doc.strip(),
            "",
            "## Deterministic review and admission contract",
            "",
            sql_contract.strip(),
            "",
            "## Agent role guide",
            "",
            role_guide.strip(),
            "",
            "## Research question",
            "",
            (question or self._question or "").strip(),
            "",
            "## Task",
            "",
            task.strip(),
            "",
            "## Inputs and required output",
            "",
            context.strip(),
            "",
        ]
        return "\n".join(parts)

    # -- metadata / traces ----------------------------------------------
    @property
    def _meta_path(self) -> Path:
        return self.run_dir / "run_meta.json"

    def _read_meta(self) -> dict[str, Any]:
        try:
            payload = json.loads(_read_text(self._meta_path))
        except (OSError, ValueError):
            return {}
        return dict(payload) if isinstance(payload, Mapping) else {}

    def _update_meta(self, **fields: Any) -> None:
        if not self._initialised:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self._initialised = True
        metadata = self._read_meta()
        metadata.update(_sanitize(fields, self._secrets))
        metadata["updated_at"] = _utc_now()
        _write_json(self._meta_path, metadata)

    def _initialise_run(self, *, question: str) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._initialised = True
        dump_resolved_config(self.cfg, self.run_dir)
        metadata = {
            "run_id": uuid.uuid4().hex,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "experiment": self.cfg.experiment.name,
            "seed": self.cfg.experiment.seed,
            "status": "running",
            "dry_run": False,
            "backend": {
                "kind": self.cfg.backend.kind,
                "model": self.cfg.backend.model or None,
                "provider": self.cfg.backend.provider,
                "reasoning_effort": self.cfg.backend.reasoning_effort,
            },
            "backend_kind": self.cfg.backend.kind,
            "backend_model": self.cfg.backend.model or None,
            "model": self.cfg.backend.model or None,
            "git_commit": _git_commit(),
            "command": _command_line(),
            "python_version": platform.python_version(),
            "question": _redact(question, self._secrets),
            "topic": self._topic,
            "run_dir": str(self.run_dir),
            "cache_dir": str(self.cache_dir),
            "profile_dir": str(self.profile_dir) if self.profile_dir is not None else None,
            "skill_root": str(self.skill_root),
            "skill_enabled": bool(self.cfg.prompts.skill_enabled),
            "usage": self._usage_summary(),
            "counts": {key: 0 for key in (
                "candidates", "screened_in", "parsed_papers", "verified_records",
                "rejected_records", "pending_records", "total_records",
            )},
        }
        _write_json(self._meta_path, _sanitize(metadata, self._secrets))

    def _account_usage(self, result: AgentResult, stage: str) -> None:
        trace = result.trace
        for target in (self._usage, self._usage_by_stage.setdefault(stage, {})):
            target["calls"] = float(target.get("calls", 0.0)) + 1.0
            target["turns"] = float(target.get("turns", 0.0)) + float(trace.turns or 0)
            target["tool_calls"] = float(target.get("tool_calls", 0.0)) + float(
                trace.tool_calls or 0
            )
            target["uncached_input_tokens"] = float(
                target.get("uncached_input_tokens", 0.0)
            ) + float(trace.uncached_input_tokens or 0)
            target["cached_input_tokens"] = float(
                target.get("cached_input_tokens", 0.0)
            ) + float(trace.cached_input_tokens or 0)
            target["output_tokens"] = float(target.get("output_tokens", 0.0)) + float(
                trace.output_tokens or 0
            )
            target["reasoning_output_tokens"] = float(
                target.get("reasoning_output_tokens", 0.0)
            ) + float(trace.reasoning_output_tokens or 0)
            target["cache_creation_input_tokens"] = float(
                target.get("cache_creation_input_tokens", 0.0)
            ) + float(trace.cache_creation_input_tokens or 0)
            target["cost_usd"] = float(target.get("cost_usd", 0.0)) + float(
                trace.cost_usd or 0.0
            )
            target["duration_sec"] = float(target.get("duration_sec", 0.0)) + float(
                trace.duration_sec or 0.0
            )

    def _usage_summary(self) -> dict[str, Any]:
        def _clean(values: Mapping[str, float]) -> dict[str, Any]:
            summary: dict[str, Any] = {}
            for key, value in sorted(values.items()):
                summary[key] = round(value, 6) if key != "calls" else int(value)
            for key in (
                "calls",
                "turns",
                "tool_calls",
                "uncached_input_tokens",
                "cached_input_tokens",
                "output_tokens",
                "reasoning_output_tokens",
                "cache_creation_input_tokens",
                "cost_usd",
                "duration_sec",
            ):
                summary.setdefault(key, 0)
            summary["total_tokens"] = int(
                summary.get("uncached_input_tokens", 0)
                + summary.get("cached_input_tokens", 0)
                + summary.get("output_tokens", 0)
            )
            summary["input_tokens"] = int(
                summary.get("uncached_input_tokens", 0)
                + summary.get("cached_input_tokens", 0)
            )
            return summary

        return {
            **_clean(self._usage),
            "by_stage": {
                stage: _clean(values)
                for stage, values in sorted(self._usage_by_stage.items())
            },
        }

    def _call_agent(
        self,
        role: str,
        stage: str,
        prompt: str,
        *,
        workspace: Path,
        paper_id: str = "run",
        round_number: int | None = None,
        json_schema: dict[str, Any] | None = None,
        mcp_servers: Mapping[str, Mapping[str, Any]] | None = None,
        claude_config_dir: Path | None = None,
        codex_home: Path | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[AgentResult, dict[str, Any]]:
        workspace = Path(workspace)
        workspace.mkdir(parents=True, exist_ok=True)
        pure = self.cfg.backend.kind == "pure_api"
        call_metadata = {
            "stage": stage,
            "role": role,
            "paper_id": paper_id,
            "round": round_number,
            "round_number": round_number,
            "run_dir": str(self.run_dir),
            "cache_dir": str(self.cache_dir),
            "database_path": str(self._db_path) if self._db_path is not None else None,
            "db_path": str(self._db_path) if self._db_path is not None else None,
            "contract_path": (
                str(self._contract_path) if self._contract_path is not None else None
            ),
            "contract_file": (
                str(self._contract_path) if self._contract_path is not None else None
            ),
        }
        if metadata:
            call_metadata.update(dict(metadata))
        request = TaskRequest(
            task=prompt,
            paper_id=paper_id,
            workspace=workspace,
            metadata=call_metadata,
            model=self.cfg.backend.model or None,
            mcp_servers={} if pure else dict(mcp_servers or {}),
            disallowed_tools=[],
            max_turns=self.cfg.backend.max_turns,
            timeout_sec=self.cfg.backend.timeout_sec,
            reasoning_effort=self.cfg.backend.reasoning_effort,
            setting_sources=[] if self.cfg.backend.kind == "claude_sdk" else None,
            claude_config_dir=None if pure else claude_config_dir,
            codex_home=None if pure else codex_home,
            env={} if pure else {
                "PEPFORGE_RUN_DIR": str(self.run_dir),
                "PEPFORGE_CACHE_DIR": str(self.cache_dir),
                **(
                    {"PEPFORGE_DB_PATH": str(self._db_path)}
                    if self._db_path is not None else {}
                ),
                **(
                    {"PEPFORGE_CONTRACT_PATH": str(self._contract_path)}
                    if self._contract_path is not None else {}
                ),
            },
            json_schema=None if pure else json_schema,
            skills=None,
            add_dirs=(
                []
                if pure or not self.cfg.prompts.skill_enabled
                else [self.skill_root]
            ),
            sandbox_mode=None if pure else "workspace_write",
        )
        started = time.monotonic()
        try:
            result = self.backend.run_task(request)
        except Exception as error:  # a backend failure is auditable, never silent
            result = AgentResult(
                success=False,
                error="%s: %s" % (type(error).__name__, _redact(error, self._secrets)),
                trace=TraceRecord(duration_sec=time.monotonic() - started),
            )
        if not isinstance(result, AgentResult):
            result = AgentResult(
                success=False,
                error="Agent backend returned an unexpected result type: %s"
                % type(result).__name__,
                trace=TraceRecord(duration_sec=time.monotonic() - started),
            )
        self._account_usage(result, stage)
        event = {
            "timestamp": _utc_now(),
            "event": "agent_call",
            "stage": stage,
            "role": role,
            "paper_id": paper_id,
            "round": round_number,
            "success": bool(result.success),
            "error": _redact(result.error, self._secrets) if result.error else None,
            "turns": int(result.trace.turns or 0),
            "tool_calls": int(result.trace.tool_calls or 0),
            "uncached_input_tokens": int(result.trace.uncached_input_tokens or 0),
            "cached_input_tokens": int(result.trace.cached_input_tokens or 0),
            "output_tokens": int(result.trace.output_tokens or 0),
            "reasoning_output_tokens": int(result.trace.reasoning_output_tokens or 0),
            "cache_creation_input_tokens": int(
                result.trace.cache_creation_input_tokens or 0
            ),
            "cost_usd": float(result.trace.cost_usd or 0.0),
            "duration_sec": float(result.trace.duration_sec or 0.0),
            "prompt_sha256": _sha256_text(prompt),
        }
        _append_jsonl(self.run_dir / "traces" / "pipeline.jsonl", event)
        return result, event

    # -- contract resolution --------------------------------------------
    def _contract_workspace(self) -> Path:
        return self.run_dir / "workspaces" / "contract"

    def _freeze_contract(
        self, prepared: Mapping[str, Any]
    ) -> tuple[Path, db_compiler.CompiledContract]:
        compiled = _normalize_compiled_contract(prepared)
        path = self.run_dir / "contract.json"
        _write_json(path, compiled.raw)
        return path, compiled

    def _await_approval(
        self,
        prepared: Mapping[str, Any],
        compiled: db_compiler.CompiledContract,
    ) -> dict[str, Any]:
        approved = False
        approval_error: str | None = None
        if self.approval_callback is not None:
            try:
                approved = bool(
                    self.approval_callback(
                        {
                            "gate": "G1",
                            "stage": "T2",
                            "run_dir": str(self.run_dir),
                            "question": self._question,
                            "topic": self._topic,
                            "contract": dict(prepared),
                            "contract_sha256": compiled.sha256,
                        }
                    )
                )
            except Exception as error:  # a broken approval hook is a rejection
                approval_error = "%s: %s" % (
                    type(error).__name__,
                    _redact(error, self._secrets),
                )
                approved = False
        if not approved:
            draft_path = _write_json(
                self.run_dir / "contract_draft.json", prepared
            )
            self._update_meta(
                status="awaiting_approval",
                contract_draft=str(draft_path),
                contract_sha256=compiled.sha256,
                approval_error=approval_error,
                usage=self._usage_summary(),
            )
            return {
                "status": "awaiting_approval",
                "run_dir": str(self.run_dir),
                "run_meta": str(self._meta_path),
                "contract_draft": str(draft_path),
                "contract_sha256": compiled.sha256,
                "approval_error": approval_error,
                "usage": self._usage_summary(),
            }
        return {"status": "approved"}

    def _proposal_contract(self) -> dict[str, Any]:
        task = (
            "Propose a concise, domain-neutral PepForge record contract for the research "
            "question. Include a version, topic, rubric thresholds, at least one quantitative "
            "metric with a canonical unit and any convertible units, the core contextual "
            "conditions needed for completeness, a peptide sequence policy, and atomic "
            "eligibility criteria. Return one JSON object."
        )
        context = (
            "Research question:\n%s\n\n"
            "Return a single JSON object with keys contract_version, topic, question, "
            "thresholds, metrics, core_conditions, sequence, criteria and record_fields."
            % self._question
        )
        prompt = self.build_prompt(ROLE_SCHEMA, task=task, context=context)
        result, event = self._call_agent(
            ROLE_SCHEMA,
            "t2_proposal",
            prompt,
            workspace=self._contract_workspace(),
            json_schema=None,
        )
        self._contract_events.append(event)
        if not result.success:
            raise RuntimeError(
                "Contract proposal failed: %s"
                % (result.error or "agent returned an unsuccessful result")
            )
        payload = _result_payload(result)
        raw = _contract_from_payload(payload)
        if raw is None:
            raise ValueError(
                "Contract proposal did not return a JSON contract object; "
                "expected a fenced JSON object or structured output"
            )
        summary = {
            "event": "t1_t2_summary",
            "timestamp": _utc_now(),
            "mode": "proposal",
            "aligned": False,
            "contract": _sanitize(raw, self._secrets),
        }
        _write_jsonl(
            self.run_dir / "traces" / "t1_t2.jsonl",
            [*self._contract_events, summary],
        )
        _append_jsonl(self.run_dir / "traces" / "pipeline.jsonl", summary)
        return raw

    def _co_design_contract(self) -> dict[str, Any]:
        task = (
            "Decompose the research question into a testable protocol seed with "
            "eligibility criterion IDs, units, comparators, evidence levels, provenance "
            "needs and unresolved Guide decisions. Return one JSON object."
        )
        context = "Research question:\n%s" % self._question
        prompt = self.build_prompt(ROLE_ANALYSIS, task=task, context=context)
        analysis_result, analysis_event = self._call_agent(
            ROLE_ANALYSIS,
            "t1_analysis",
            prompt,
            workspace=self._contract_workspace(),
            json_schema=None,
        )
        self._contract_events.append(analysis_event)
        if not analysis_result.success:
            raise RuntimeError(
                "T1 study analysis failed: %s"
                % (analysis_result.error or "agent returned an unsuccessful result")
            )
        task_spec = _result_payload(analysis_result)
        if not isinstance(task_spec, Mapping):
            task_spec = {"summary": analysis_result.output}
        task_spec = dict(task_spec)

        latest_contract: dict[str, Any] | None = None
        evidence_payload: Mapping[str, Any] = {}
        aligned = False
        max_rounds = self.cfg.ablation.co_design_max_rounds
        for round_number in range(1, max_rounds + 1):
            evidence_task = (
                "Act as the evidence track. Design a high-recall search and two-stage "
                "screening plan that makes every eligibility criterion testable. Compare "
                "your requirements with the data track contract below and report whether "
                "the two tracks are aligned. Return one JSON object with an 'aligned' "
                "boolean and a 'feedback' list."
            )
            evidence_context = (
                "Task specification:\n%s\n\nData-track contract:\n%s\n\nRound: %d/%d"
                % (
                    json.dumps(task_spec, indent=2, sort_keys=True, default=str),
                    json.dumps(latest_contract or {}, indent=2, sort_keys=True, default=str),
                    round_number,
                    max_rounds,
                )
            )
            evidence_prompt = self.build_prompt(
                ROLE_SEARCH, task=evidence_task, context=evidence_context
            )
            evidence_result, evidence_event = self._call_agent(
                ROLE_SEARCH,
                "t2_evidence",
                evidence_prompt,
                workspace=self._contract_workspace(),
                round_number=round_number,
                json_schema=None,
            )
            self._contract_events.append(evidence_event)
            evidence_payload = _result_payload(evidence_result) or {}
            if not isinstance(evidence_payload, Mapping):
                evidence_payload = {}

            data_task = (
                "Act as the data track. Select the smallest atomic field set that answers "
                "the question, define conditional requirements and missingness policy, and "
                "reconcile the evidence-track feedback. Return one JSON object containing "
                "the complete draft contract and an 'aligned' boolean."
            )
            data_context = (
                "Task specification:\n%s\n\nEvidence-track plan and feedback:\n%s\n\n"
                "Current draft contract:\n%s\n\nRound: %d/%d"
                % (
                    json.dumps(task_spec, indent=2, sort_keys=True, default=str),
                    json.dumps(evidence_payload, indent=2, sort_keys=True, default=str),
                    json.dumps(latest_contract or {}, indent=2, sort_keys=True, default=str),
                    round_number,
                    max_rounds,
                )
            )
            data_prompt = self.build_prompt(
                ROLE_SCHEMA, task=data_task, context=data_context
            )
            data_result, data_event = self._call_agent(
                ROLE_SCHEMA,
                "t2_data",
                data_prompt,
                workspace=self._contract_workspace(),
                round_number=round_number,
                json_schema=None,
            )
            self._contract_events.append(data_event)
            data_payload = _result_payload(data_result) or {}
            if isinstance(data_payload, Mapping):
                candidate = _contract_from_payload(data_payload)
                if candidate is not None:
                    latest_contract = candidate
                aligned = bool(data_payload.get("aligned")) or bool(
                    evidence_payload.get("aligned")
                )
            if aligned and latest_contract is not None:
                break

        if latest_contract is None:
            raise ValueError("T2 co-design did not produce a JSON contract object")

        if self.cfg.ablation.enable_test_refine:
            for round_number in range(1, self.cfg.ablation.test_refine_max_rounds + 1):
                refine_task = (
                    "Act as the deterministic validation engineer. Test the draft contract "
                    "for schema shape, unit normalization, missingness states, sequence "
                    "policy and admission boundaries. Fix only contract-layer defects and "
                    "return the refined complete contract plus a 'passed' boolean."
                )
                refine_context = (
                    "Draft contract:\n%s\n\nRefinement round: %d/%d"
                    % (
                        json.dumps(latest_contract, indent=2, sort_keys=True, default=str),
                        round_number,
                        self.cfg.ablation.test_refine_max_rounds,
                    )
                )
                refine_prompt = self.build_prompt(
                    ROLE_REFINE, task=refine_task, context=refine_context
                )
                refine_result, refine_event = self._call_agent(
                    ROLE_REFINE,
                    "t2_refine",
                    refine_prompt,
                    workspace=self._contract_workspace(),
                    round_number=round_number,
                    json_schema=None,
                )
                self._contract_events.append(refine_event)
                refine_payload = _result_payload(refine_result)
                if isinstance(refine_payload, Mapping):
                    candidate = _contract_from_payload(refine_payload)
                    if candidate is not None:
                        latest_contract = candidate
                    if any(
                        refine_payload.get(key) is True
                        for key in ("passed", "converged", "aligned")
                    ):
                        break

        summary = {
            "event": "t1_t2_summary",
            "timestamp": _utc_now(),
            "aligned": aligned,
            "co_design_rounds": max_rounds,
            "task_spec": _sanitize(task_spec, self._secrets),
            "contract": _sanitize(latest_contract, self._secrets),
        }
        events = [*self._contract_events, summary]
        _write_jsonl(self.run_dir / "traces" / "t1_t2.jsonl", events)
        _append_jsonl(self.run_dir / "traces" / "pipeline.jsonl", summary)
        return latest_contract

    def _resolve_contract(
        self,
        *,
        question: str,
        contract_path: Path | None,
        topic: str | None,
        auto_approve: bool,
    ) -> tuple[Path | None, db_compiler.CompiledContract | None, dict[str, Any] | None]:
        supplied = contract_path or self.cfg.ablation.external_contract_path
        source = self.cfg.ablation.contract_source
        if supplied is not None:
            raw = _load_contract_file(Path(supplied))
            prepared = _apply_threshold_defaults(raw, self.cfg)
            summary = {
                "event": "t1_t2_summary",
                "timestamp": _utc_now(),
                "mode": "external",
                "contract_source": source,
                "contract": _sanitize(prepared, self._secrets),
            }
            _write_jsonl(self.run_dir / "traces" / "t1_t2.jsonl", [summary])
            _append_jsonl(self.run_dir / "traces" / "pipeline.jsonl", summary)
            path, compiled = self._freeze_contract(prepared)
            return path, compiled, None

        if source == "zero_shot" or not self.cfg.ablation.enable_co_design:
            raw = self._proposal_contract()
            prepared = prepare_contract_draft(
                raw, self.cfg, topic=topic, question=question
            )
        else:
            raw = self._co_design_contract()
            prepared = prepare_contract_draft(
                raw, self.cfg, topic=topic, question=question
            )

        compiled = _normalize_compiled_contract(prepared)
        self._topic = str(topic or prepared.get("topic") or self.cfg.experiment.name)
        if source == "agent_hitl" and not auto_approve:
            approval = self._await_approval(prepared, compiled)
            if approval["status"] != "approved":
                return None, None, approval
        path, compiled = self._freeze_contract(prepared)
        return path, compiled, None

    # -- T3 acquisition --------------------------------------------------
    @staticmethod
    def _normalize_identity(
        entry: Mapping[str, Any], index: int | None = None
    ) -> dict[str, Any]:
        pmid = db_compiler.normalize_pmid(entry.get("pmid"))
        doi = db_compiler.normalize_doi(entry.get("doi"))
        pmcid = db_compiler.normalize_pmcid(entry.get("pmcid"))
        paper_id = entry.get("paper_id")
        if not paper_id:
            if pmid:
                paper_id = "pmid:%s" % pmid
            elif doi:
                paper_id = "doi:%s" % doi
            elif pmcid:
                paper_id = "pmcid:%s" % pmcid
            else:
                fingerprint = json.dumps(
                    {
                        "title": entry.get("title"),
                        "abstract": entry.get("abstract"),
                        "text": entry.get("text"),
                        "source_path": entry.get("source_path"),
                        "markdown_path": entry.get("markdown_path"),
                    },
                    sort_keys=True,
                    default=str,
                )
                paper_id = "paper:%s" % _sha256_text(fingerprint)[:16]
        return {
            "paper_id": str(paper_id),
            "pmid": pmid,
            "doi": doi,
            "pmcid": pmcid,
        }

    def _load_corpus(self, path: Path) -> list[dict[str, Any]]:
        try:
            text = _read_text(path)
        except OSError as error:
            raise ValueError("Cannot read corpus file %s: %s" % (path, error)) from error
        suffix = path.suffix.lower()
        payload: Any = None
        if suffix in {".jsonl", ".ndjson"}:
            payload = []
            for line_number, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    payload.append(json.loads(line))
                except ValueError as error:
                    raise ValueError(
                        "Corpus JSONL line %d is invalid JSON: %s" % (line_number, error)
                    ) from error
        else:
            try:
                payload = json.loads(text)
            except ValueError:
                # Accept JSONL content in a .json file as a convenience.
                lines = [line for line in text.splitlines() if line.strip()]
                try:
                    payload = [json.loads(line) for line in lines]
                except ValueError as error:
                    raise ValueError(
                        "Corpus file is not valid JSON or JSONL: %s" % error
                    ) from error
        entries: Any = payload
        if isinstance(payload, Mapping):
            for key in ("papers", "candidates", "corpus", "records", "items"):
                value = payload.get(key)
                if isinstance(value, list):
                    entries = value
                    break
            if "paper_id" in payload or "title" in payload or "text" in payload:
                entries = [payload]
        if not isinstance(entries, list) or not all(
            isinstance(item, Mapping) for item in entries
        ):
            raise ValueError(
                "Corpus must contain a JSON array of paper objects or an object with a "
                "'papers' array: %s" % path
            )
        if not entries:
            raise ValueError("Corpus contains no papers: %s" % path)
        return [dict(item) for item in entries]

    def _acquire_candidates(
        self,
        *,
        question: str,
        corpus: Path | None,
        max_papers: int | None,
    ) -> list[dict[str, Any]]:
        if corpus is not None:
            raw_entries = self._load_corpus(Path(corpus))
            self._corpus_root = Path(corpus).resolve().parent
            source = {"kind": "corpus", "path": str(corpus), "query": None}
        else:
            payload = search_fetch.search(
                question,
                source="europepmc",
                candidate_limit=max_papers,
                snapshot=self.run_dir / "search_snapshot.json",
                cache_dir=self.cache_dir,
            )
            raw_entries = [dict(item) for item in payload.get("papers") or []]
            source = {
                "kind": "search",
                "path": None,
                "query": question,
                "source": payload.get("source"),
                "snapshot": payload.get("snapshot"),
                "sha256": payload.get("sha256"),
            }
            if not raw_entries:
                raise ValueError("Literature search returned no candidate papers")

        candidates: list[dict[str, Any]] = []
        seen: set[str] = set()
        used_safe_ids: set[str] = set()
        for index, entry in enumerate(raw_entries):
            identity = self._normalize_identity(entry, index)
            paper_id = identity["paper_id"]
            if paper_id in seen:
                continue
            seen.add(paper_id)
            safe = _safe_id(paper_id)
            if safe in used_safe_ids:
                safe = "%s_%s" % (safe, _sha256_text(paper_id)[:6])
            used_safe_ids.add(safe)
            candidate = dict(entry)
            candidate.update(identity)
            candidate["safe_id"] = safe
            candidates.append(candidate)

        for candidate in candidates:
            if corpus is not None:
                # A frozen corpus is authoritative and must stay fully offline; it
                # never triggers discovery or download.
                continue
            if candidate.get("source_path") or candidate.get("markdown_path"):
                continue
            if not (
                candidate.get("pmid")
                or candidate.get("doi")
                or candidate.get("pmcid")
            ):
                continue
            try:
                fetched = search_fetch.fetch(
                    pmid=candidate.get("pmid"),
                    doi=candidate.get("doi"),
                    pmcid=candidate.get("pmcid"),
                    cache_dir=self.cache_dir,
                    include_fulltext=True,
                )
            except Exception as error:
                candidate["material_status"] = "unavailable"
                candidate["retrieval_error"] = _redact(error, self._secrets)
                continue
            metadata = fetched.get("metadata") or {}
            if isinstance(metadata, Mapping):
                for key in ("title", "journal", "year", "abstract", "authors", "doi"):
                    if candidate.get(key) in (None, "", []) and metadata.get(key) not in (
                        None,
                        "",
                        [],
                    ):
                        candidate[key] = metadata[key]
            artifacts = [
                artifact
                for artifact in fetched.get("artifacts") or []
                if isinstance(artifact, Mapping)
            ]
            for artifact in artifacts:
                relative = artifact.get("cache_path")
                if not relative:
                    continue
                cached = self.cache_dir / str(relative)
                if cached.is_file():
                    candidate["source_path"] = str(cached)
                    candidate["source_sha256"] = artifact.get("sha256")
                    candidate["source_kind"] = artifact.get("kind")
                    candidate["source_content_type"] = artifact.get("content_type")
                    break
            candidate["fulltext"] = fetched.get("fulltext")

        self._candidates = candidates
        _write_json(
            self.run_dir / "candidates.json",
            {
                "schema_version": 1,
                "source": source,
                "count": len(candidates),
                "papers": [
                    self._public_candidate(candidate) for candidate in candidates
                ],
            },
        )
        return candidates

    @staticmethod
    def _public_candidate(candidate: Mapping[str, Any]) -> dict[str, Any]:
        public: dict[str, Any] = {}
        for key, value in candidate.items():
            if key in {"text", "parsed_markdown", "markdown", "_markdown"}:
                continue
            if isinstance(value, Path):
                public[key] = str(value)
            else:
                public[key] = value
        return public

    # -- T3 screening ----------------------------------------------------
    @staticmethod
    def _normalize_decision(item: Mapping[str, Any]) -> str:
        raw = item.get("decision", item.get("screen", item.get("label", "include")))
        text = str(raw or "").strip().casefold()
        if text in {
            "exclude",
            "excluded",
            "reject",
            "rejected",
            "no",
            "ineligible",
            "not_eligible",
        }:
            return "exclude"
        if text in {"uncertain", "maybe", "borderline", "unclear"}:
            return "uncertain"
        if text in {"include", "included", "advance", "yes", "eligible"}:
            return "include"
        return "include"  # lenient default: never silently discard a candidate

    def _screen_candidates(
        self, candidates: Sequence[Mapping[str, Any]], question: str
    ) -> list[dict[str, Any]]:
        by_id = {str(item["paper_id"]): dict(item) for item in candidates}
        decisions_by_id: dict[str, dict[str, Any]] = {}
        if not self.cfg.ablation.enable_screen:
            for paper_id in by_id:
                decisions_by_id[paper_id] = {
                    "paper_id": paper_id,
                    "decision": "include",
                    "reason": "screening disabled (a2_no_screen)",
                    "criterion_id": None,
                }
        else:
            summaries = [
                {
                    "paper_id": item["paper_id"],
                    "title": item.get("title") or "",
                    "abstract": item.get("abstract") or "",
                    "journal": item.get("journal"),
                    "year": item.get("year") or item.get("publication_year"),
                    "pmid": item.get("pmid"),
                    "doi": item.get("doi"),
                    "pmcid": item.get("pmcid"),
                }
                for item in candidates
            ]
            task = (
                "Perform lenient Stage 1 title/abstract screening against the frozen "
                "contract. Exclude only candidates whose metadata affirmatively violates "
                "an eligibility criterion. Advance include and uncertain candidates. "
                "Return one JSON object with a 'decisions' array; each decision needs "
                "paper_id, decision (include/uncertain/exclude), reason and criterion_id."
            )
            context = "Candidates:\n%s" % json.dumps(
                summaries, indent=2, ensure_ascii=False, sort_keys=True, default=str
            )
            prompt = self.build_prompt(ROLE_SEARCH, task=task, context=context)
            result, _event = self._call_agent(
                ROLE_SEARCH,
                "t3_screen",
                prompt,
                workspace=self.run_dir / "workspaces" / "screen",
                json_schema=_SCREEN_JSON_SCHEMA,
            )
            payload = _result_payload(result) if result.success else None
            for item in _decisions_from_payload(payload):
                paper_id = item.get("paper_id")
                if paper_id in by_id:
                    decisions_by_id[str(paper_id)] = {
                        "paper_id": str(paper_id),
                        "decision": self._normalize_decision(item),
                        "reason": str(
                            item.get("reason")
                            or item.get("reason_code")
                            or item.get("rationale")
                            or ""
                        ),
                        "criterion_id": item.get("criterion_id")
                        or item.get("criterion"),
                    }
            failure_reason = (
                None
                if result.success
                else _redact(result.error, self._secrets)
            )
            for paper_id in by_id:
                if paper_id not in decisions_by_id:
                    decisions_by_id[paper_id] = {
                        "paper_id": paper_id,
                        "decision": "include",
                        "reason": (
                            "lenient default: screen response missing (%s)"
                            % (failure_reason or "no decision")
                        ),
                        "criterion_id": None,
                    }

        decisions = [decisions_by_id[paper_id] for paper_id in by_id]
        advanced: list[dict[str, Any]] = []
        enriched: list[dict[str, Any]] = []
        for candidate in candidates:
            decision = decisions_by_id[str(candidate["paper_id"])]
            paper = dict(candidate)
            paper["screening"] = decision
            enriched.append(self._public_candidate(paper))
            if decision["decision"] in {"include", "uncertain"}:
                advanced.append(paper)
        self._screen_decisions = decisions
        self._screened_advanced = advanced
        self._write_screened(enriched, decisions)
        return advanced

    def _write_screened(
        self,
        papers: Sequence[Mapping[str, Any]],
        decisions: Sequence[Mapping[str, Any]],
    ) -> None:
        counts = {decision: 0 for decision in ("include", "uncertain", "exclude")}
        for item in decisions:
            counts[str(item.get("decision"))] = counts.get(str(item.get("decision")), 0) + 1
        advanced = counts.get("include", 0) + counts.get("uncertain", 0)
        _write_json(
            self.run_dir / "screened.json",
            {
                "schema_version": 1,
                "screen_enabled": bool(self.cfg.ablation.enable_screen),
                "count": len(papers),
                "advanced": advanced,
                "screened_in": advanced,
                "counts": {
                    **counts,
                    "advanced": advanced,
                },
                "decisions": list(decisions),
                "papers": list(papers),
            },
        )

    # -- T3 parsing ------------------------------------------------------
    @staticmethod
    def _page_number(value: Any, fallback: int) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = fallback
        return max(1, number)

    @staticmethod
    def _page_from_name(path: Path, fallback: int) -> int:
        match = re.search(r"(?i)(?:page[-_]?|p)(\d{1,4})", path.stem)
        if match:
            return max(1, int(match.group(1)))
        return fallback

    @staticmethod
    def _page_records(value: Any) -> list[dict[str, Any]]:
        """Keep parsed page/text metadata for risk detection (not image paths)."""

        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            return []
        records: list[dict[str, Any]] = []
        for item in value:
            if not isinstance(item, Mapping):
                continue
            if any(
                key in item
                for key in ("characters", "text", "images", "image_area_ratio", "markdown")
            ):
                records.append(dict(item))
        return records

    def _resolve_input_path(self, value: Any) -> Path:
        path = Path(str(value)).expanduser()
        if path.is_file():
            return path
        if self._corpus_root is not None and not path.is_absolute():
            candidate = self._corpus_root / path
            if candidate.is_file():
                return candidate
        return path

    def _normalize_images(self, value: Any) -> list[dict[str, Any]]:
        images: list[dict[str, Any]] = []

        def _add(raw_path: Any, page: Any, fallback: int) -> None:
            if not raw_path:
                return
            path = self._resolve_input_path(raw_path)
            if not path.is_file():
                return
            images.append(
                {
                    "page": self._page_number(page, self._page_from_name(path, fallback)),
                    "path": str(path),
                }
            )

        if isinstance(value, Mapping):
            for index, (page, raw_path) in enumerate(value.items(), 1):
                if isinstance(raw_path, Mapping):
                    _add(
                        raw_path.get("path")
                        or raw_path.get("image_path")
                        or raw_path.get("image")
                        or raw_path.get("file")
                        or raw_path.get("local_path"),
                        raw_path.get("page", page),
                        index,
                    )
                else:
                    _add(raw_path, page, index)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for index, item in enumerate(value, 1):
                if isinstance(item, Mapping):
                    _add(
                        item.get("path")
                        or item.get("image_path")
                        or item.get("image")
                        or item.get("file")
                        or item.get("local_path")
                        or item.get("source_path"),
                        item.get("page") or item.get("page_no") or item.get("number"),
                        index,
                    )
                else:
                    _add(item, None, index)
        deduped: dict[int, dict[str, Any]] = {}
        for image in images:
            deduped.setdefault(int(image["page"]), image)
        return [deduped[page] for page in sorted(deduped)]

    def _normalize_risk_flags(
        self,
        supplied: Any,
        computed: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        if isinstance(supplied, str):
            supplied = _as_mapping(supplied)
        if isinstance(supplied, Mapping):
            flags: dict[str, Any] = dict(supplied)
            if not isinstance(flags.get("flags"), list):
                flags["flags"] = list(flags.get("flag_codes") or [])
        elif isinstance(supplied, Sequence) and not isinstance(supplied, (str, bytes)):
            flags = {"flags": [item for item in supplied if isinstance(item, Mapping)]}
        else:
            flags = {}
        if computed:
            flags.setdefault("flags", list(computed.get("flags") or []))
            flags.setdefault(
                "vision_pages", [int(page) for page in computed.get("vision_pages") or []]
            )
            flags.setdefault("requires_vision", bool(computed.get("requires_vision")))
            flags.setdefault("flag_codes", list(computed.get("flag_codes") or []))
            flags.setdefault("counts", dict(computed.get("counts") or {}))
        vision_pages = sorted(
            {
                int(page)
                for page in flags.get("vision_pages") or []
                if str(page).strip().lstrip("-").isdigit()
            }
        )
        flags["vision_pages"] = vision_pages
        if "requires_vision" in flags:
            raw_requires = flags["requires_vision"]
            if isinstance(raw_requires, str):
                flags["requires_vision"] = raw_requires.strip().lower() in {
                    "true",
                    "1",
                    "yes",
                    "y",
                }
            else:
                flags["requires_vision"] = bool(raw_requires)
        elif computed is not None:
            flags["requires_vision"] = bool(computed.get("requires_vision"))
        else:
            flags["requires_vision"] = False
        flags.setdefault("flags", [])
        flags.setdefault("flag_codes", [
            flag.get("code") for flag in flags["flags"] if isinstance(flag, Mapping)
        ])
        return flags

    def _parse_candidate_material(
        self, candidate: Mapping[str, Any]
    ) -> tuple[str, str, Mapping[str, Any] | None]:
        """Return ``(markdown, material_status, parsed_document)``."""

        document: Mapping[str, Any] | None = None
        parsed_markdown = candidate.get("parsed_markdown") or candidate.get("markdown")
        if isinstance(parsed_markdown, Path):
            path = self._resolve_input_path(parsed_markdown)
            if path.is_file():
                return _read_text(path), "full_text", None
        elif isinstance(parsed_markdown, str) and parsed_markdown.strip():
            if "\n" not in parsed_markdown:
                possible_path = self._resolve_input_path(parsed_markdown)
                if possible_path.is_file():
                    return _read_text(possible_path), "full_text", None
            return parsed_markdown, "full_text", None

        markdown_path = candidate.get("markdown_path")
        if markdown_path:
            path = self._resolve_input_path(markdown_path)
            if path.is_file():
                return _read_text(path), "full_text", None

        source_path = candidate.get("source_path")
        if source_path:
            path = self._resolve_input_path(source_path)
            if path.is_file():
                suffix = path.suffix.lower()
                source_kind = str(candidate.get("source_kind") or "").lower()
                content_type = str(candidate.get("source_content_type") or "").lower()
                if suffix in {".xml", ".nxml", ".jats"} or "xml" in source_kind:
                    document = parse_md.parse_jats(path)
                elif (
                    suffix == ".pdf"
                    or "pdf" in source_kind
                    or "application/pdf" in content_type
                ):
                    document = parse_md.parse_pdf(
                        path,
                        vision_mode=self.cfg.ablation.vision_mode,
                        render_dir=self.cache_dir / "vision" / candidate["safe_id"],
                    )
                elif suffix in {".txt", ".md", ".markdown"}:
                    return _read_text(path), "full_text", None
                elif suffix in {".xlsx", ".xlsm", ".docx", ".csv", ".tsv"}:
                    document = parse_md.parse_auto(
                        path,
                        vision_mode=self.cfg.ablation.vision_mode,
                        render_dir=self.cache_dir / "vision" / candidate["safe_id"],
                    )
                else:
                    # Content-addressed cache payloads have no filename suffix;
                    # fall back to UTF-8 text (or inline JATS detection).
                    try:
                        text = _read_text(path)
                    except UnicodeError:
                        return "", "unavailable", None
                    stripped = text.lstrip()
                    if stripped.startswith("<?xml") or "<article" in stripped[:2000]:
                        document = parse_md.parse_jats(text)
                    else:
                        return text, "full_text", None
                return str(document.get("markdown") or ""), "full_text", document

        text = candidate.get("text")
        if isinstance(text, str) and text.strip():
            stripped = text.lstrip()
            if stripped.startswith("<?xml") or "<article" in stripped[:2000]:
                document = parse_md.parse_jats(text)
                return str(document.get("markdown") or ""), "full_text", document
            return text, "full_text", None

        abstract = candidate.get("abstract")
        if isinstance(abstract, str) and abstract.strip():
            title = str(candidate.get("title") or candidate["paper_id"])
            markdown = "# %s\n\n## Abstract\n\n%s\n" % (title, abstract.strip())
            return markdown, "abstract_only", None
        return "", "unavailable", None

    def _prepare_papers(
        self, candidates: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        prepared: list[dict[str, Any]] = []
        for candidate in candidates:
            safe_id = str(candidate["safe_id"])
            markdown, material_status, document = self._parse_candidate_material(candidate)
            images = self._normalize_images(
                candidate.get("page_images") or candidate.get("pages")
            )
            if document is not None:
                rendered = (document.get("vision") or {}).get("images") or []
                for item in self._normalize_images(rendered):
                    if int(item["page"]) not in {int(image["page"]) for image in images}:
                        images.append(item)
            images.sort(key=lambda item: int(item["page"]))
            computed = None
            if document is not None:
                computed = document.get("risk_flags")
            else:
                supplied_tables = candidate.get("tables")
                table_records = (
                    [
                        dict(item)
                        for item in supplied_tables
                        if isinstance(item, Mapping)
                    ]
                    if isinstance(supplied_tables, Sequence)
                    and not isinstance(supplied_tables, (str, bytes))
                    else None
                )
                computed = parse_md.detect_risk_flags(
                    markdown=markdown,
                    pages=self._page_records(candidate.get("pages")),
                    tables=table_records,
                )
            risk_flags = self._normalize_risk_flags(
                candidate.get("risk_flags"), computed
            )
            directory = self.run_dir / "prepared" / safe_id
            parsed_path = _write_text(directory / "parsed.md", markdown)
            risk_path = _write_json(directory / "risk_flags.json", risk_flags)
            metadata = {
                "paper_id": candidate["paper_id"],
                "safe_id": safe_id,
                "title": candidate.get("title"),
                "pmid": candidate.get("pmid"),
                "doi": candidate.get("doi"),
                "pmcid": candidate.get("pmcid"),
                "journal": candidate.get("journal"),
                "year": candidate.get("year") or candidate.get("publication_year"),
                "material_status": material_status,
                "source_path": candidate.get("source_path"),
                "markdown_path": candidate.get("markdown_path"),
                "source_sha256": candidate.get("source_sha256"),
                "parsed_markdown_path": str(parsed_path),
                "risk_flags_path": str(risk_path),
                "risk_flags": risk_flags,
                "images": images,
                "screening": candidate.get("screening"),
            }
            _write_json(directory / "prepared.json", metadata)
            entry = dict(metadata)
            entry["candidate"] = self._public_candidate(candidate)
            entry["parsed_markdown"] = markdown
            prepared.append(entry)
        self._prepared_papers = prepared
        _write_json(
            self.run_dir / "prepared.json",
            {
                "schema_version": 1,
                "count": len(prepared),
                "papers": [
                    {key: value for key, value in item.items() if key != "parsed_markdown"}
                    for item in prepared
                ],
            },
        )
        return prepared

    # -- T4 database helpers --------------------------------------------
    def _status_counts(self, db_path: Path) -> dict[str, int]:
        counts = {status: 0 for status in _STATUSES}
        counts["total"] = 0
        connection = db_compiler.connect(db_path, readonly=True)
        try:
            for row in connection.execute(
                "SELECT status, COUNT(*) AS count FROM paper_entity_records GROUP BY status"
            ):
                status = str(row["status"])
                counts[status] = int(row["count"] or 0)
                counts["total"] += int(row["count"] or 0)
        finally:
            connection.close()
        return counts

    def _paper_counts(self, db_path: Path, paper_id: str) -> dict[str, int]:
        counts = {status: 0 for status in _STATUSES}
        counts["total"] = 0
        connection = db_compiler.connect(db_path, readonly=True)
        try:
            for row in connection.execute(
                "SELECT status, COUNT(*) AS count FROM paper_entity_records "
                "WHERE paper_id = ? GROUP BY status",
                (paper_id,),
            ):
                status = str(row["status"])
                counts[status] = int(row["count"] or 0)
                counts["total"] += int(row["count"] or 0)
        finally:
            connection.close()
        return counts

    def _record_snapshot(self, db_path: Path, paper_id: str) -> dict[str, Any]:
        connection = db_compiler.connect(db_path, readonly=True)
        try:
            records = {
                str(row["record_id"]): (
                    str(row["status"]),
                    str(row["updated_at"]),
                    str(row["verdict_reason"] or ""),
                    row["s_rev"],
                    str(row["value_raw"] or ""),
                    str(row["payload_json"] or ""),
                )
                for row in connection.execute(
                    "SELECT record_id, status, updated_at, verdict_reason, s_rev, "
                    "value_raw, payload_json FROM paper_entity_records WHERE paper_id = ?",
                    (paper_id,),
                )
            }
            review_logs = {
                str(row["review_id"]): (
                    str(row["record_id"]),
                    str(row["verdict"]),
                    str(row["created_at"]),
                )
                for row in connection.execute(
                    "SELECT review_id, record_id, verdict, created_at FROM review_logs "
                    "WHERE paper_id = ?",
                    (paper_id,),
                )
            }
        finally:
            connection.close()
        return {"records": records, "review_logs": review_logs}

    def _record_status(self, db_path: Path, record_id: str) -> str | None:
        connection = db_compiler.connect(db_path, readonly=True)
        try:
            row = connection.execute(
                "SELECT status FROM paper_entity_records WHERE record_id = ?",
                (record_id,),
            ).fetchone()
        finally:
            connection.close()
        return str(row["status"]) if row is not None else None

    def _latest_review_reasons(self, db_path: Path, record_id: str) -> list[str]:
        connection = db_compiler.connect(db_path, readonly=True)
        try:
            row = connection.execute(
                "SELECT feedback_json FROM review_logs WHERE record_id = ? "
                "ORDER BY rowid DESC LIMIT 1",
                (record_id,),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return []
        try:
            payload = json.loads(row["feedback_json"] or "{}")
        except (TypeError, ValueError):
            return []
        reasons = payload.get("reasons") if isinstance(payload, Mapping) else []
        return [str(reason) for reason in reasons or [] if str(reason).strip()]

    @staticmethod
    def _record_fingerprint(record: Mapping[str, Any]) -> tuple[str, str, str]:
        core, _modifications = db_compiler.normalize_sequence_value(
            record.get("sequence")
            or record.get("sequence_raw")
            or record.get("sequence_normalized")
        )
        metric = db_compiler.normalize_text(
            record.get("metric_name")
            or record.get("metric_type")
            or record.get("metric")
            or ""
        )
        entity = db_compiler.normalize_text(
            record.get("entity_name_raw")
            or record.get("entity_name")
            or record.get("entity_name_normalized")
            or ""
        )
        return core, metric, entity

    def _match_pending_record(
        self,
        record: Mapping[str, Any],
        pending: Sequence[Mapping[str, Any]],
        db_path: Path,
    ) -> tuple[str | None, str | None]:
        """Return ``(record_id, supersedes_record_id)`` for one draft."""

        pending_by_id = {str(item["record_id"]): item for item in pending}
        explicit = str(record.get("record_id") or "").strip() or None
        if explicit and explicit in pending_by_id:
            return explicit, None
        fingerprint = self._record_fingerprint(record)
        if explicit:
            existing = self._record_status(db_path, explicit)
            if existing == "pending":
                return explicit, None
            if existing is None:
                supersedes = None
                for item in pending:
                    candidate_fingerprint = self._record_fingerprint(
                        item.get("record") or {}
                    )
                    if (
                        fingerprint[0]
                        and candidate_fingerprint[0] == fingerprint[0]
                        and candidate_fingerprint[1] == fingerprint[1]
                    ):
                        supersedes = str(item["record_id"])
                        break
                return explicit, supersedes
            # Never overwrite an already verified/rejected row through a draft.
            return None, None
        for item in pending:
            if self._record_fingerprint(item.get("record") or {}) == fingerprint:
                return str(item["record_id"]), None
        core = fingerprint[0]
        metric = fingerprint[1]
        if core and metric:
            for item in pending:
                item_fingerprint = self._record_fingerprint(item.get("record") or {})
                if item_fingerprint[0] == core and item_fingerprint[1] == metric:
                    return str(item["record_id"]), None
        if len(pending) == 1:
            return str(pending[0]["record_id"]), None
        return None, None

    @staticmethod
    def _record_identity_matches(
        record: Mapping[str, Any], paper: Mapping[str, Any]
    ) -> bool:
        checks = (
            ("paper_id", lambda value: str(value or "").strip()),
            ("pmid", db_compiler.normalize_pmid),
            ("doi", db_compiler.normalize_doi),
            ("pmcid", db_compiler.normalize_pmcid),
        )
        for key, normalize in checks:
            declared = normalize(record.get(key))
            expected = normalize(paper.get(key))
            if declared and expected and str(declared).casefold() != str(expected).casefold():
                return False
        return True

    @staticmethod
    def _paper_scoring_input(paper: Mapping[str, Any], markdown: str) -> str:
        return markdown

    def _pending_feedback(
        self,
        gateway: pepforge_db_mcp.DatabaseGateway,
        paper_id: str,
        extra_feedback: Mapping[str, Sequence[str]] | None = None,
    ) -> list[dict[str, Any]]:
        pending = gateway.read_pending_records(limit=100000, paper_id=paper_id)
        feedback: list[dict[str, Any]] = []
        extra = extra_feedback or {}
        for item in pending.get("records") or []:
            record_id = str(item["record_id"])
            reasons: list[str] = []
            for reason in [
                *(extra.get(record_id) or []),
                *(self._latest_review_reasons(gateway.db_path, record_id)),
                str(item.get("verdict_reason") or ""),
            ]:
                if reason.strip() and reason not in reasons:
                    reasons.append(reason)
            feedback.append(
                {
                    "record_id": record_id,
                    "reasons": reasons,
                    "scores": item.get("scores") or {},
                    "record": item.get("record") or {},
                }
            )
        return feedback

    def _select_vision_images(self, paper: Mapping[str, Any]) -> list[dict[str, Any]]:
        images = [
            dict(item)
            for item in paper.get("images") or []
            if isinstance(item, Mapping) and Path(str(item.get("path"))).is_file()
        ]
        mode = self.cfg.ablation.vision_mode
        if mode == "never":
            return []
        if mode == "always":
            return images
        risk_flags = paper.get("risk_flags") or {}
        if not risk_flags.get("requires_vision"):
            return []
        pages = {int(page) for page in risk_flags.get("vision_pages") or []}
        return [image for image in images if int(image.get("page", 0)) in pages]

    # -- T4 extraction/review loop --------------------------------------
    def _create_homes(self, slot: str) -> tuple[Path | None, Path | None]:
        if self.cfg.backend.kind == "pure_api":
            return None, None
        return create_isolated_agent_homes(
            self.run_dir / "agent_homes",
            slot,
            profile_dir=self.profile_dir,
        )

    def _extract_prompt(
        self,
        paper: Mapping[str, Any],
        contract: db_compiler.CompiledContract,
        markdown: str,
        pending_feedback: Sequence[Mapping[str, Any]],
        vision_images: Sequence[Mapping[str, Any]],
    ) -> str:
        mcp_active = bool(
            self.cfg.ablation.enable_mcp_gate and self.cfg.backend.kind != "pure_api"
        )
        task = (
            "Extract atomic, source-grounded peptide evidence records from THIS paper "
            "inside its isolated workspace. Use the frozen contract and parsed material. "
            "Do not invent values, conditions or citations. Return one JSON object with "
            "a 'records' array; each record must provide explicitly: paper_id, pmid, "
            "doi, entity_name_raw, sequence, metric_name, value_op, value_raw, "
            "metric_unit, quote_snippet (an exact contiguous quote from parsed.md) and "
            "components (a list like [{\"name\": \"<core_condition>\", "
            "\"value\": \"<val_or_not_reported>\"}])."
        )
        parts = [
            "Paper identity: %s" % json.dumps(
                {
                    "paper_id": paper.get("paper_id"),
                    "pmid": paper.get("pmid"),
                    "doi": paper.get("doi"),
                    "pmcid": paper.get("pmcid"),
                    "title": paper.get("title"),
                },
                sort_keys=True,
            ),
            "Frozen contract:\n%s" % json.dumps(
                contract.raw, indent=2, ensure_ascii=False, sort_keys=True, default=str
            ),
            "Parsed material (also staged read-only at parsed.md):\n%s" % markdown,
        ]
        if paper.get("risk_flags"):
            parts.append(
                "Risk flags:\n%s" % json.dumps(
                    paper["risk_flags"], indent=2, sort_keys=True, default=str
                )
            )
        if vision_images:
            parts.append(
                "Attached page images: %s"
                % ", ".join(
                    "page %s (%s)"
                    % (image.get("page"), Path(str(image.get("path"))).name)
                    for image in vision_images
                )
            )
        if mcp_active:
            parts.append(
                "MCP curation tool (required): call the mounted pepforge-curation tool "
                "write_pending_record(record=..., paper_text=..., paper=...) for every "
                "record, passing the existing record_id when revising a pending draft "
                "from round >= 2. Inspect the returned score and feedback and fix any "
                "c_seq / c_val / c_cite / c_comp deficits right away. Conclude with a "
                "single JSON object {\"records\": [...]} that mirrors the records you "
                "wrote."
            )
        else:
            parts.append(
                "No curation MCP tool is mounted in this run: return the records only "
                "as a single JSON object {\"records\": [...]}."
            )
        if pending_feedback:
            parts.append(
                "Previous pending records and reviewer feedback (revise the same record_id "
                "in place, or emit a corrected record; do not repeat rejected values):\n%s"
                % json.dumps(
                    list(pending_feedback),
                    indent=2,
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                )
            )
        else:
            parts.append("There are no previous pending records for this paper.")
        return self.build_prompt(ROLE_EXTRACT, task=task, context="\n\n".join(parts))

    def _review_prompt(
        self,
        paper: Mapping[str, Any],
        contract: db_compiler.CompiledContract,
        markdown: str,
        pending: Sequence[Mapping[str, Any]],
        round_number: int,
        max_rounds: int,
    ) -> str:
        mcp_active = bool(
            self.cfg.ablation.enable_mcp_gate and self.cfg.backend.kind != "pure_api"
        )
        task = (
            "Independently review every pending record in a fresh context. Check paper "
            "identity, sequence status, assay/value/unit, conditions, controls and the "
            "verbatim quote against the parsed material. Do not compute numeric rubric "
            "scores. Return one JSON object with a 'verdicts' array; each verdict needs "
            "record_id, verdict (verified or rejected) and notes."
        )
        parts = [
            "Paper identity: %s" % json.dumps(
                {
                    "paper_id": paper.get("paper_id"),
                    "pmid": paper.get("pmid"),
                    "doi": paper.get("doi"),
                    "pmcid": paper.get("pmcid"),
                    "title": paper.get("title"),
                },
                sort_keys=True,
            ),
            "Round %d/%d" % (round_number, max_rounds),
            "Frozen contract:\n%s" % json.dumps(
                contract.raw, indent=2, ensure_ascii=False, sort_keys=True, default=str
            ),
            "Pending records:\n%s" % json.dumps(
                list(pending), indent=2, ensure_ascii=False, sort_keys=True, default=str
            ),
            "Parsed material (also staged read-only at parsed.md):\n%s" % markdown,
        ]
        if mcp_active:
            parts.append(
                "MCP review tools (required): call read_pending_records to load every "
                "pending record, then submit_review_verdict(record_id=..., verdict=..., "
                'reviewer="agent_07", notes=..., round_number=%d, max_rounds=%d) for '
                "each pending record. Finally return "
                '{"verdicts": [{"record_id": ..., "verdict": ..., "notes": ...}]}.'
                % (round_number, max_rounds)
            )
        return self.build_prompt(ROLE_REVIEW, task=task, context="\n\n".join(parts))

    def _write_extractor_records(
        self,
        gateway: pepforge_db_mcp.DatabaseGateway,
        records: Sequence[Mapping[str, Any]],
        paper: Mapping[str, Any],
        markdown: str,
        pending: Sequence[Mapping[str, Any]],
        db_path: Path,
        round_number: int,
    ) -> list[dict[str, Any]]:
        written: list[dict[str, Any]] = []
        scoring_input = self._paper_scoring_input(paper, markdown)
        paper_metadata = {
            "paper_id": paper.get("paper_id"),
            "pmid": paper.get("pmid"),
            "doi": paper.get("doi"),
            "pmcid": paper.get("pmcid"),
            "title": paper.get("title"),
            "journal": paper.get("journal"),
            "year": paper.get("year"),
        }
        for raw in records:
            record = dict(raw)
            if not self._record_identity_matches(record, paper):
                self._extraction_failures += 1
                written.append(
                    {
                        "written": False,
                        "error": "record identity does not match the sandbox paper",
                        "record": _sanitize(record, self._secrets),
                    }
                )
                continue
            record.setdefault("paper_id", paper.get("paper_id"))
            record_id, supersedes = self._match_pending_record(record, pending, db_path)
            try:
                result = gateway.write_pending_record(
                    record,
                    scoring_input,
                    paper=paper_metadata,
                    reviewer="agent_06_round_%d" % round_number,
                    record_id=record_id,
                    supersedes_record_id=supersedes,
                )
            except Exception as error:
                self._extraction_failures += 1
                written.append(
                    {
                        "written": False,
                        "error": _redact(error, self._secrets),
                        "record": _sanitize(record, self._secrets),
                    }
                )
                continue
            written.append(result)
        return written

    def _run_t4(
        self,
        *,
        db_path: Path,
        contract_path: Path,
        contract: db_compiler.CompiledContract,
        papers: Sequence[Mapping[str, Any]],
        question: str,
    ) -> None:
        gateway = pepforge_db_mcp.DatabaseGateway(db_path, contract=contract_path)
        mcp_servers = self._mcp_servers(db_path, contract_path)
        effective_max_rounds = (
            self.cfg.ablation.review_max_rounds
            if self.cfg.ablation.enable_review_loop
            else 1
        )
        for paper in papers:
            paper_id = str(paper["paper_id"])
            safe_id = str(paper["safe_id"])
            markdown = str(paper.get("parsed_markdown") or "")
            risk_flags = paper.get("risk_flags") or {}
            vision_images = self._select_vision_images(paper)
            if self.cfg.ablation.per_paper_sandbox:
                page_prefix = "pages"
            else:
                page_prefix = "papers/%s/pages" % safe_id
            extra_readonly = {}
            for image in vision_images:
                source = Path(str(image["path"]))
                suffix = source.suffix or ".png"
                key = "%s/page_%04d%s" % (page_prefix, int(image["page"]), suffix)
                extra_readonly[key] = source
            session = SandboxSession(
                paper_id,
                per_paper_sandbox=self.cfg.ablation.per_paper_sandbox,
                work_root=self.run_dir / "sandboxes",
                contract=contract_path,
                parsed_markdown=markdown,
                risk_flags=risk_flags,
                extra_readonly_files=extra_readonly,
                reset=self.cfg.ablation.per_paper_sandbox,
            )
            pending_feedback = self._pending_feedback(gateway, paper_id)
            extraction_feedback: dict[str, list[str]] = {}
            rounds: list[dict[str, Any]] = []
            try:
                for round_number in range(1, effective_max_rounds + 1):
                    round_events: list[dict[str, Any]] = []
                    if self.cfg.ablation.per_paper_sandbox:
                        extract_slot = "extract_%s_r%d" % (safe_id, round_number)
                        review_slot = "review_%s_r%d" % (safe_id, round_number)
                    else:
                        extract_slot = "shared_batch"
                        review_slot = "shared_batch"
                    claude_dir, codex_home = self._create_homes(extract_slot)
                    snapshot_before = self._record_snapshot(db_path, paper_id)
                    extract_prompt = self._extract_prompt(
                        paper, contract, markdown, pending_feedback, vision_images
                    )
                    extract_result, extract_event = self._call_agent(
                        ROLE_EXTRACT,
                        "t4_extract",
                        extract_prompt,
                        workspace=session.workspace,
                        paper_id=paper_id,
                        round_number=round_number,
                        json_schema=None,
                        mcp_servers=mcp_servers,
                        claude_config_dir=claude_dir,
                        codex_home=codex_home,
                        metadata={
                            "pending_records": list(pending_feedback),
                            "vision_pages": [int(image["page"]) for image in vision_images],
                        },
                    )
                    round_events.append(extract_event)
                    snapshot_after = self._record_snapshot(db_path, paper_id)
                    direct_extraction = (
                        snapshot_before["records"] != snapshot_after["records"]
                    )
                    records = _records_from_payload(_result_payload(extract_result))
                    if not extract_result.success:
                        self._extraction_failures += 1
                    written_results: list[dict[str, Any]] = []
                    if not direct_extraction and records:
                        written_results = self._write_extractor_records(
                            gateway,
                            records,
                            paper,
                            markdown,
                            gateway.read_pending_records(
                                limit=100000, paper_id=paper_id
                            ).get("records")
                            or [],
                            db_path,
                            round_number,
                        )
                        for result in written_results:
                            if not isinstance(result, Mapping):
                                continue
                            record_id = str(result.get("record_id") or "")
                            feedback = result.get("feedback") or []
                            if record_id and isinstance(feedback, list):
                                extraction_feedback[record_id] = [
                                    str(reason) for reason in feedback if str(reason).strip()
                                ]
                    pending = gateway.read_pending_records(
                        limit=100000, paper_id=paper_id
                    ).get("records") or []

                    if pending and self.cfg.ablation.enable_review_loop:
                        review_claude, review_codex = self._create_homes(review_slot)
                        review_snapshot_before = self._record_snapshot(db_path, paper_id)
                        review_prompt = self._review_prompt(
                            paper,
                            contract,
                            markdown,
                            pending,
                            round_number,
                            effective_max_rounds,
                        )
                        review_result, review_event = self._call_agent(
                            ROLE_REVIEW,
                            "t4_review",
                            review_prompt,
                            workspace=session.workspace,
                            paper_id=paper_id,
                            round_number=round_number,
                            json_schema=_VERDICTS_JSON_SCHEMA,
                            mcp_servers=mcp_servers,
                            claude_config_dir=review_claude,
                            codex_home=review_codex,
                            metadata={"pending_records": list(pending)},
                        )
                        round_events.append(review_event)
                        review_snapshot_after = self._record_snapshot(db_path, paper_id)
                        new_review_logs = set(
                            review_snapshot_after["review_logs"]
                        ) - set(review_snapshot_before["review_logs"])
                        directly_reviewed = {
                            str(
                                review_snapshot_after["review_logs"][review_id][0]
                            )
                            for review_id in new_review_logs
                        }
                        handled = set(directly_reviewed)
                        verdicts = _verdicts_from_payload(
                            _result_payload(review_result)
                        )
                        verdict_map = {}
                        for verdict in verdicts:
                            record_id = str(verdict.get("record_id") or "").strip()
                            normalized = str(verdict.get("verdict") or "").strip().casefold()
                            if normalized in {
                                "verified",
                                "verify",
                                "accept",
                                "accepted",
                                "pass",
                                "passed",
                            }:
                                normalized = "verified"
                            elif normalized in {
                                "rejected",
                                "reject",
                                "fail",
                                "failed",
                            }:
                                normalized = "rejected"
                            if record_id and normalized in {"verified", "rejected"}:
                                verdict_map[record_id] = (
                                    normalized,
                                    str(verdict.get("notes") or ""),
                                )
                        pending_ids = {str(item["record_id"]) for item in pending}
                        for record_id, (verdict, notes) in verdict_map.items():
                            if record_id not in pending_ids or record_id in handled:
                                continue
                            gateway.submit_review_verdict(
                                record_id,
                                verdict,
                                "agent_07",
                                notes=notes,
                                paper_text=self._paper_scoring_input(paper, markdown),
                                round_number=round_number,
                                max_rounds=effective_max_rounds,
                            )
                            handled.add(record_id)
                        remaining = gateway.read_pending_records(
                            limit=100000, paper_id=paper_id
                        ).get("records") or []
                        for item in remaining:
                            record_id = str(item["record_id"])
                            if record_id in handled:
                                continue
                            gateway.submit_review_verdict(
                                record_id,
                                "verified",
                                "agent_07_auto_gate",
                                notes="orchestrator gate reconciliation",
                                paper_text=self._paper_scoring_input(paper, markdown),
                                round_number=round_number,
                                max_rounds=effective_max_rounds,
                            )
                            handled.add(record_id)
                    elif pending and not self.cfg.ablation.enable_review_loop:
                        for item in pending:
                            gateway.submit_review_verdict(
                                str(item["record_id"]),
                                "verified",
                                "deterministic_no_review_loop",
                                notes="ablation enable_review_loop=false single-pass gate",
                                paper_text=self._paper_scoring_input(paper, markdown),
                                round_number=1,
                                max_rounds=1,
                            )

                    counts = self._paper_counts(db_path, paper_id)
                    pending_feedback = self._pending_feedback(
                        gateway, paper_id, extraction_feedback
                    )
                    round_usage = self._round_usage(round_events)
                    round_summary = {
                        "event": "round_summary",
                        "timestamp": _utc_now(),
                        "stage": "t4_round",
                        "paper_id": paper_id,
                        "safe_id": safe_id,
                        "round": round_number,
                        "max_rounds": effective_max_rounds,
                        "vision_mode": self.cfg.ablation.vision_mode,
                        "vision_pages": [
                            int(image["page"]) for image in vision_images
                        ],
                        "vision_pages_attached": len(vision_images),
                        "pending_count": counts["pending"],
                        "verified_count": counts["verified"],
                        "rejected_count": counts["rejected"],
                        "pending": counts["pending"],
                        "verified": counts["verified"],
                        "rejected": counts["rejected"],
                        "total_records": counts["total"],
                        "records_written_this_round": len(
                            [
                                item
                                for item in written_results
                                if isinstance(item, Mapping)
                                and "record_id" in item
                                and item.get("written", True) is not False
                            ]
                        ),
                        "direct_extraction_write": direct_extraction,
                        **round_usage,
                        "usage": round_usage,
                    }
                    round_events.append(round_summary)
                    _write_jsonl(
                        self.run_dir
                        / "traces"
                        / safe_id
                        / ("round_%02d.jsonl" % round_number),
                        round_events,
                    )
                    _append_jsonl(
                        self.run_dir / "traces" / "pipeline.jsonl", round_summary
                    )
                    rounds.append(round_summary)
                    if counts["pending"] == 0:
                        break
            finally:
                session.close()
            final_counts = self._paper_counts(db_path, paper_id)
            if final_counts["total"] == 0:
                self._extraction_failures += 1
            self._paper_results.append(
                {
                    "paper_id": paper_id,
                    "safe_id": safe_id,
                    "material_status": paper.get("material_status"),
                    "rounds": rounds,
                    "pending_records": final_counts["pending"],
                    "verified_records": final_counts["verified"],
                    "rejected_records": final_counts["rejected"],
                    "total_records": final_counts["total"],
                }
            )

    @staticmethod
    def _round_usage(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        usage = {
            "turns": 0,
            "tool_calls": 0,
            "uncached_input_tokens": 0,
            "cached_input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "duration_sec": 0.0,
        }
        for event in events:
            if not isinstance(event, Mapping) or event.get("event") != "agent_call":
                continue
            usage["turns"] += int(event.get("turns") or 0)
            usage["tool_calls"] += int(event.get("tool_calls") or 0)
            usage["uncached_input_tokens"] += int(
                event.get("uncached_input_tokens") or 0
            )
            usage["cached_input_tokens"] += int(
                event.get("cached_input_tokens") or 0
            )
            usage["output_tokens"] += int(event.get("output_tokens") or 0)
            usage["cost_usd"] += float(event.get("cost_usd") or 0.0)
            usage["duration_sec"] += float(event.get("duration_sec") or 0.0)
        usage["cost_usd"] = round(usage["cost_usd"], 6)
        usage["duration_sec"] = round(usage["duration_sec"], 6)
        usage["total_tokens"] = (
            usage["uncached_input_tokens"]
            + usage["cached_input_tokens"]
            + usage["output_tokens"]
        )
        usage["input_tokens"] = (
            usage["uncached_input_tokens"] + usage["cached_input_tokens"]
        )
        return usage

    def _mcp_servers(
        self, db_path: Path, contract_path: Path
    ) -> dict[str, dict[str, Any]]:
        if (
            not self.cfg.ablation.enable_mcp_gate
            or self.cfg.backend.kind == "pure_api"
        ):
            return {}
        script = self.skill_root / "mcp" / "pepforge_db_mcp.py"
        if not script.is_file():
            script = DEFAULT_MCP_DIR / "pepforge_db_mcp.py"
        if not script.is_file():
            raise ValueError("Curation MCP server not found: %s" % script)
        return {
            MCP_SERVER_NAME: {
                "type": "stdio",
                "command": sys.executable or "python3",
                "args": [
                    str(script),
                    "--db",
                    str(db_path),
                    "--contract",
                    str(contract_path),
                ],
                "env": {
                    "PEPFORGE_DB_PATH": str(db_path),
                    "PEPFORGE_CONTRACT_PATH": str(contract_path),
                },
                "approved_tools": [
                    "write_pending_record",
                    "read_pending_records",
                    "submit_review_verdict",
                    "list_paper_summary",
                ],
            }
        }

    # -- T5 / T6 ---------------------------------------------------------
    def _package_knowledge(
        self, topic: str, db_path: Path, contract_path: Path
    ) -> dict[str, Any]:
        manifest = package_knowledge.package_knowledge(
            topic,
            db_path,
            contract_path,
            self.run_dir / "dist",
            force=True,
        )
        package_dir = Path(manifest["package_path"])
        manifest_path = package_dir / "manifest.json"
        snapshot = manifest.get("snapshot") or {}
        return {
            "path": str(package_dir),
            "package": manifest.get("package"),
            "topic": manifest.get("topic"),
            "database": (
                str(package_dir / str(manifest["database"]))
                if manifest.get("database")
                else None
            ),
            "sha256": snapshot.get("sha256"),
            "manifest_sha256": (
                _sha256_file(manifest_path) if manifest_path.is_file() else None
            ),
            "bytes": snapshot.get("bytes", 0),
            "files": len(manifest.get("files") or {}),
            "counts": dict(manifest.get("counts") or {}),
        }

    # -- public run ------------------------------------------------------
    def run(
        self,
        *,
        question: str | None = None,
        question_file: str | os.PathLike[str] | None = None,
        corpus: str | os.PathLike[str] | None = None,
        contract_path: str | os.PathLike[str] | None = None,
        topic: str | None = None,
        max_papers: int | None = None,
        auto_approve: bool = False,
        wrap_knowledge: bool = True,
    ) -> dict[str, Any]:
        """Execute T0-T6 and return a JSON-serializable run summary."""

        if max_papers is not None and int(max_papers) < 1:
            raise ValueError("max_papers must be a positive integer")
        if question_file is not None:
            try:
                question = _read_text(question_file).strip()
            except OSError as error:
                raise ValueError(
                    "Cannot read question file %s: %s" % (question_file, error)
                ) from error
        question = (question or "").strip()
        explicit_question = bool(question)
        if not question:
            question = "Curate peptide literature evidence for %s." % (
                self.cfg.experiment.name
            )
        self._question = question
        self._topic = topic or self.cfg.experiment.name

        try:
            self._initialise_run(question=question)
            resolved_contract = contract_path or self.cfg.ablation.external_contract_path
            path, compiled, stop = self._resolve_contract(
                question=question,
                contract_path=Path(resolved_contract) if resolved_contract else None,
                topic=topic,
                auto_approve=auto_approve,
            )
            if stop is not None:
                return stop
            if path is None or compiled is None:
                raise RuntimeError("Contract resolution produced no frozen contract")
            self._contract_path = path
            self._topic = str(
                topic
                or compiled.raw.get("topic")
                or compiled.raw.get("name")
                or compiled.raw.get("title")
                or self.cfg.experiment.name
            )
            if not explicit_question and compiled.raw.get("question"):
                self._question = str(compiled.raw["question"]).strip()
            self._update_meta(
                status="running",
                question=self._question,
                topic=self._topic,
                contract=str(path),
                contract_sha256=compiled.sha256,
                contract_version=compiled.version,
            )

            db_path = self.run_dir / "pepforge.sqlite"
            self._db_path = db_path
            db_compiler.compile_contract(path, db_path, force=True)

            candidates = self._acquire_candidates(
                question=self._question,
                corpus=Path(corpus) if corpus is not None else None,
                max_papers=int(max_papers) if max_papers is not None else None,
            )
            advanced = self._screen_candidates(candidates, self._question)
            selected = (
                advanced[: int(max_papers)] if max_papers is not None else advanced
            )
            prepared = self._prepare_papers(selected)
            self._update_meta(
                counts={
                    "candidates": len(candidates),
                    "screened_in": len(advanced),
                    "selected_papers": len(selected),
                    "parsed_papers": len(
                        [
                            paper
                            for paper in prepared
                            if paper.get("parsed_markdown")
                        ]
                    ),
                }
            )

            self._run_t4(
                db_path=db_path,
                contract_path=path,
                contract=compiled,
                papers=prepared,
                question=self._question,
            )
            export_report = db_compiler.export_run_outputs(
                db_path, self.run_dir / "exports", include_rejected=True
            )
            status_counts = self._status_counts(db_path)
            counts = {
                "candidates": len(candidates),
                "screened_in": len(advanced),
                "selected_papers": len(selected),
                "parsed_papers": len(
                    [paper for paper in prepared if paper.get("parsed_markdown")]
                ),
                "excluded_candidates": sum(
                    1 for item in self._screen_decisions if item.get("decision") == "exclude"
                ),
                "verified_records": status_counts["verified"],
                "rejected_records": status_counts["rejected"],
                "pending_records": status_counts["pending"],
                "total_records": status_counts["total"],
                "extraction_failures": self._extraction_failures,
                "failed_papers": sum(
                    1 for paper in self._paper_results if paper["total_records"] == 0
                ),
            }
            usage = self._usage_summary()
            metadata = {
                "status": "completed",
                "completed_at": _utc_now(),
                "topic": self._topic,
                "question": self._question,
                "contract": str(path),
                "contract_sha256": compiled.sha256,
                "contract_version": compiled.version,
                "database": str(db_path),
                "exports": export_report.get("files") or {},
                "export_counts": export_report.get("counts") or {},
                "counts": counts,
                "usage": usage,
                "total_tokens": usage.get("total_tokens", 0),
                "total_cost_usd": usage.get("cost_usd", 0.0),
                "paper_results": self._paper_results,
            }
            self._update_meta(**metadata)

            knowledge_package: dict[str, Any] | None = None
            if wrap_knowledge and counts["verified_records"] > 0:
                knowledge_package = self._package_knowledge(
                    self._topic, db_path, path
                )
                self._update_meta(
                    knowledge_package=knowledge_package,
                    knowledge_package_path=knowledge_package["path"],
                    knowledge_package_sha256=knowledge_package["sha256"],
                )

            summary = {
                "status": "completed",
                "run_dir": str(self.run_dir),
                "run_meta": str(self._meta_path),
                "resolved_config": str(self.run_dir / "resolved_config.json"),
                "contract": str(path),
                "contract_sha256": compiled.sha256,
                "database": str(db_path),
                "exports": export_report.get("files") or {},
                "counts": counts,
                "usage": usage,
                "total_tokens": usage.get("total_tokens", 0),
                "total_cost_usd": usage.get("cost_usd", 0.0),
                "knowledge_package": knowledge_package,
                "knowledge_package_path": (
                    knowledge_package["path"] if knowledge_package else None
                ),
                "knowledge_package_sha256": (
                    knowledge_package["sha256"] if knowledge_package else None
                ),
                "paper_results": self._paper_results,
            }
            return summary
        except Exception as error:
            self._update_meta(
                status="failed",
                failed_at=_utc_now(),
                error="%s: %s" % (type(error).__name__, _redact(error, self._secrets)),
                usage=self._usage_summary(),
            )
            raise


# ---------------------------------------------------------------------------
# Convenience entry point and CLI
# ---------------------------------------------------------------------------


def run_pipeline(
    cfg: PepForgeConfig,
    *,
    question: str | None = None,
    question_file: str | os.PathLike[str] | None = None,
    corpus: str | os.PathLike[str] | None = None,
    contract_path: str | os.PathLike[str] | None = None,
    topic: str | None = None,
    max_papers: int | None = None,
    run_dir: Path | None = None,
    backend: AgentBackend | None = None,
    cache_dir: Path | None = None,
    profile_dir: Path | None = None,
    skill_root: Path | None = None,
    approval_callback: Callable[[dict[str, Any]], bool] | None = None,
    auto_approve: bool = False,
    wrap_knowledge: bool = True,
) -> dict[str, Any]:
    """Run one experiment with an owned backend and guaranteed cleanup."""

    with Orchestrator(
        cfg,
        run_dir=run_dir,
        backend=backend,
        cache_dir=cache_dir,
        profile_dir=profile_dir,
        skill_root=skill_root,
        approval_callback=approval_callback,
    ) as orchestrator:
        return orchestrator.run(
            question=question,
            question_file=question_file,
            corpus=corpus,
            contract_path=contract_path,
            topic=topic,
            max_papers=max_papers,
            auto_approve=auto_approve,
            wrap_knowledge=wrap_knowledge,
        )


def _write_dry_run_meta(
    cfg: PepForgeConfig,
    run_dir: Path,
    config_path: Path | None,
) -> Path:
    output_path = run_dir / "run_meta.json"
    metadata = {
        "run_id": uuid.uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": cfg.experiment.name,
        "seed": cfg.experiment.seed,
        "status": "validated",
        "dry_run": True,
        "config_path": str(config_path.resolve()) if config_path is not None else None,
        "python_version": platform.python_version(),
        "command": [sys.executable, *sys.argv],
    }
    _write_json(output_path, metadata)
    return output_path


def _write_run_meta(
    cfg: PepForgeConfig,
    run_dir: Path,
    config_path: Path | None,
    dry_run: bool = True,
) -> Path:
    """Step 1-compatible metadata writer used by dry-run callers/tests."""

    output_path = _write_dry_run_meta(cfg, run_dir, config_path)
    if not dry_run:
        metadata = _read_text(output_path)
        payload = json.loads(metadata)
        payload["dry_run"] = False
        _write_json(output_path, payload)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate or execute a PepForge T0-T6 experiment."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional preset YAML merged over configs/base.yaml.",
    )
    parser.add_argument(
        "--override",
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="A.B=VALUE",
        help="Dotted config override; may be repeated (YAML value syntax).",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Output directory (default: runs/<experiment>/<unique-run>).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and materialize metadata without launching an agent backend.",
    )
    parser.add_argument(
        "--question",
        "--brief",
        dest="question",
        default=None,
        help="Research prompt for a live run.",
    )
    parser.add_argument(
        "--question-file",
        type=Path,
        default=None,
        help="File containing the research prompt for a live run.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="Frozen paper manifest (.json/.jsonl); bypasses live search.",
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=None,
        help="Explicit contract JSON path (overrides ablation.external_contract_path).",
    )
    parser.add_argument(
        "--topic",
        default=None,
        help="Optional dataset/package topic slug.",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="Optional cap on processed candidate papers.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("cache"),
        help="Shared paper/parse cache root (default: cache).",
    )
    parser.add_argument(
        "--profile-dir",
        type=Path,
        default=None,
        help="Template profile root (default: docker/profiles/<profile> or /templates/profile).",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Auto-approve Gate G1 for automated benchmark runs.",
    )
    wrap = parser.add_mutually_exclusive_group()
    wrap.add_argument(
        "--wrap-knowledge",
        dest="wrap_knowledge",
        action="store_true",
        help="Build the T6 knowledge package when verified records exist (default).",
    )
    wrap.add_argument(
        "--skip-t6",
        dest="wrap_knowledge",
        action="store_false",
        help="Skip the optional T6 knowledge package.",
    )
    parser.set_defaults(wrap_knowledge=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        cfg = load_config(preset_path=args.config, overrides=args.overrides)
    except (OSError, ValueError) as error:
        parser.error(str(error))
        return 2  # pragma: no cover - argparse exits

    run_dir = _run_directory(cfg, args.run_dir)
    if args.dry_run:
        try:
            config_output = dump_resolved_config(cfg, run_dir)
            meta_output = _write_dry_run_meta(cfg, run_dir, args.config)
        except (OSError, ValueError) as error:
            parser.error(str(error))
            return 2  # pragma: no cover - argparse exits
        print(f"Validated configuration: {cfg.experiment.name}")
        print(f"Resolved config: {config_output}")
        print(f"Run metadata: {meta_output}")
        return 0

    if args.max_papers is not None and args.max_papers < 1:
        parser.error("--max-papers must be a positive integer")
    question = args.question
    if args.question_file is not None:
        try:
            question = _read_text(args.question_file).strip()
        except OSError as error:
            parser.error(str(error))
    if not question and args.corpus is None and args.contract is None:
        parser.error(
            "live execution requires --question/--brief, --question-file, --corpus or --contract"
        )

    try:
        with Orchestrator(
            cfg,
            run_dir=run_dir,
            cache_dir=args.cache_dir or Path("cache"),
            profile_dir=args.profile_dir,
        ) as orchestrator:
            summary = orchestrator.run(
                question=question,
                corpus=args.corpus,
                contract_path=args.contract,
                topic=args.topic,
                max_papers=args.max_papers,
                auto_approve=args.auto_approve,
                wrap_knowledge=args.wrap_knowledge,
            )
    except (OSError, ValueError, RuntimeError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


__all__ = [
    "Orchestrator",
    "build_backend",
    "build_parser",
    "main",
    "prepare_contract_draft",
    "run_pipeline",
]


if __name__ == "__main__":
    raise SystemExit(main())
