#!/usr/bin/env python3
"""Compile a frozen PepForge ``contract.json`` into SQLite and score records.

The compiler is pure standard library (``rapidfuzz`` is used when installed and
falls back to ``difflib``), so the full rubric runs on a bare host Python.

Contract shape
--------------
The loader is deliberately tolerant.  The canonical shape is::

    {
      "contract_version": "1.0.0",
      "topic": "microbial_peptide_amps",
      "thresholds": {"min_s_rev": 0.90, "min_c_comp": 0.50,
                     "quote_match_threshold": 0.90},
      "metrics": [
        {"name": "mic", "canonical_unit": "uM",
         "allowed_ops": ["=", "<", "<=", ">", ">=", "range"],
         "units": [{"symbol": "uM", "canonical": true},
                   {"symbol": "mg/L", "factor": 0.5}]}
      ],
      "core_conditions": ["target_strain", "medium"],
      "sequence": {"syntax_regex": "^[ACDEFGHIKLMNPQRSTVWYBXZUO]+$",
                   "min_length": 2, "max_length": 200,
                   "allowed_modifications": ["amidation", "acetylation"]}
    }

Accepted aliases, because models and humans write contracts differently:
``metrics``/``activity_metrics``/``measurements``/``metric_definitions``,
``core_conditions``/``core_condition_fields``/``condition_fields``/
``required_conditions``, ``thresholds``/``review``/``rubric.thresholds``,
``sequence``/``entity``.  A unit ``factor`` multiplies a value into the
canonical unit: ``value_canonical = value * factor``.

Rubric
------
``s_rev = 0.35*c_seq + 0.30*c_val + 0.20*c_cite + 0.15*c_comp``

* ``c_seq``: residue syntax plus quote/paper grounding (1.0 quote, 0.5 paper
  only, 0.0 invalid or absent).
* ``c_val``: allowed ``value_op``, parseable number/range, canonical unit match
  (convertible non-canonical unit -> 0.5), and value co-occurrence in the
  quote/paper text.
* ``c_cite``: ``k/3`` over sandbox paper identity, quote similarity (>= 0.90,
  ``rapidfuzz`` with a ``difflib`` fallback) and entity+value token presence.
* ``c_comp``: fraction of contract core-condition fields filled or explicitly
  ``not_reported``.

A record is ``verified`` only when ``s_rev >= min_s_rev`` (default 0.90),
``c_seq == 1.0``, ``c_val == 1.0`` and ``c_comp >= min_c_comp`` (default 0.50).

Paths come from ``--contract`` / ``--db`` or ``PEPFORGE_CONTRACT_PATH`` /
``PEPFORGE_DB_PATH``; this module never imports ``runner/``.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import io
import json
import os
import re
import sqlite3
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import quote as urlquote

try:  # optional fast similarity backend
    from rapidfuzz import fuzz as _fuzz
except Exception:  # pragma: no cover - exercised on the bare host Python
    _fuzz = None

RUBRIC_VERSION = "pepforge-s-rev-v1"
RUBRIC_WEIGHTS = {"c_seq": 0.35, "c_val": 0.30, "c_cite": 0.20, "c_comp": 0.15}
DEFAULT_MIN_S_REV = 0.90
DEFAULT_MIN_C_COMP = 0.50
DEFAULT_QUOTE_THRESHOLD = 0.90

VERDICT_VERIFIED = "verified"
VERDICT_REJECTED = "rejected"
STATUS_PENDING = "pending"
STATUS_VERIFIED = "verified"
STATUS_REJECTED = "rejected"
STATUSES = (STATUS_PENDING, STATUS_VERIFIED, STATUS_REJECTED)

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWYBXZUO"
DEFAULT_SEQUENCE_PATTERN = r"^[%s]+$" % AA_ALPHABET
DEFAULT_SEQUENCE_MIN = 2
DEFAULT_SEQUENCE_MAX = 200

#: Context fields from ``references/sql_contract.md`` used when a frozen contract
#: lists ``record_fields`` but does not declare an explicit ``core_conditions`` set.
DEFAULT_CORE_CONDITIONS = (
    "target_material_class",
    "target_substrate",
    "additive_system_type",
    "delivery_mode",
    "peptide_concentration",
    "condition_ph",
    "condition_temperature_c",
    "condition_buffer_or_medium",
    "control_type",
)

NOT_REPORTED_TOKENS = frozenset(
    {"not_reported", "not reported", "not-reported", "nr", "not measured", "not determined"}
)
EMPTY_VALUE_TOKENS = frozenset(
    {"", "unknown", "unclear", "n/a", "na", "null", "-", "--", "?",
     "tbd", "not available", "not applicable"}
)
MODIFICATION_ALIASES = {
    "ac": "acetylation",
    "acetyl": "acetylation",
    "acetylation": "acetylation",
    "nh2": "amidation",
    "amide": "amidation",
    "amidation": "amidation",
    "oh": "c_terminal_acid",
    "c_terminal_acid": "c_terminal_acid",
    "h": "free_amine",
    "free_amine": "free_amine",
    "d": "d_amino_acid",
    "d_amino_acid": "d_amino_acid",
}
STOPWORD_TOKENS = frozenset(
    {"the", "and", "with", "from", "that", "this", "for", "was", "were", "are", "has",
     "have", "had", "not", "but", "its", "their", "which", "into", "than", "also",
     "using", "used", "synthetic", "peptide", "peptides", "analog", "analogue"}
)

_OP_ALIASES = {
    "==": "=", "eq": "=", "=": "=", "approx": "=", "~": "range", "≈": "range",
    "<": "<", "lt": "<", "<=": "<=", "=<": "<=", "≤": "<=", "le": "<=",
    ">": ">", "gt": ">", ">=": ">=", "=>": ">=", "≥": ">=", "ge": ">=",
    "range": "range", "between": "range", "to": "range", "±": "range",
}
_ALLOWED_OPS = ("=", "<", "<=", ">", ">=", "range")
_RANGE_SEPARATOR = r"(?:-|–|—|\bto\b|\buntil\b|±|~)"
_NUMBER_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_RANGE_RE = re.compile(
    r"(%s)\s*%s\s*(%s)" % (_NUMBER_PATTERN, _RANGE_SEPARATOR, _NUMBER_PATTERN),
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(_NUMBER_PATTERN)
_UNIT_TAIL_RE = re.compile(
    r"%s(?:\s*%s\s*%s)?\s*([A-Za-z\u00b5\u03bc%%][A-Za-z0-9\u00b5\u03bc%%/*^.\-]*)?\s*$"
    % (_NUMBER_PATTERN, _RANGE_SEPARATOR, _NUMBER_PATTERN)
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def canonical_json(value: Any) -> str:
    """Stable JSON used for identifiers and contract hashes."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def write_json(path: str | os.PathLike[str], value: Any) -> Path:
    """Atomically write deterministic JSON (LF endings, trailing newline)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, target)
    return target


def load_json(path: str | os.PathLike[str]) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _as_float(value: Any, default: float | None = None) -> float | None:
    if isinstance(value, bool) or value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number or number in (float("inf"), float("-inf")):
        return default
    return number


def _as_int(value: Any, default: int | None = None) -> int | None:
    number = _as_float(value)
    if number is None:
        return default
    return int(number)


def _first(value: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in value and value[key] not in (None, ""):
            return value[key]
    return default


def _first_number(value: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        number = _as_float(value.get(key))
        if number is not None:
            return number
    return None


def normalize_text(value: Any) -> str:
    """Case-fold, strip markup and collapse whitespace for grounding checks."""
    text = "" if value is None else str(value)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"<[^>]{1,400}>", " ", text)
    text = text.replace("\u00ad", "").replace("\u200b", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def normalize_doi(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    text = re.sub(r"(?i)^(?:https?://)?(?:dx\.)?doi\.org/", "", text)
    text = re.sub(r"(?i)^doi:\s*", "", text)
    text = text.strip().strip(".,;").lower()
    return text or None


def normalize_pmid(value: Any) -> str | None:
    if value in (None, ""):
        return None
    text = re.sub(r"(?i)^pmid:\s*", "", str(value).strip())
    match = re.fullmatch(r"(\d{1,12})", text)
    return match.group(1) if match else None


def normalize_pmcid(value: Any) -> str | None:
    if value in (None, ""):
        return None
    text = str(value).strip().upper()
    if not text.startswith("PMC"):
        text = "PMC" + text
    return text if re.fullmatch(r"PMC\d+", text) else None


def unit_key(value: Any) -> str:
    """Normalize a unit for comparison while keeping molar-case semantics."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).strip()
    text = text.replace("\u03bc", "u").replace("\u00b5", "u")
    text = text.replace("\u00b7", "").replace("\u22c5", "").replace("*", "")
    text = re.sub(r"\s+", "", text)
    text = text.rstrip(".")
    text = re.sub(r"(?i)^per(?=[a-z])", "/", text)
    return text


def _metric_key(value: Any) -> str:
    text = unicodedata.normalize("NFKC", "" if value is None else str(value)).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text


def _normalize_op(value: Any) -> str | None:
    if value is None:
        return None
    text = unicodedata.normalize("NFKC", str(value)).strip().lower()
    text = text.replace(" ", "")
    return _OP_ALIASES.get(text)


def _record_id(record: Mapping[str, Any]) -> str:
    return "rec_" + sha256_json(record)[:24]


def _paper_id_for(record: Mapping[str, Any], paper: Mapping[str, Any] | None = None) -> str:
    merged: dict[str, Any] = dict(record)
    if paper:
        for key, value in paper.items():
            if value not in (None, ""):
                merged.setdefault(key, value)
    pmid = normalize_pmid(_first(merged, "pmid", "PubMed_ID", "pubmed_id"))
    doi = normalize_doi(_first(merged, "doi", "DOI"))
    pmcid = normalize_pmcid(_first(merged, "pmcid", "PMCID", "pmc_id"))
    explicit = _first(merged, "paper_id", "paperId", "sandbox_paper_id")
    if explicit:
        return str(explicit)
    if pmid:
        return "pmid:%s" % pmid
    if doi:
        return "doi:%s" % doi
    if pmcid:
        return "pmcid:%s" % pmcid
    raise ValueError("record needs paper_id, pmid, doi or pmcid to be stored")


# ---------------------------------------------------------------------------
# Contract model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnitSpec:
    symbol: str
    key: str
    factor: float
    canonical: bool


@dataclass(frozen=True)
class MetricSpec:
    name: str
    canonical_unit: str | None
    allowed_ops: tuple[str, ...]
    units: tuple[UnitSpec, ...]
    allow_unitless: bool = False
    aliases: tuple[str, ...] = ()

    def lookup_unit(self, unit: Any) -> UnitSpec | None:
        key = unit_key(unit)
        if not key:
            return None
        for spec in self.units:
            if spec.key == key:
                return spec
        folded = key.casefold()
        for spec in self.units:
            if spec.key.casefold() == folded:
                return spec
        return None


@dataclass(frozen=True)
class ConditionSpec:
    name: str
    label: str
    required: bool = True

    @property
    def keys(self) -> tuple[str, ...]:
        return (_metric_key(self.name), _metric_key(self.label))


@dataclass(frozen=True)
class CompiledContract:
    raw: Mapping[str, Any]
    sha256: str
    version: str
    topic: str
    min_s_rev: float
    min_c_comp: float
    quote_threshold: float
    weights: Mapping[str, float]
    metrics: Mapping[str, MetricSpec]
    metric_aliases: Mapping[str, str]
    core_conditions: tuple[ConditionSpec, ...]
    sequence_pattern: str
    sequence_min: int
    sequence_max: int
    allowed_modifications: tuple[str, ...]
    unit_factors: Mapping[str, float]
    canonical_units: Mapping[str, str]

    def metric(self, name: Any) -> MetricSpec | None:
        key = _metric_key(name)
        if key in self.metrics:
            return self.metrics[key]
        alias = self.metric_aliases.get(key)
        return self.metrics.get(alias) if alias else None

    def as_meta(self) -> dict[str, Any]:
        return {
            "contract_sha256": self.sha256,
            "contract_version": self.version,
            "topic": self.topic,
            "rubric_version": RUBRIC_VERSION,
            "thresholds": thresholds_dict(self),
            "weights": dict(self.weights),
            "metrics": {name: spec.canonical_unit for name, spec in self.metrics.items()},
            "core_conditions": [spec.name for spec in self.core_conditions],
        }


def thresholds_dict(contract: CompiledContract) -> dict[str, float]:
    return {
        "min_s_rev": contract.min_s_rev,
        "min_c_comp": contract.min_c_comp,
        "quote_match_threshold": contract.quote_threshold,
    }


def _threshold_section(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("thresholds", "review_thresholds", "gate_thresholds"):
        value = raw.get(key)
        if isinstance(value, Mapping):
            return value
    for key in ("rubric", "review", "gates"):
        value = raw.get(key)
        if isinstance(value, Mapping) and isinstance(value.get("thresholds"), Mapping):
            return value["thresholds"]
    return {}


def _build_metric_specs(raw: Mapping[str, Any]) -> tuple[dict[str, MetricSpec], dict[str, str]]:
    source = _first(raw, "metrics", "activity_metrics", "measurements", "metric_definitions", default={})
    entries: list[dict[str, Any]] = []
    if isinstance(source, Mapping):
        for name, spec in source.items():
            if isinstance(spec, Mapping):
                entries.append({"name": name, **spec})
            else:
                entries.append({"name": name, "canonical_unit": spec})
    elif isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        for spec in source:
            if isinstance(spec, Mapping):
                entries.append(dict(spec))
            elif isinstance(spec, str):
                entries.append({"name": spec})

    metrics: dict[str, MetricSpec] = {}
    aliases: dict[str, str] = {}
    for entry in entries:
        name = _first(entry, "name", "id", "metric", "field", "label")
        if not name:
            continue
        metric_id = _metric_key(name)
        if metric_id in metrics:
            continue
        canonical = _first(entry, "canonical_unit", "metric_unit", "unit", "canonical")
        canonical = str(canonical).strip() if canonical else None
        raw_ops = _first(entry, "allowed_ops", "value_ops", "ops", default=list(_ALLOWED_OPS))
        if isinstance(raw_ops, str):
            raw_ops = [raw_ops]
        ops: list[str] = []
        for item in raw_ops or []:
            op = _normalize_op(item)
            if op and op not in ops:
                ops.append(op)
        if not ops:
            ops = list(_ALLOWED_OPS)
        unit_source = _first(
            entry, "units", "unit_conversions", "conversions", "unit_factors", default={}
        )
        unit_entries: list[dict[str, Any]] = []
        if isinstance(unit_source, Mapping):
            for symbol, value in unit_source.items():
                if isinstance(value, Mapping):
                    unit_entries.append({"symbol": symbol, **value})
                else:
                    unit_entries.append({"symbol": symbol, "factor": value})
        elif isinstance(unit_source, Sequence) and not isinstance(unit_source, (str, bytes)):
            for value in unit_source:
                if isinstance(value, str):
                    unit_entries.append({"symbol": value})
                elif isinstance(value, Mapping):
                    unit_entries.append(dict(value))
        units: list[UnitSpec] = []
        seen_keys: set[str] = set()
        for unit in unit_entries:
            symbol = _first(unit, "symbol", "unit", "name", "code")
            if not symbol:
                continue
            symbol = str(symbol).strip()
            unit_id = unit_key(symbol)
            if not unit_id or unit_id in seen_keys:
                continue
            seen_keys.add(unit_id)
            factor = _as_float(
                unit.get("factor", unit.get("multiplier", unit.get("to_canonical_factor", 1.0))),
                1.0,
            ) or 1.0
            canonical_flag = bool(unit.get("canonical", unit.get("is_canonical", False))) or (
                bool(canonical) and unit_id == unit_key(canonical)
            )
            units.append(UnitSpec(symbol=symbol, key=unit_id, factor=factor, canonical=canonical_flag))
        if canonical and unit_key(canonical) not in seen_keys:
            units.insert(0, UnitSpec(canonical, unit_key(canonical), 1.0, True))
        alias_values = _first(entry, "aliases", "synonyms", "alt_names", default=[])
        if isinstance(alias_values, str):
            alias_values = [alias_values]
        alias_tuple = tuple(str(item).strip() for item in alias_values or [] if str(item).strip())
        metrics[metric_id] = MetricSpec(
            name=str(name),
            canonical_unit=canonical,
            allowed_ops=tuple(ops),
            units=tuple(units),
            allow_unitless=bool(entry.get("allow_unitless", False)),
            aliases=alias_tuple,
        )
        for alias in alias_tuple:
            alias_key = _metric_key(alias)
            if alias_key and alias_key not in metrics:
                aliases[alias_key] = metric_id
    return metrics, aliases


def _build_conditions(raw: Mapping[str, Any]) -> tuple[ConditionSpec, ...]:
    source = _first(
        raw,
        "core_conditions",
        "core_condition_fields",
        "condition_fields",
        "required_conditions",
        "context_fields",
        "comp_fields",
        "c_comp_fields",
        "conditions",
        default=[],
    )
    entries: list[dict[str, Any]] = []
    if isinstance(source, Mapping):
        for name, spec in source.items():
            if isinstance(spec, Mapping):
                entries.append({"name": name, **spec})
            else:
                entries.append({"name": name})
    elif isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        for spec in source:
            if isinstance(spec, str):
                entries.append({"name": spec})
            elif isinstance(spec, Mapping):
                entries.append(dict(spec))
    if not entries:
        # A contract that lists record fields but omits the explicit context set
        # still declares contextual completeness through those fields.
        listed = _first(raw, "record_fields", "selected_fields", "fields", default=[])
        if isinstance(listed, Sequence) and not isinstance(listed, (str, bytes)):
            listed_keys = set()
            for item in listed:
                if isinstance(item, str):
                    listed_keys.add(_metric_key(item))
                elif isinstance(item, Mapping):
                    listed_keys.add(_metric_key(_first(item, "name", "field", "id", default="")))
            for name in DEFAULT_CORE_CONDITIONS:
                if _metric_key(name) in listed_keys:
                    entries.append({"name": name})
    conditions: list[ConditionSpec] = []
    seen: set[str] = set()
    for entry in entries:
        name = _first(entry, "name", "field", "id", "condition", "label")
        if not name:
            continue
        key = _metric_key(name)
        if not key or key in seen:
            continue
        seen.add(key)
        label = str(_first(entry, "label", default=name) or name)
        conditions.append(ConditionSpec(name=str(name), label=label, required=bool(entry.get("required", True))))
    return tuple(conditions)


def _build_units(raw: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, str]]:
    factors: dict[str, float] = {}
    canonical: dict[str, str] = {}
    source = _first(raw, "units", "unit_system", "unit_table", default={})
    if isinstance(source, Mapping):
        for symbol, value in source.items():
            key = unit_key(symbol)
            if not key:
                continue
            if isinstance(value, Mapping):
                factor = _as_float(value.get("factor", value.get("multiplier")), 1.0) or 1.0
                target = value.get("canonical_unit") or value.get("base")
                if target:
                    canonical[key] = str(target)
                    if unit_key(symbol) == unit_key(target):
                        factors[key] = 1.0
                    else:
                        factors[key] = factor
                else:
                    factors[key] = factor
            else:
                factors[key] = _as_float(value, 1.0) or 1.0
    for key, target in (_first(raw, "canonical_units", "base_units", default={}) or {}).items():
        canonical[unit_key(key)] = str(target)
    return factors, canonical


def normalize_contract(contract: CompiledContract | Mapping[str, Any] | str | os.PathLike[str]) -> CompiledContract:
    """Normalize (and hash) a contract dict or JSON file path."""
    if isinstance(contract, CompiledContract):
        return contract
    if isinstance(contract, (str, os.PathLike)):
        contract = load_json(contract)
    if not isinstance(contract, Mapping):
        raise TypeError("contract must be a mapping or a JSON file path")
    raw = dict(contract)
    thresholds = _threshold_section(raw)
    min_s_rev = _as_float(
        _first(thresholds, "min_s_rev", "min_srev", "minimum_s_rev", default=raw.get("min_s_rev")),
        DEFAULT_MIN_S_REV,
    )
    min_c_comp = _as_float(
        _first(thresholds, "min_c_comp", "min_comp", "minimum_c_comp", default=raw.get("min_c_comp")),
        DEFAULT_MIN_C_COMP,
    )
    quote_threshold = _as_float(
        _first(
            thresholds,
            "quote_match_threshold",
            "quote_similarity_threshold",
            "min_quote_match",
            default=raw.get("quote_match_threshold"),
        ),
        DEFAULT_QUOTE_THRESHOLD,
    )
    metrics, aliases = _build_metric_specs(raw)
    sequence = _first(raw, "sequence", "entity", "sequence_rules", default={})
    if not isinstance(sequence, Mapping):
        sequence = {}
    pattern = _first(sequence, "syntax_regex", "pattern", "regex", default=None) or _first(
        raw, "sequence_syntax_regex", "sequence_pattern", default=DEFAULT_SEQUENCE_PATTERN
    )
    pattern = str(pattern)
    try:
        re.compile(pattern)
    except re.error as error:  # fail closed on a broken frozen contract
        raise ValueError("contract sequence syntax_regex is invalid: %s" % error) from error
    modifications = _first(
        sequence, "allowed_modifications", "modifications", default=raw.get("allowed_modifications", [])
    )
    if isinstance(modifications, str):
        modifications = [modifications]
    factors, canonical_units = _build_units(raw)
    weights = dict(RUBRIC_WEIGHTS)
    raw_weights = _first(raw, "weights", "rubric_weights", default=None)
    if isinstance(raw_weights, Mapping):
        weights.update({key: float(value) for key, value in raw_weights.items() if key in weights})
    return CompiledContract(
        raw=raw,
        sha256=sha256_json(raw),
        version=str(_first(raw, "contract_version", "version", default="0.0.0")),
        topic=str(_first(raw, "topic", "name", "title", default="peptide_curation")),
        min_s_rev=float(min_s_rev if min_s_rev is not None else DEFAULT_MIN_S_REV),
        min_c_comp=float(min_c_comp if min_c_comp is not None else DEFAULT_MIN_C_COMP),
        quote_threshold=float(
            quote_threshold if quote_threshold is not None else DEFAULT_QUOTE_THRESHOLD
        ),
        weights=weights,
        metrics=metrics,
        metric_aliases=aliases,
        core_conditions=_build_conditions(raw),
        sequence_pattern=pattern,
        sequence_min=_as_int(_first(sequence, "min_length", "min_len", default=None), DEFAULT_SEQUENCE_MIN)
        or DEFAULT_SEQUENCE_MIN,
        sequence_max=_as_int(_first(sequence, "max_length", "max_len", default=None), DEFAULT_SEQUENCE_MAX)
        or DEFAULT_SEQUENCE_MAX,
        allowed_modifications=tuple(
            str(item).strip().lower() for item in modifications or [] if str(item).strip()
        ),
        unit_factors=factors,
        canonical_units=canonical_units,
    )


def load_contract(path: str | os.PathLike[str] | None = None) -> CompiledContract:
    """Load a contract from a path, defaulting to ``PEPFORGE_CONTRACT_PATH``."""
    resolved = path or os.environ.get("PEPFORGE_CONTRACT_PATH")
    if not resolved:
        raise ValueError("contract path required: pass --contract or set PEPFORGE_CONTRACT_PATH")
    return normalize_contract(Path(resolved))


# ---------------------------------------------------------------------------
# SQLite schema
# ---------------------------------------------------------------------------

DDL_STATEMENTS: tuple[str, ...] = (
    """CREATE TABLE IF NOT EXISTS contract_meta (
    contract_sha256 TEXT PRIMARY KEY,
    contract_version TEXT NOT NULL,
    topic TEXT NOT NULL,
    rubric_version TEXT NOT NULL,
    thresholds_json TEXT NOT NULL,
    contract_json TEXT NOT NULL,
    compiled_at TEXT NOT NULL
)""",
    """CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT PRIMARY KEY,
    pmid TEXT,
    doi TEXT,
    pmcid TEXT,
    title TEXT,
    journal TEXT,
    publication_year INTEGER,
    source TEXT,
    source_sha256 TEXT,
    retrieved_at TEXT,
    metadata_json TEXT,
    created_at TEXT NOT NULL
)""",
    """CREATE TABLE IF NOT EXISTS paper_entity_records (
    record_id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
    entity_name_raw TEXT,
    entity_name_normalized TEXT,
    sequence_raw TEXT,
    sequence_normalized TEXT,
    modification_signature TEXT,
    activity_label TEXT,
    metric_name TEXT,
    value_raw TEXT,
    value_op TEXT NOT NULL DEFAULT '=',
    value_numeric REAL,
    value_low REAL,
    value_high REAL,
    metric_unit TEXT,
    metric_unit_canonical TEXT,
    value_canonical REAL,
    quote_snippet TEXT,
    quote_similarity REAL,
    page_ref TEXT,
    table_ref TEXT,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'verified', 'rejected')),
    s_rev REAL,
    c_seq REAL,
    c_val REAL,
    c_cite REAL,
    c_comp REAL,
    verdict_reason TEXT,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)""",
    """CREATE TABLE IF NOT EXISTS entity_components (
    component_id TEXT PRIMARY KEY,
    record_id TEXT NOT NULL REFERENCES paper_entity_records(record_id) ON DELETE CASCADE,
    component_index INTEGER NOT NULL,
    component_type TEXT NOT NULL,
    component_value TEXT,
    component_normalized TEXT,
    is_core_condition INTEGER NOT NULL DEFAULT 0,
    not_reported INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT,
    UNIQUE (record_id, component_index)
)""",
    """CREATE TABLE IF NOT EXISTS evidences (
    evidence_id TEXT PRIMARY KEY,
    record_id TEXT NOT NULL REFERENCES paper_entity_records(record_id) ON DELETE CASCADE,
    evidence_type TEXT NOT NULL,
    quote_snippet TEXT,
    page_ref TEXT,
    table_ref TEXT,
    match_score REAL,
    source_sha256 TEXT,
    payload_json TEXT,
    created_at TEXT NOT NULL
)""",
    """CREATE TABLE IF NOT EXISTS review_logs (
    review_id TEXT PRIMARY KEY,
    record_id TEXT NOT NULL REFERENCES paper_entity_records(record_id) ON DELETE CASCADE,
    paper_id TEXT,
    verdict TEXT NOT NULL CHECK (verdict IN ('pending', 'verified', 'rejected')),
    s_rev REAL NOT NULL,
    c_seq REAL NOT NULL,
    c_val REAL NOT NULL,
    c_cite REAL NOT NULL,
    c_comp REAL NOT NULL,
    quote_gate_passed INTEGER NOT NULL DEFAULT 0,
    reviewer TEXT,
    notes TEXT,
    feedback_json TEXT,
    rubric_version TEXT NOT NULL,
    created_at TEXT NOT NULL
)""",
    "CREATE INDEX IF NOT EXISTS idx_records_paper ON paper_entity_records (paper_id)",
    "CREATE INDEX IF NOT EXISTS idx_records_status ON paper_entity_records (status)",
    "CREATE INDEX IF NOT EXISTS idx_records_sequence ON paper_entity_records (sequence_normalized)",
    "CREATE INDEX IF NOT EXISTS idx_components_record ON entity_components (record_id)",
    "CREATE INDEX IF NOT EXISTS idx_evidences_record ON evidences (record_id)",
    "CREATE INDEX IF NOT EXISTS idx_review_logs_record ON review_logs (record_id)",
    """CREATE VIEW IF NOT EXISTS canonical_peptide AS
SELECT sequence_normalized,
       COALESCE(modification_signature, '') AS modification_signature,
       COUNT(*) AS record_count,
       COUNT(DISTINCT paper_id) AS paper_count,
       COUNT(DISTINCT metric_name) AS metric_count,
       MIN(value_canonical) AS min_value_canonical,
       MAX(value_canonical) AS max_value_canonical,
       AVG(value_canonical) AS mean_value_canonical,
       GROUP_CONCAT(DISTINCT metric_name) AS metrics,
       GROUP_CONCAT(DISTINCT metric_unit_canonical) AS units
FROM paper_entity_records
WHERE status = 'verified'
GROUP BY sequence_normalized, COALESCE(modification_signature, '')""",
)

SCHEMA_TABLES = ("contract_meta", "papers", "paper_entity_records", "entity_components", "evidences", "review_logs")
SCHEMA_VIEWS = ("canonical_peptide",)


def build_ddl(contract: CompiledContract | Mapping[str, Any] | None = None) -> str:
    """Return the deterministic SQLite DDL for the PepForge schema."""
    if contract is not None:
        normalize_contract(contract)  # validate before compiling
    return ";\n\n".join(statement.strip() for statement in DDL_STATEMENTS) + ";\n"


def connect(db_path: str | os.PathLike[str], *, readonly: bool = False, timeout: float = 30.0) -> sqlite3.Connection:
    """Open a SQLite connection; ``readonly`` uses a ``mode=ro`` URI."""
    path = Path(db_path).expanduser()
    if readonly:
        if not path.is_file():
            raise FileNotFoundError(str(path))
        uri = "file:%s?mode=ro" % urlquote(path.resolve().as_posix(), safe="/:")
        connection = sqlite3.connect(uri, uri=True, timeout=timeout)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(path), timeout=timeout)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def compile_contract(
    contract: CompiledContract | Mapping[str, Any] | str | os.PathLike[str],
    db_path: str | os.PathLike[str],
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Write the compiled schema and frozen contract metadata to a new database."""
    spec = normalize_contract(contract)
    target = Path(db_path).expanduser()
    if target.exists() and not force:
        raise FileExistsError("database already exists (use --force to replace): %s" % target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.unlink(missing_ok=True)
    connection = sqlite3.connect(str(temporary))
    try:
        connection.executescript(build_ddl(spec))
        connection.execute(
            "INSERT OR REPLACE INTO contract_meta "
            "(contract_sha256, contract_version, topic, rubric_version, thresholds_json, contract_json, compiled_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                spec.sha256,
                spec.version,
                spec.topic,
                RUBRIC_VERSION,
                canonical_json(thresholds_dict(spec)),
                canonical_json(spec.raw),
                utc_now(),
            ),
        )
        connection.commit()
        connection.execute("VACUUM")
    finally:
        connection.close()
    os.replace(temporary, target)
    return {
        "db_path": str(target),
        "contract_sha256": spec.sha256,
        "contract_version": spec.version,
        "rubric_version": RUBRIC_VERSION,
        "thresholds": thresholds_dict(spec),
        "tables": list(SCHEMA_TABLES),
        "views": list(SCHEMA_VIEWS),
        "ddl_sha256": sha256_bytes(build_ddl(spec).encode("utf-8")),
    }


# ---------------------------------------------------------------------------
# Record parsing helpers
# ---------------------------------------------------------------------------


def _strip_sequence_annotations(value: Any) -> tuple[str, tuple[str, ...]]:
    """Remove recognised modification annotations from a raw sequence string."""
    text = "" if value is None else str(value)
    text = unicodedata.normalize("NFKC", text).strip()
    modifications: list[str] = []
    for group in re.findall(r"[\(\[]([^\)\]]{1,80})[\)\]]", text):
        for token in re.split(r"[,;/]| and ", group):
            token = token.strip().lower()
            if token:
                modifications.append(token)
    text = re.sub(r"[\(\[]([^\)\]]{1,80})[\)\]]", " ", text)
    for match in re.findall(r"(?i)(?:^|[-_\s])((?:ac|acetyl|nh2|amide|amidation|oh|h|d))(?=$|[-_\s])", text):
        if match.lower() not in {"h", "d"}:
            modifications.append(match.lower())
    text = re.sub(r"(?i)^\s*(?:ac|acetyl|h|d)[-_\s]+", "", text)
    text = re.sub(r"(?i)[-_\s]+(?:nh2|amide|amidation|oh)\s*$", "", text)
    deduped: list[str] = []
    for token in modifications:
        if token not in deduped:
            deduped.append(token)
    return text, tuple(deduped)


def normalize_sequence_value(value: Any) -> tuple[str, tuple[str, ...]]:
    """Split a raw entity string into an uppercase residue core and modifications.

    Accepts ``"Ac-AKR-NH2"``, ``"akr"``, ``"AKR (amidation)"`` and returns
    ``("AKR", ("ac", "nh2", "amidation"))`` style tokens.
    """
    text, modifications = _strip_sequence_annotations(value)
    core = re.sub(r"[^A-Za-z]", "", text).upper()
    return core, modifications


def parse_record_value(record: Mapping[str, Any]) -> dict[str, Any]:
    """Parse ``value_numeric``/``value_range``/``value_raw`` into a canonical dict."""
    # Explicit numeric field wins.
    for key in ("value_numeric", "metric_value_numeric", "numeric_value", "value"):
        raw = record.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return {"kind": "number", "low": float(raw), "high": None, "numeric": float(raw), "unit": None}
    # Explicit range fields.
    for key in ("value_range", "range", "value_interval"):
        raw = record.get(key)
        if isinstance(raw, Mapping):
            low = _as_float(_first(raw, "low", "min", "lower"))
            high = _as_float(_first(raw, "high", "max", "upper"))
            if low is not None and high is not None:
                return {"kind": "range", "low": min(low, high), "high": max(low, high),
                        "numeric": None, "unit": None}
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) >= 2:
            low, high = _as_float(raw[0]), _as_float(raw[1])
            if low is not None and high is not None:
                return {"kind": "range", "low": min(low, high), "high": max(low, high),
                        "numeric": None, "unit": None}
    low = _first_number(record, "value_low", "value_min")
    high = _first_number(record, "value_high", "value_max")
    if low is not None and high is not None:
        return {"kind": "range", "low": min(low, high), "high": max(low, high),
                "numeric": None, "unit": None}
    # Parse a raw string.
    raw_value = _first(record, "value_raw", "metric_value", "value", "measurement", "readout")
    if raw_value is None:
        return {"kind": None, "low": None, "high": None, "numeric": None, "unit": None, "raw": None}
    text = str(raw_value).strip()
    unit_match = _UNIT_TAIL_RE.search(text)
    parsed_unit = unit_match.group(1) if unit_match else None
    range_match = _RANGE_RE.search(text)
    if range_match:
        low_value, high_value = float(range_match.group(1)), float(range_match.group(2))
        return {"kind": "range", "low": min(low_value, high_value), "high": max(low_value, high_value),
                "numeric": None, "unit": parsed_unit, "raw": text}
    number_match = _NUMBER_RE.search(text)
    if number_match:
        value = float(number_match.group(0))
        return {"kind": "number", "low": value, "high": None, "numeric": value,
                "unit": parsed_unit, "raw": text}
    return {"kind": None, "low": None, "high": None, "numeric": None, "unit": parsed_unit, "raw": text}


def _numeric_variants(number: float) -> list[str]:
    variants = [("%g" % number), ("%.10g" % number)]
    for places in (1, 2, 3):
        variants.append(("%.*f" % (places, number)).rstrip("0").rstrip(".") if places else "%g" % number)
        variants.append("%.*f" % (places, number))
    ordered: list[str] = []
    for variant in variants:
        if variant and variant not in ordered:
            ordered.append(variant)
    return ordered


def _number_in_text(number: float, text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized:
        return False
    for variant in _numeric_variants(number):
        if re.search(r"(?<![\d.])%s(?![\d])" % re.escape(variant), normalized):
            return True
    return False


def _range_in_text(parsed: Mapping[str, Any], text: str) -> bool:
    low, high = parsed.get("low"), parsed.get("high")
    if low is None or high is None:
        return False
    return _number_in_text(float(low), text) and _number_in_text(float(high), text)


def _value_in_text(parsed: Mapping[str, Any], text: str) -> bool:
    if not text:
        return False
    if parsed.get("kind") == "range":
        return _range_in_text(parsed, text)
    if parsed.get("kind") == "number" and parsed.get("numeric") is not None:
        return _number_in_text(float(parsed["numeric"]), text)
    return False


def _sequence_in_text(core: str, text: str) -> bool:
    if not core:
        return False
    normalized = normalize_text(text).upper()
    if not normalized:
        return False
    if re.search(r"(?<![A-Z])%s(?![A-Z])" % re.escape(core), normalized):
        return True
    compact = re.sub(r"[^A-Z]", "", normalized)
    return core in compact


def quote_similarity(quote: Any, text: Any) -> float:
    """Return a 0..1 partial similarity between a quote and paper text."""
    left = normalize_text(quote)
    right = normalize_text(text)
    if not left or not right:
        return 0.0
    if left in right:
        return 1.0
    if _fuzz is not None:
        try:
            return round(float(_fuzz.partial_ratio(left, right)) / 100.0, 4)
        except Exception:  # pragma: no cover - defensive
            pass
    matcher = difflib.SequenceMatcher(None, left, right, autojunk=False)
    match = matcher.find_longest_match(0, len(left), 0, len(right))
    best = 0.0
    if match.size:
        start = max(0, match.b - match.a)
        width = max(len(left) + 60, int(len(left) * 1.5))
        window = right[start:start + width]
        best = difflib.SequenceMatcher(None, left, window, autojunk=False).ratio()
        if len(right) <= 4000:
            best = max(best, matcher.ratio())
        for sentence in re.split(r"(?<=[.!?;])\s+", right):
            if len(sentence) >= max(10, len(left) // 2):
                best = max(best, difflib.SequenceMatcher(None, left, sentence, autojunk=False).ratio())
                if best >= 0.999:
                    break
    return round(min(1.0, max(0.0, best)), 4)


def _paper_source(paper_text: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(paper_text, Mapping):
        text = _first(paper_text, "text", "paper_text", "markdown", "content", default="")
        identity = {}
        for key in ("paper_id", "pmid", "doi", "pmcid"):
            value = paper_text.get(key)
            if value not in (None, ""):
                identity[key] = value
        return str(text or ""), identity
    return "" if paper_text is None else str(paper_text), {}


def _condition_state(value: Any) -> tuple[str, Any]:
    """Classify a core condition as ``filled``, ``not_reported`` or ``missing``."""
    if isinstance(value, Mapping):
        if value.get("not_reported") is True:
            return "not_reported", value.get("component_value") or value.get("value")
        for key in ("component_value", "value", "text", "condition_value", "raw"):
            if key in value:
                value = value[key]
                break
        else:
            return "missing", None
    if isinstance(value, bool):
        return "filled", value
    if isinstance(value, (int, float)):
        return "filled", value
    if isinstance(value, (list, tuple, set)):
        return ("filled", value) if value else ("missing", None)
    text = "" if value is None else str(value).strip()
    if not text:
        return "missing", None
    folded = text.casefold()
    if folded in NOT_REPORTED_TOKENS:
        return "not_reported", text
    if folded in EMPTY_VALUE_TOKENS:
        return "missing", text
    return "filled", text


def _component_lookup(record: Mapping[str, Any]) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    sources = (
        "components", "entity_components", "conditions", "core_conditions",
        "condition_fields", "context", "metadata",
    )
    for source_key in sources:
        source = record.get(source_key)
        if isinstance(source, Mapping):
            for key, value in source.items():
                mapping.setdefault(_metric_key(key), value)
        elif isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
            for item in source:
                if isinstance(item, Mapping):
                    name = _first(item, "component_type", "name", "field", "condition", "type", "key")
                    if name:
                        value = _first(
                            item, "component_value", "value", "text", "condition_value", "raw",
                            default=item,
                        )
                        mapping.setdefault(_metric_key(name), value)
                elif isinstance(item, str) and "=" in item:
                    key, value = item.split("=", 1)
                    mapping.setdefault(_metric_key(key), value.strip())
    return mapping


def _iter_components(record: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    for source_key in (
        "components", "entity_components", "conditions", "core_conditions", "condition_fields",
    ):
        source = record.get(source_key)
        if isinstance(source, Mapping):
            for name, value in source.items():
                state, _ = _condition_state(value)
                yield {
                    "component_type": str(name),
                    "component_value": None if isinstance(value, (Mapping, list, tuple)) else value,
                    "not_reported": state == "not_reported",
                    "payload": value,
                }
        elif isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
            for item in source:
                if isinstance(item, Mapping):
                    name = _first(item, "component_type", "name", "field", "condition", "type")
                    if not name:
                        continue
                    raw_value = _first(
                        item, "component_value", "value", "text", "condition_value", "raw",
                        default=None,
                    )
                    state, _ = _condition_state(item)
                    yield {
                        "component_type": str(name),
                        "component_value": None if isinstance(raw_value, (Mapping, list, tuple)) else raw_value,
                        "not_reported": state == "not_reported",
                        "payload": item,
                    }


def _iter_evidences(record: Mapping[str, Any], similarity: float) -> Iterable[dict[str, Any]]:
    quote = _first(record, "quote_snippet", "quote", "evidence_quote", "text_to_evidence", default=None)
    page_ref = _first(record, "page_ref", "page_no", "page", "page_number", default=None)
    table_ref = _first(record, "table_ref", "table", "table_id", default=None)
    if quote:
        yield {
            "evidence_type": "quote",
            "quote_snippet": str(quote),
            "page_ref": None if page_ref is None else str(page_ref),
            "table_ref": None if table_ref is None else str(table_ref),
            "match_score": similarity,
            "payload": {"anchor": _first(record, "evidence_anchor", "anchor", default=None)},
        }
    for key in ("evidences", "evidence", "links", "anchors"):
        source = record.get(key)
        if not isinstance(source, Sequence) or isinstance(source, (str, bytes)):
            continue
        for index, item in enumerate(source):
            if not isinstance(item, Mapping):
                continue
            yield {
                "evidence_type": str(_first(item, "evidence_type", "type", "kind", default="reference")),
                "quote_snippet": _first(item, "quote_snippet", "quote", "text", default=None),
                "page_ref": _first(item, "page_ref", "page", default=None),
                "table_ref": _first(item, "table_ref", "table", default=None),
                "match_score": _as_float(_first(item, "match_score", "score", default=None)),
                "payload": {"index": index, **item},
            }


# ---------------------------------------------------------------------------
# Rubric scoring
# ---------------------------------------------------------------------------


def _score_sequence(
    record: Mapping[str, Any], contract: CompiledContract, quote: str, paper_text: str
) -> tuple[float, dict[str, Any], list[str]]:
    raw = _first(record, "sequence", "sequence_raw", "sequence_normalized", "residue_sequence")
    residue_text, _annotations = _strip_sequence_annotations(raw)
    core, modifications = normalize_sequence_value(raw)
    declared = _first(record, "modifications", "modification_signature", default=None)
    if declared:
        extra = declared if isinstance(declared, (list, tuple)) else re.split(r"[,;/]", str(declared))
        for token in extra:
            token = str(token).strip().lower()
            if token and token not in modifications:
                modifications = modifications + (token,)
    details: dict[str, Any] = {
        "raw": None if raw is None else str(raw),
        "core": core,
        "length": len(core),
        "modifications": list(modifications),
    }
    status = str(_first(record, "sequence_status", default="") or "").strip().lower()
    if status:
        details["sequence_status"] = status
    feedback: list[str] = []
    if status in {"not_reported", "backtrace_required"}:
        feedback.append(
            "c_seq=0.00: sequence_status %r is neither explicit nor a supported partial sequence."
            % status
        )
        return 0.0, details, feedback
    if not core:
        feedback.append("c_seq=0.00: no residue sequence supplied; add the exact peptide sequence.")
        return 0.0, details, feedback
    invalid_characters = sorted(set(re.findall(r"[^A-Za-z\s\-_]", residue_text)))
    if invalid_characters:
        details["invalid_characters"] = invalid_characters
        feedback.append(
            "c_seq=0.00: sequence contains unsupported characters %s; remove markers such as "
            "'!!' or stray digits from the residue string."
            % " ".join(invalid_characters)
        )
        return 0.0, details, feedback
    if not (contract.sequence_min <= len(core) <= contract.sequence_max):
        feedback.append(
            "c_seq=0.00: sequence length %d outside contract bounds %d..%d."
            % (len(core), contract.sequence_min, contract.sequence_max)
        )
        return 0.0, details, feedback
    if not re.fullmatch(contract.sequence_pattern, core):
        invalid = sorted(set(re.findall(r"[^%s]" % re.escape(AA_ALPHABET), core)))
        feedback.append(
            "c_seq=0.00: sequence contains invalid residues %s; use one-letter amino-acid syntax."
            % (",".join(invalid) or "?")
        )
        return 0.0, details, feedback
    if contract.allowed_modifications:
        allowed = {token.casefold() for token in contract.allowed_modifications}
        unknown = [
            token
            for token in modifications
            if token.casefold() not in allowed
            and MODIFICATION_ALIASES.get(token.casefold(), token.casefold()) not in allowed
        ]
        if unknown:
            details["unknown_modifications"] = unknown
            feedback.append(
                "c_seq=0.00: modification tokens %s are not declared in the frozen contract."
                % ", ".join(sorted(unknown))
            )
            return 0.0, details, feedback
    in_quote = _sequence_in_text(core, quote)
    in_paper = _sequence_in_text(core, paper_text)
    details.update({"in_quote": in_quote, "in_paper_text": in_paper})
    if status == "partial":
        if in_quote or in_paper:
            feedback.append(
                "c_seq=0.50: sequence_status is 'partial'; a disclosed fragment cannot receive "
                "full sequence identity credit."
            )
            return 0.5, details, feedback
        feedback.append(
            "c_seq=0.00: the partial sequence fragment is not supported by an in-paper quote."
        )
        return 0.0, details, feedback
    if in_quote:
        return 1.0, details, feedback
    if in_paper:
        feedback.append(
            "c_seq=0.50: sequence %s appears in the paper text but not in quote_snippet; "
            "quote the exact residue string." % core
        )
        return 0.5, details, feedback
    feedback.append("c_seq=0.00: sequence %s does not occur in quote_snippet or paper text." % core)
    return 0.0, details, feedback


def _score_value(
    record: Mapping[str, Any], contract: CompiledContract, quote: str, paper_text: str
) -> tuple[float, dict[str, Any], list[str]]:
    metric_name = _first(record, "metric_name", "metric_type", "metric", "activity_label", "measure", default=None)
    spec = contract.metric(metric_name)
    raw_op = _first(record, "value_op", "op", "operator", "comparator", default="=")
    op = _normalize_op(raw_op) or "="
    parsed = parse_record_value(record)
    unit_raw = _first(record, "metric_unit", "unit", "units", default=None) or parsed.get("unit")
    unit_raw = str(unit_raw).strip() if unit_raw not in (None, "") else None
    details: dict[str, Any] = {
        "metric": None if metric_name is None else str(metric_name),
        "value_op": op,
        "value_kind": parsed.get("kind"),
        "value_low": parsed.get("low"),
        "value_high": parsed.get("high"),
        "value_raw": _first(record, "value_raw", "metric_value", "value", default=None),
        "unit": unit_raw,
        "canonical_unit": spec.canonical_unit if spec else None,
    }
    feedback: list[str] = []
    if spec is None and contract.metrics:
        feedback.append(
            "c_val: metric %r is not declared in the frozen contract; unit cannot be canonicalized."
            % (metric_name,)
        )
    elif spec is not None and op not in spec.allowed_ops:
        feedback.append(
            "c_val=0.00: value_op %r is not permitted for metric %r (allowed: %s)."
            % (raw_op, spec.name, ", ".join(spec.allowed_ops))
        )
        return 0.0, details, feedback
    if parsed.get("kind") is None:
        feedback.append(
            "c_val=0.00: no parseable numeric value or range in value_raw/value_numeric."
        )
        return 0.0, details, feedback
    if parsed.get("kind") == "range" and op == "=":
        op = "range"
        details["value_op"] = op
        if spec is not None and "range" not in spec.allowed_ops:
            feedback.append(
                "c_val=0.00: metric %r does not permit range values." % spec.name
            )
            return 0.0, details, feedback
    if not unit_raw:
        if spec is not None and spec.allow_unitless:
            unit_score = 1.0
            details["unit_status"] = "unitless_allowed"
        else:
            feedback.append(
                "c_val=0.00: missing metric unit%s."
                % (" (expected %s)" % spec.canonical_unit if spec and spec.canonical_unit else "")
            )
            return 0.0, details, feedback
    else:
        key = unit_key(unit_raw)
        unit_spec = spec.lookup_unit(unit_raw) if spec is not None else None
        details["unit_key"] = key
        if unit_spec is not None:
            details.update({"unit_factor": unit_spec.factor, "unit_canonical": unit_spec.canonical})
            if unit_spec.canonical:
                unit_score = 1.0
                details["unit_status"] = "canonical"
            else:
                unit_score = 0.5
                details["unit_status"] = "convertible_non_canonical"
                if parsed.get("kind") == "range":
                    details["value_canonical_range"] = [
                        parsed["low"] * unit_spec.factor,
                        parsed["high"] * unit_spec.factor,
                    ]
                elif parsed.get("numeric") is not None:
                    details["value_canonical"] = parsed["numeric"] * unit_spec.factor
                feedback.append(
                    "c_val=0.50: unit %r is convertible to canonical %r (factor %g) but not canonical; "
                    "restate the value in %s."
                    % (unit_raw, spec.canonical_unit, unit_spec.factor, spec.canonical_unit)
                )
        else:
            global_factor = contract.unit_factors.get(key)
            if spec is None and not contract.metrics:
                # A contract without metric declarations cannot canonicalize a unit;
                # accept the record's declared unit rather than blocking every record.
                unit_score = 1.0
                details["unit_status"] = "contract_default_canonical"
            elif spec is None:
                unit_score = 0.5
                details["unit_status"] = "uncontracted_metric"
            elif global_factor is not None:
                unit_score = 0.5
                details.update({"unit_factor": global_factor, "unit_status": "convertible_non_canonical"})
                feedback.append(
                    "c_val=0.50: unit %r is convertible to canonical %r (factor %g) but is not "
                    "declared canonical; restate the value in %s."
                    % (unit_raw, spec.canonical_unit or "?", global_factor, spec.canonical_unit or "?")
                )
            elif spec is not None and spec.canonical_unit and key.casefold() == unit_key(spec.canonical_unit).casefold():
                unit_score = 1.0
                details["unit_status"] = "canonical"
            else:
                feedback.append(
                    "c_val=0.00: unit %r is not convertible to canonical %r."
                    % (unit_raw, spec.canonical_unit)
                )
                return 0.0, details, feedback
    in_quote = _value_in_text(parsed, quote)
    in_paper = _value_in_text(parsed, paper_text)
    details.update({"in_quote": in_quote, "in_paper_text": in_paper})
    if not (in_quote or in_paper):
        if unit_score > 0.5:
            feedback.append(
                "c_val=0.50: value %s is not found in quote_snippet or paper text; quote the "
                "printed measurement." % _value_label(parsed)
            )
            unit_score = 0.5
        else:
            feedback.append(
                "c_val: value %s is not found in quote_snippet or paper text." % _value_label(parsed)
            )
    return unit_score, details, feedback


def _value_label(parsed: Mapping[str, Any]) -> str:
    if parsed.get("kind") == "range":
        return "%s-%s" % (parsed.get("low"), parsed.get("high"))
    return str(parsed.get("numeric"))


def _entity_tokens(record: Mapping[str, Any], core: str) -> list[str]:
    tokens: list[str] = []
    if len(core) >= 4:
        tokens.append(core)
    name = _first(record, "entity_name_normalized", "entity_name_raw", "entity_name", "name", default=None)
    if name:
        for token in re.findall(r"[A-Za-z0-9]{3,}", normalize_text(name).upper()):
            if token.lower() in STOPWORD_TOKENS or token in tokens:
                continue
            tokens.append(token)
    return tokens[:8]


def _identity_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "paper_id": _first(record, "paper_id", "paperId", default=None),
        "pmid": _first(record, "pmid", default=None),
        "doi": _first(record, "doi", default=None),
        "pmcid": _first(record, "pmcid", default=None),
    }


def _identity_match(record: Mapping[str, Any], identity: Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
    requested = {
        "pmid": normalize_pmid(identity.get("pmid")),
        "doi": normalize_doi(identity.get("doi")),
        "pmcid": normalize_pmcid(identity.get("pmcid")),
        "paper_id": identity.get("paper_id"),
    }
    declared = {
        "pmid": normalize_pmid(_first(record, "pmid", default=None)),
        "doi": normalize_doi(_first(record, "doi", default=None)),
        "pmcid": normalize_pmcid(_first(record, "pmcid", default=None)),
        "paper_id": _first(record, "paper_id", "paperId", default=None),
    }
    checks: dict[str, Any] = {}
    matched = False
    for key in ("paper_id", "pmid", "doi", "pmcid"):
        if requested.get(key) and declared.get(key):
            same = str(requested[key]).casefold() == str(declared[key]).casefold()
            checks[key] = {"expected": requested[key], "declared": declared[key], "match": same}
            matched = matched or same
        elif requested.get(key):
            checks[key] = {"expected": requested[key], "declared": None, "match": False}
    if not any(requested.values()):
        checks["note"] = "sandbox paper identity unavailable"
    return matched, checks


def _score_citation(
    record: Mapping[str, Any],
    contract: CompiledContract,
    quote: str,
    paper_text: str,
    identity: Mapping[str, Any],
    core: str,
    parsed: Mapping[str, Any],
) -> tuple[float, dict[str, Any], list[str]]:
    feedback: list[str] = []
    matched, identity_checks = _identity_match(record, identity)
    if not any(identity.values()):
        declared_identity = any(
            _first(record, key, default=None) for key in ("paper_id", "pmid", "doi", "pmcid")
        )
        matched = bool(declared_identity)
        identity_checks["mode"] = "record_declared_only"
    similarity = quote_similarity(quote, paper_text)
    quote_ok = bool(quote.strip()) and similarity >= contract.quote_threshold
    entity_present = any(
        _sequence_in_text(token, paper_text) if token.isupper() and token.isalpha()
        else bool(re.search(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(normalize_text(token)),
                            normalize_text(paper_text)))
        for token in _entity_tokens(record, core)
    )
    value_present = _value_in_text(parsed, paper_text) or _value_in_text(parsed, quote)
    checks = {
        "paper_match": matched,
        "identity": identity_checks,
        "quote_similarity": similarity,
        "quote_threshold": contract.quote_threshold,
        "quote_match": quote_ok,
        "entity_tokens": _entity_tokens(record, core),
        "entity_present": entity_present,
        "value_present": value_present,
    }
    count = int(bool(matched)) + int(bool(quote_ok)) + int(bool(entity_present and value_present))
    score = round(count / 3.0, 4)
    if not matched:
        feedback.append(
            "c_cite: sandbox paper identity is missing or does not match pmid/doi/paper_id."
        )
    if not quote_ok:
        if not quote.strip():
            feedback.append("c_cite: quote_snippet is empty; quote gate cannot pass (requires %.2f similarity)."
                            % contract.quote_threshold)
        else:
            feedback.append(
                "c_cite: quote similarity %.4f < %.2f against paper text; paste a verbatim quote."
                % (similarity, contract.quote_threshold)
            )
    if not (entity_present and value_present):
        missing = []
        if not entity_present:
            missing.append("entity")
        if not value_present:
            missing.append("value")
        feedback.append("c_cite: %s token(s) not found in paper text." % "/".join(missing))
    return score, checks, feedback


def _score_components(
    record: Mapping[str, Any], contract: CompiledContract
) -> tuple[float, dict[str, Any], list[str]]:
    conditions = contract.core_conditions
    if not conditions:
        return 1.0, {"core_conditions": [], "filled": 0, "total": 0}, []
    lookup = _component_lookup(record)
    filled: list[str] = []
    not_reported: list[str] = []
    missing: list[str] = []
    for condition in conditions:
        value = None
        found = False
        for key in condition.keys:
            if key in lookup:
                value = lookup[key]
                found = True
                break
        if not found:
            for top_key in (condition.name, condition.label):
                if top_key in record:
                    value = record[top_key]
                    found = True
                    break
        if not found:
            missing.append(condition.name)
            continue
        state, _ = _condition_state(value)
        if state == "filled":
            filled.append(condition.name)
        elif state == "not_reported":
            not_reported.append(condition.name)
        else:
            missing.append(condition.name)
    total = len(conditions)
    score = round((len(filled) + len(not_reported)) / total, 4)
    detail = {
        "core_conditions": [condition.name for condition in conditions],
        "filled": len(filled),
        "not_reported": len(not_reported),
        "missing": missing,
        "filled_fields": filled,
        "not_reported_fields": not_reported,
        "total": total,
    }
    feedback: list[str] = []
    if missing:
        feedback.append(
            "c_comp=%.2f: missing core condition(s) %s; fill them or mark them explicitly "
            "not_reported." % (score, ", ".join(missing))
        )
    return score, detail, feedback


def score_record(
    record: Mapping[str, Any],
    paper_text: Any,
    contract: CompiledContract | Mapping[str, Any] | str | os.PathLike[str],
    *,
    quote_threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate the deterministic ``$S_{rev}$`` checklist for one record."""
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    spec = normalize_contract(contract)
    if quote_threshold is not None:
        spec = CompiledContract(**{**spec.__dict__, "quote_threshold": float(quote_threshold)})
    text, identity = _paper_source(paper_text)
    quote = str(_first(record, "quote_snippet", "quote", "evidence_quote", "text_to_evidence", default="") or "")

    c_seq, seq_detail, seq_feedback = _score_sequence(record, spec, quote, text)
    c_val, val_detail, val_feedback = _score_value(record, spec, quote, text)
    c_cite, cite_detail, cite_feedback = _score_citation(
        record, spec, quote, text, identity,
        seq_detail.get("core") or "",
        parse_record_value(record),
    )
    c_comp, comp_detail, comp_feedback = _score_components(record, spec)

    s_rev = round(
        spec.weights.get("c_seq", 0.35) * c_seq
        + spec.weights.get("c_val", 0.30) * c_val
        + spec.weights.get("c_cite", 0.20) * c_cite
        + spec.weights.get("c_comp", 0.15) * c_comp,
        6,
    )
    gates = {
        "s_rev": {"value": s_rev, "min": spec.min_s_rev, "passed": s_rev >= spec.min_s_rev},
        "c_seq": {"value": c_seq, "required": 1.0, "passed": c_seq == 1.0},
        "c_val": {"value": c_val, "required": 1.0, "passed": c_val == 1.0},
        "c_comp": {"value": c_comp, "min": spec.min_c_comp, "passed": c_comp >= spec.min_c_comp},
    }
    verified = all(gate["passed"] for gate in gates.values())
    feedback: list[str] = []
    for group in (seq_feedback, val_feedback, cite_feedback, comp_feedback):
        for message in group:
            if message not in feedback:
                feedback.append(message)
    if not verified and s_rev < spec.min_s_rev:
        feedback.append(
            "s_rev=%.4f is below min_s_rev %.2f; address the failing checklist items above."
            % (s_rev, spec.min_s_rev)
        )
    failed_gates = [name for name, gate in gates.items() if not gate["passed"]]
    if failed_gates:
        feedback.append("Failed gate(s): %s." % ", ".join(failed_gates))

    retryable = (not verified) and c_seq >= 0.5 and s_rev >= 0.5
    if verified:
        next_action = "accept"
    elif retryable:
        next_action = "retry_targeted"
    else:
        next_action = "reject"

    return {
        "record_id": _record_id(record),
        "rubric_version": RUBRIC_VERSION,
        "weights": dict(spec.weights),
        "thresholds": thresholds_dict(spec),
        "c_seq": c_seq,
        "c_val": c_val,
        "c_cite": c_cite,
        "c_comp": c_comp,
        "s_rev": s_rev,
        "verdict": VERDICT_VERIFIED if verified else VERDICT_REJECTED,
        "verified": verified,
        "retryable": retryable,
        "next_action": next_action,
        "gates": gates,
        "details": {
            "sequence": seq_detail,
            "value": val_detail,
            "citation": cite_detail,
            "components": comp_detail,
        },
        "feedback": feedback,
    }


# ---------------------------------------------------------------------------
# Database writers / readers
# ---------------------------------------------------------------------------


def _ensure_paper(
    connection: sqlite3.Connection,
    paper_id: str,
    record: Mapping[str, Any],
    paper: Mapping[str, Any] | None,
) -> None:
    merged: dict[str, Any] = {}
    if paper:
        merged.update(paper)
    merged.update({key: value for key, value in record.items() if value not in (None, "")})
    pmid = normalize_pmid(_first(merged, "pmid", default=None))
    doi = normalize_doi(_first(merged, "doi", default=None))
    pmcid = normalize_pmcid(_first(merged, "pmcid", default=None))
    title = _first(merged, "title", "paper_title", default=None)
    journal = _first(merged, "journal", "journal_title", default=None)
    year = _as_int(_first(merged, "publication_year", "year", default=None))
    source = _first(merged, "source", default=None)
    source_sha256 = _first(merged, "source_sha256", "sha256", default=None)
    retrieved_at = _first(merged, "retrieved_at", default=None)
    metadata = {
        "authors": _first(merged, "authors", default=None),
        "abstract": _first(merged, "abstract", default=None),
        "pmcid": pmcid,
        "metadata": merged.get("metadata"),
    }
    connection.execute(
        """INSERT INTO papers (paper_id, pmid, doi, pmcid, title, journal, publication_year,
                               source, source_sha256, retrieved_at, metadata_json, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(paper_id) DO UPDATE SET
             pmid = COALESCE(excluded.pmid, papers.pmid),
             doi = COALESCE(excluded.doi, papers.doi),
             pmcid = COALESCE(excluded.pmcid, papers.pmcid),
             title = COALESCE(excluded.title, papers.title),
             journal = COALESCE(excluded.journal, papers.journal),
             publication_year = COALESCE(excluded.publication_year, papers.publication_year),
             source = COALESCE(excluded.source, papers.source),
             source_sha256 = COALESCE(excluded.source_sha256, papers.source_sha256),
             retrieved_at = COALESCE(excluded.retrieved_at, papers.retrieved_at),
             metadata_json = COALESCE(excluded.metadata_json, papers.metadata_json)""",
        (
            paper_id, pmid, doi, pmcid, title, journal, year, source, source_sha256,
            retrieved_at, canonical_json(metadata), utc_now(),
        ),
    )


_RECORD_COLUMNS = (
    "record_id", "paper_id", "entity_name_raw", "entity_name_normalized", "sequence_raw",
    "sequence_normalized", "modification_signature", "activity_label", "metric_name",
    "value_raw", "value_op", "value_numeric", "value_low", "value_high", "metric_unit",
    "metric_unit_canonical", "value_canonical", "quote_snippet", "quote_similarity",
    "page_ref", "table_ref", "status", "s_rev", "c_seq", "c_val", "c_cite", "c_comp",
    "verdict_reason", "payload_json", "created_at", "updated_at",
)


def _record_row(
    record: Mapping[str, Any],
    score: Mapping[str, Any],
    paper_id: str,
    status: str,
    *,
    record_id: str | None = None,
) -> dict[str, Any]:
    parsed = parse_record_value(record)
    metric_name = _first(record, "metric_name", "metric_type", "metric", "activity_label", default=None)
    value_details = score.get("details", {}).get("value", {})
    factor = value_details.get("unit_factor")
    scale = float(factor) if factor is not None else 1.0
    unit = _first(record, "metric_unit", "unit", default=None) or parsed.get("unit")
    canonical_unit = _first(record, "metric_unit_canonical", default=None)
    value_canonical = _first(record, "value_canonical", default=None)
    if value_canonical is None and parsed.get("numeric") is not None:
        value_canonical = float(parsed["numeric"]) * scale
    elif value_canonical is None and parsed.get("low") is not None and parsed.get("high") is not None:
        value_canonical = ((float(parsed["low"]) + float(parsed["high"])) / 2.0) * scale
    if canonical_unit is None:
        canonical_unit = value_details.get("canonical_unit")
    core, _mods = normalize_sequence_value(
        _first(record, "sequence", "sequence_raw", "sequence_normalized", default=None)
    )
    normalized_entity = _first(record, "entity_name_normalized", default=None)
    if not normalized_entity:
        normalized_entity = _first(record, "entity_name_raw", "entity_name", default=None)
    if normalized_entity:
        normalized_entity = re.sub(r"\s+", " ", str(normalized_entity)).strip().lower()
    now = utc_now()
    return {
        "record_id": str(record_id or "").strip() or _record_id(record),
        "paper_id": paper_id,
        "entity_name_raw": _first(record, "entity_name_raw", "entity_name", default=None),
        "entity_name_normalized": normalized_entity,
        "sequence_raw": _first(record, "sequence", "sequence_raw", default=None),
        "sequence_normalized": core or _first(record, "sequence_normalized", default=None),
        "modification_signature": _first(record, "modification_signature", "modifications", default=None),
        "activity_label": _first(record, "activity_label", "activity", default=None),
        "metric_name": metric_name,
        "value_raw": _first(record, "value_raw", "metric_value", "value", default=None),
        "value_op": _first(record, "value_op", "op", default="=") or "=",
        "value_numeric": parsed.get("numeric"),
        "value_low": parsed.get("low"),
        "value_high": parsed.get("high"),
        "metric_unit": unit,
        "metric_unit_canonical": canonical_unit,
        "value_canonical": value_canonical,
        "quote_snippet": _first(record, "quote_snippet", "quote", "evidence_quote", default=None),
        "quote_similarity": score.get("details", {}).get("citation", {}).get("quote_similarity"),
        "page_ref": _first(record, "page_ref", "page_no", "page", default=None),
        "table_ref": _first(record, "table_ref", "table", default=None),
        "status": status,
        "s_rev": score.get("s_rev"),
        "c_seq": score.get("c_seq"),
        "c_val": score.get("c_val"),
        "c_cite": score.get("c_cite"),
        "c_comp": score.get("c_comp"),
        "verdict_reason": (score.get("feedback") or [""])[0],
        "payload_json": canonical_json(record),
        "created_at": now,
        "updated_at": now,
    }


def write_pending_record(
    connection: sqlite3.Connection,
    record: Mapping[str, Any],
    paper_text: Any,
    contract: CompiledContract | Mapping[str, Any] | str | os.PathLike[str],
    *,
    paper: Mapping[str, Any] | None = None,
    reviewer: str | None = None,
    status: str = STATUS_PENDING,
    record_id: str | None = None,
    supersedes_record_id: str | None = None,
) -> dict[str, Any]:
    """Score and upsert one record as ``pending`` with components and evidence.

    ``record_id`` lets a later review round update the exact draft in place
    (``ON CONFLICT(record_id) DO UPDATE``).  When ``supersedes_record_id`` names
    a different row that is still pending, that stale draft is marked
    ``rejected`` with ``verdict_reason = 'superseded by <record_id>'`` in the
    same transaction.
    """
    if status not in STATUSES:
        raise ValueError("invalid status: %r" % (status,))
    spec = normalize_contract(contract)
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    target_record_id = str(record_id or record.get("record_id") or "").strip() or _record_id(record)
    superseded_record_id = str(supersedes_record_id or "").strip() or None
    score = score_record(record, paper_text, spec)
    paper_id = _paper_id_for(record, paper)
    row = _record_row(record, score, paper_id, status, record_id=target_record_id)
    superseded = False
    with connection:
        _ensure_paper(connection, paper_id, record, paper)
        if superseded_record_id and superseded_record_id != target_record_id:
            cursor = connection.execute(
                "UPDATE paper_entity_records SET status = ?, verdict_reason = ?, updated_at = ? "
                "WHERE record_id = ? AND status = ?",
                (
                    STATUS_REJECTED,
                    "superseded by " + target_record_id,
                    utc_now(),
                    superseded_record_id,
                    STATUS_PENDING,
                ),
            )
            superseded = (cursor.rowcount or 0) > 0
        columns = ", ".join(_RECORD_COLUMNS)
        placeholders = ", ".join("?" for _ in _RECORD_COLUMNS)
        updates = ", ".join(
            "%s = excluded.%s" % (column, column)
            for column in _RECORD_COLUMNS
            if column not in {"record_id", "created_at"}
        )
        connection.execute(
            "INSERT INTO paper_entity_records (%s) VALUES (%s) "
            "ON CONFLICT(record_id) DO UPDATE SET %s" % (columns, placeholders, updates),
            tuple(row[column] for column in _RECORD_COLUMNS),
        )
        connection.execute("DELETE FROM entity_components WHERE record_id = ?", (row["record_id"],))
        connection.execute("DELETE FROM evidences WHERE record_id = ?", (row["record_id"],))
        core_names = {name for condition in spec.core_conditions for name in condition.keys}
        for index, component in enumerate(_iter_components(record)):
            component_type = component["component_type"]
            value = component["component_value"]
            connection.execute(
                """INSERT INTO entity_components
                   (component_id, record_id, component_index, component_type, component_value,
                    component_normalized, is_core_condition, not_reported, payload_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "cmp_%s_%03d" % (row["record_id"][4:12], index),
                    row["record_id"],
                    index,
                    component_type,
                    None if value is None else str(value),
                    _metric_key(value),
                    1 if _metric_key(component_type) in core_names else 0,
                    1 if component["not_reported"] else 0,
                    canonical_json(component["payload"]),
                ),
            )
        similarity = score["details"]["citation"]["quote_similarity"]
        for index, evidence in enumerate(_iter_evidences(record, similarity)):
            connection.execute(
                """INSERT INTO evidences
                   (evidence_id, record_id, evidence_type, quote_snippet, page_ref, table_ref,
                    match_score, source_sha256, payload_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "ev_%s_%03d" % (row["record_id"][4:12], index),
                    row["record_id"],
                    evidence["evidence_type"],
                    evidence["quote_snippet"],
                    evidence["page_ref"],
                    evidence["table_ref"],
                    evidence["match_score"],
                    _first(record, "source_sha256", default=None),
                    canonical_json(evidence["payload"]),
                    utc_now(),
                ),
            )
    return {
        "record_id": row["record_id"],
        "paper_id": paper_id,
        "status": status,
        "score": score,
        "reviewer": reviewer,
        "superseded_record_id": superseded_record_id,
        "superseded": superseded,
    }


def read_pending_records(
    connection: sqlite3.Connection,
    *,
    limit: int = 20,
    paper_id: str | None = None,
) -> dict[str, Any]:
    """Return pending records with their stored checklist scores."""
    if limit < 1:
        raise ValueError("limit must be positive")
    sql = "SELECT * FROM paper_entity_records WHERE status = 'pending'"
    params: list[Any] = []
    if paper_id:
        sql += " AND paper_id = ?"
        params.append(paper_id)
    sql += " ORDER BY created_at, record_id LIMIT ?"
    params.append(int(limit))
    rows = connection.execute(sql, params).fetchall()
    records = []
    for row in rows:
        item = dict(row)
        try:
            payload = json.loads(item.pop("payload_json"))
        except (TypeError, ValueError):
            payload = {}
        item["record"] = payload
        item["scores"] = {
            "s_rev": item["s_rev"],
            "c_seq": item["c_seq"],
            "c_val": item["c_val"],
            "c_cite": item["c_cite"],
            "c_comp": item["c_comp"],
        }
        item["components"] = [
            dict(component)
            for component in connection.execute(
                "SELECT component_type, component_value, is_core_condition, not_reported "
                "FROM entity_components WHERE record_id = ? ORDER BY component_index",
                (item["record_id"],),
            ).fetchall()
        ]
        records.append(item)
    return {"count": len(records), "records": records}


def list_paper_summary(connection: sqlite3.Connection, *, limit: int = 50) -> dict[str, Any]:
    """Aggregate record counts and mean ``s_rev`` per paper."""
    if limit < 1:
        raise ValueError("limit must be positive")
    rows = connection.execute(
        """SELECT p.paper_id, p.pmid, p.doi, p.title, p.publication_year,
                  COUNT(r.record_id) AS record_count,
                  SUM(CASE WHEN r.status = 'pending' THEN 1 ELSE 0 END) AS pending_count,
                  SUM(CASE WHEN r.status = 'verified' THEN 1 ELSE 0 END) AS verified_count,
                  SUM(CASE WHEN r.status = 'rejected' THEN 1 ELSE 0 END) AS rejected_count,
                  ROUND(AVG(r.s_rev), 4) AS mean_s_rev
           FROM papers p
           LEFT JOIN paper_entity_records r ON r.paper_id = p.paper_id
           GROUP BY p.paper_id
           ORDER BY p.paper_id
           LIMIT ?""",
        (int(limit),),
    ).fetchall()
    papers = []
    for row in rows:
        item = dict(row)
        for key in ("pending_count", "verified_count", "rejected_count"):
            item[key] = int(item[key] or 0)
        papers.append(item)
    return {"count": len(papers), "papers": papers}


def canonical_peptide_rows(connection: sqlite3.Connection, *, limit: int = 200) -> dict[str, Any]:
    """Read the T5 ``canonical_peptide`` view ordered deterministically."""
    rows = connection.execute(
        """SELECT * FROM canonical_peptide
           ORDER BY paper_count DESC, record_count DESC, sequence_normalized,
                    modification_signature
           LIMIT ?""",
        (int(limit),),
    ).fetchall()
    return {"count": len(rows), "canonical_peptides": [dict(row) for row in rows]}


def _review_id(
    record_id: str,
    verdict: str,
    reviewer: str | None,
    created_at: str,
    *,
    round_number: int | None = None,
    sequence: int = 0,
) -> str:
    payload = "%s|%s|%s|%s" % (record_id, verdict, reviewer or "", created_at)
    if round_number is not None:
        # Rounds may be submitted within the same second; salt the audit id so
        # each round receives a distinct, traceable review row.
        payload += "|round=%d|seq=%d" % (round_number, sequence)
    return "rv_" + sha256_bytes(payload.encode("utf-8"))[:24]


def submit_review_verdict(
    connection: sqlite3.Connection,
    record_id: str,
    verdict: str,
    reviewer: str,
    *,
    notes: str = "",
    contract: CompiledContract | Mapping[str, Any] | str | os.PathLike[str],
    paper_text: Any = None,
    round_number: int | None = None,
    max_rounds: int = 3,
) -> dict[str, Any]:
    """Apply the quote gatekeeper and ``S_rev`` audit, then store a verdict.

    A human ``verified`` submission is downgraded when the stored quote does not
    clear ``quote_match_threshold`` or ``c_cite < 2/3``; every submission is
    written to ``review_logs`` with the rubric values.

    Without ``round_number`` the Step 1 single-shot behaviour is preserved: a
    failed ``verified`` submission is immediately ``rejected``.  With an explicit
    review round, a failed gate before ``max_rounds`` keeps the record
    ``pending`` (``needs_retry=True``) so the next extraction round can revise
    the same draft; the final round transitions it to ``rejected``.
    """
    requested = str(verdict or "").strip().lower()
    if requested not in (VERDICT_VERIFIED, VERDICT_REJECTED):
        raise ValueError("verdict must be 'verified' or 'rejected'")
    if not str(reviewer or "").strip():
        raise ValueError("reviewer is required")
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 1:
        raise ValueError("max_rounds must be an integer >= 1")
    if round_number is not None:
        if (
            isinstance(round_number, bool)
            or not isinstance(round_number, int)
            or round_number < 1
        ):
            raise ValueError("round_number must be an integer >= 1")
    row = connection.execute(
        "SELECT * FROM paper_entity_records WHERE record_id = ?", (record_id,)
    ).fetchone()
    if row is None:
        raise KeyError("unknown record_id: %s" % record_id)
    spec = normalize_contract(contract)
    quote = row["quote_snippet"] or ""
    similarity = row["quote_similarity"]
    if paper_text is not None:
        text, _identity = _paper_source(paper_text)
        similarity = quote_similarity(quote, text)
    similarity = float(similarity or 0.0)
    reasons: list[str] = []
    if not quote.strip():
        reasons.append("quote_snippet is empty")
    if similarity < spec.quote_threshold:
        reasons.append("quote similarity %.4f < %.2f" % (similarity, spec.quote_threshold))
    if float(row["c_cite"] or 0.0) < (2.0 / 3.0):
        reasons.append("c_cite %.4f < 0.6667" % float(row["c_cite"] or 0.0))
    if requested == VERDICT_VERIFIED:
        if float(row["s_rev"] or 0.0) < spec.min_s_rev:
            reasons.append("s_rev %.4f < %.2f" % (float(row["s_rev"] or 0.0), spec.min_s_rev))
        if float(row["c_seq"] or 0.0) < 1.0:
            reasons.append("c_seq %.2f < 1.00" % float(row["c_seq"] or 0.0))
        if float(row["c_val"] or 0.0) < 1.0:
            reasons.append("c_val %.2f < 1.00" % float(row["c_val"] or 0.0))
        if float(row["c_comp"] or 0.0) < spec.min_c_comp:
            reasons.append("c_comp %.2f < %.2f" % (float(row["c_comp"] or 0.0), spec.min_c_comp))
    gate_passed = not reasons
    needs_retry = False
    if requested == VERDICT_VERIFIED and gate_passed:
        final_verdict = VERDICT_VERIFIED
    elif requested == VERDICT_REJECTED:
        final_verdict = VERDICT_REJECTED
    elif round_number is None:
        # Step 1 single-shot semantics: a failed human verification is rejected.
        final_verdict = VERDICT_REJECTED
    elif round_number < max_rounds:
        final_verdict = STATUS_PENDING
        needs_retry = True
    else:
        final_verdict = VERDICT_REJECTED
    note_text = str(notes or "").strip()
    if requested == VERDICT_VERIFIED and not gate_passed:
        if final_verdict == STATUS_PENDING:
            note_text = (
                note_text
                + " | review round %d/%d failed gate: %s"
                % (round_number, max_rounds, "; ".join(reasons))
            ).strip(" |")
        elif round_number is None:
            note_text = (note_text + " | gate rejection: " + "; ".join(reasons)).strip(" |")
        else:
            note_text = (
                note_text
                + " | gate rejection after review round %d/%d: %s"
                % (round_number, max_rounds, "; ".join(reasons))
            ).strip(" |")
    now = utc_now()
    review_sequence = 0
    if round_number is not None:
        review_sequence = int(
            connection.execute(
                "SELECT COUNT(*) FROM review_logs WHERE record_id = ?", (record_id,)
            ).fetchone()[0]
            or 0
        )
    review_id = _review_id(
        record_id,
        requested,
        reviewer,
        now,
        round_number=round_number,
        sequence=review_sequence,
    )
    feedback = reasons if (requested == VERDICT_VERIFIED and not gate_passed) else []
    feedback_payload: dict[str, Any] = {
        "reasons": feedback,
        "requested_verdict": requested,
        "quote_similarity": similarity,
    }
    if round_number is not None:
        feedback_payload.update(
            {
                "round_number": round_number,
                "max_rounds": max_rounds,
                "needs_retry": needs_retry,
            }
        )
    with connection:
        connection.execute(
            "UPDATE paper_entity_records SET status = ?, verdict_reason = ?, updated_at = ? "
            "WHERE record_id = ?",
            (final_verdict, note_text or (reasons[0] if reasons else ""), now, record_id),
        )
        connection.execute(
            """INSERT INTO review_logs
               (review_id, record_id, paper_id, verdict, s_rev, c_seq, c_val, c_cite, c_comp,
                quote_gate_passed, reviewer, notes, feedback_json, rubric_version, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                review_id,
                record_id,
                row["paper_id"],
                final_verdict,
                float(row["s_rev"] or 0.0),
                float(row["c_seq"] or 0.0),
                float(row["c_val"] or 0.0),
                float(row["c_cite"] or 0.0),
                float(row["c_comp"] or 0.0),
                1 if gate_passed else 0,
                reviewer,
                note_text,
                canonical_json(feedback_payload),
                RUBRIC_VERSION,
                now,
            ),
        )
    return {
        "record_id": record_id,
        "paper_id": row["paper_id"],
        "requested_verdict": requested,
        "status": final_verdict,
        "verdict": final_verdict,
        "accepted": final_verdict == VERDICT_VERIFIED,
        "needs_retry": needs_retry,
        "round_number": round_number,
        "max_rounds": max_rounds,
        "review_id": review_id,
        "reviewer": reviewer,
        "notes": note_text,
        "gate": {
            "passed": gate_passed,
            "quote_similarity": similarity,
            "quote_threshold": spec.quote_threshold,
            "c_cite": float(row["c_cite"] or 0.0),
            "reasons": reasons,
        },
        "scores": {
            "s_rev": float(row["s_rev"] or 0.0),
            "c_seq": float(row["c_seq"] or 0.0),
            "c_val": float(row["c_val"] or 0.0),
            "c_cite": float(row["c_cite"] or 0.0),
            "c_comp": float(row["c_comp"] or 0.0),
        },
        "created_at": now,
    }


# ---------------------------------------------------------------------------
# Deterministic T5 exports
# ---------------------------------------------------------------------------

_EXPORT_COLUMNS: tuple[str, ...] = (
    "record_id",
    "paper_id",
    "entity_name_raw",
    "entity_name_normalized",
    "sequence_raw",
    "sequence_normalized",
    "modification_signature",
    "activity_label",
    "metric_name",
    "value_raw",
    "value_op",
    "value_numeric",
    "value_low",
    "value_high",
    "metric_unit",
    "metric_unit_canonical",
    "value_canonical",
    "quote_snippet",
    "quote_similarity",
    "page_ref",
    "table_ref",
    "status",
    "s_rev",
    "c_seq",
    "c_val",
    "c_cite",
    "c_comp",
    "verdict_reason",
    "created_at",
    "updated_at",
)


def _atomic_write_text(path: Path, text: str) -> Path:
    """Write UTF-8 text atomically (temp file + ``os.replace``), LF preserved."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            path.chmod(0o644)
        except OSError:
            pass
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    os.replace(temporary, path)
    return path


def _csv_text(rows: Sequence[Mapping[str, Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(_EXPORT_COLUMNS),
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                column: "" if row.get(column) is None else row.get(column)
                for column in _EXPORT_COLUMNS
            }
        )
    return buffer.getvalue()


def _numeric_summary(rows: Sequence[Mapping[str, Any]], column: str) -> dict[str, Any]:
    values = [
        float(row[column])
        for row in rows
        if row.get(column) is not None
    ]
    if not values:
        return {"count": 0, "mean": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def _component_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        column: _numeric_summary(rows, column)
        for column in ("c_seq", "c_val", "c_cite", "c_comp")
    }


def export_run_outputs(
    db_path: str | os.PathLike[str],
    export_dir: str | os.PathLike[str],
    *,
    include_rejected: bool = True,
) -> dict[str, Any]:
    """Write deterministic T5 flat exports, JSON summary and QA Markdown.

    Files (UTF-8, LF, atomic replacement):
    ``verified_records.csv`` (verified rows only), ``all_records.csv`` and
    ``experiment_records.csv`` (all rows, or non-rejected rows when
    ``include_rejected=False``), ``results.json`` and ``qa_report.md``.
    """
    database = Path(db_path).expanduser()
    target_dir = Path(export_dir).expanduser()
    connection = connect(database, readonly=True)
    try:
        rows = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM paper_entity_records ORDER BY record_id"
            ).fetchall()
        ]
        try:
            canonical_count = int(
                connection.execute("SELECT COUNT(*) FROM canonical_peptide").fetchone()[0] or 0
            )
        except sqlite3.Error:
            canonical_count = 0
    finally:
        connection.close()

    total = len(rows)
    status_counts = {
        status: sum(1 for row in rows if row.get("status") == status)
        for status in STATUSES
    }
    status_counts["total"] = total
    verified_rows = [row for row in rows if row.get("status") == STATUS_VERIFIED]
    exported_rows = (
        list(rows)
        if include_rejected
        else [row for row in rows if row.get("status") != STATUS_REJECTED]
    )
    rejection_reasons = Counter(
        str(row.get("verdict_reason") or "").strip() or "(no reason recorded)"
        for row in rows
        if row.get("status") == STATUS_REJECTED
    )
    reason_rows = [
        {"reason": reason, "count": count}
        for reason, count in sorted(rejection_reasons.items(), key=lambda item: (-item[1], item[0]))
    ]
    s_rev_summary = _numeric_summary(rows, "s_rev")
    verified_s_rev_summary = _numeric_summary(verified_rows, "s_rev")
    component_summary = _component_summary(rows)
    verified_component_summary = _component_summary(verified_rows)

    results = {
        "schema_version": 1,
        "database": str(database),
        "include_rejected": bool(include_rejected),
        "columns": list(_EXPORT_COLUMNS),
        "counts": dict(status_counts),
        "exported_counts": {
            "verified_records": len(verified_rows),
            "all_records": len(exported_rows),
            "experiment_records": len(exported_rows),
        },
        "s_rev": s_rev_summary,
        "verified_s_rev": verified_s_rev_summary,
        "components": component_summary,
        "verified_components": verified_component_summary,
        "rejection_reasons": reason_rows,
        "canonical_peptides": {
            "cluster_count": canonical_count,
        },
    }

    def _fmt(value: Any) -> str:
        return "n/a" if value is None else ("%.6f" % float(value))

    qa_lines = [
        "# PepForge T5 export QA report",
        "",
        "Database: `%s`" % database,
        "Include rejected records: `%s`" % ("true" if include_rejected else "false"),
        "",
        "## Status counts",
        "",
        "| Status | Count |",
        "| --- | --- |",
        "| pending | %d |" % status_counts[STATUS_PENDING],
        "| verified | %d |" % status_counts[STATUS_VERIFIED],
        "| rejected | %d |" % status_counts[STATUS_REJECTED],
        "| total | %d |" % total,
        "",
        "Exported rows: %d." % len(exported_rows),
        "",
        "## S_rev summary",
        "",
        "| Scope | Count | Mean | Min | Max |",
        "| --- | --- | --- | --- | --- |",
        "| all records | %d | %s | %s | %s |"
        % (
            s_rev_summary["count"],
            _fmt(s_rev_summary["mean"]),
            _fmt(s_rev_summary["min"]),
            _fmt(s_rev_summary["max"]),
        ),
        "| verified records | %d | %s | %s | %s |"
        % (
            verified_s_rev_summary["count"],
            _fmt(verified_s_rev_summary["mean"]),
            _fmt(verified_s_rev_summary["min"]),
            _fmt(verified_s_rev_summary["max"]),
        ),
        "",
        "## Component breakdown (mean over all records)",
        "",
        "| Component | Count | Mean | Min | Max |",
        "| --- | --- | --- | --- | --- |",
    ]
    for column in ("c_seq", "c_val", "c_cite", "c_comp"):
        summary = component_summary[column]
        qa_lines.append(
            "| %s | %d | %s | %s | %s |"
            % (
                column,
                summary["count"],
                _fmt(summary["mean"]),
                _fmt(summary["min"]),
                _fmt(summary["max"]),
            )
        )
    qa_lines.extend(["", "## Rejection reasons", ""])
    if reason_rows:
        for item in reason_rows:
            qa_lines.append("- (%d) %s" % (item["count"], item["reason"]))
    else:
        qa_lines.append("- none")
    qa_lines.extend(
        [
            "",
            "## Canonical peptides",
            "",
            "- canonical peptide clusters: %d" % canonical_count,
            "",
        ]
    )

    files = {
        "verified_records.csv": target_dir / "verified_records.csv",
        "all_records.csv": target_dir / "all_records.csv",
        "experiment_records.csv": target_dir / "experiment_records.csv",
        "results.json": target_dir / "results.json",
        "qa_report.md": target_dir / "qa_report.md",
    }
    all_csv = _csv_text(exported_rows)
    _atomic_write_text(files["verified_records.csv"], _csv_text(verified_rows))
    _atomic_write_text(files["all_records.csv"], all_csv)
    _atomic_write_text(files["experiment_records.csv"], all_csv)
    _atomic_write_text(
        files["results.json"],
        json.dumps(results, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
    )
    _atomic_write_text(files["qa_report.md"], "\n".join(qa_lines))

    named_files = {path.name: str(path) for path in files.values()}
    named_files.update({path.stem: str(path) for path in files.values()})
    reason_counts = {item["reason"]: item["count"] for item in reason_rows}
    return {
        "db_path": str(database),
        "export_dir": str(target_dir),
        "include_rejected": bool(include_rejected),
        "files": named_files,
        "paths": named_files,
        "verified_records_csv": named_files["verified_records.csv"],
        "all_records_csv": named_files["all_records.csv"],
        "experiment_records_csv": named_files["experiment_records.csv"],
        "results_json": named_files["results.json"],
        "qa_report_md": named_files["qa_report.md"],
        "counts": dict(status_counts),
        "status_counts": dict(status_counts),
        "exported_counts": dict(results["exported_counts"]),
        "s_rev": dict(s_rev_summary),
        "components": component_summary,
        "rejection_reasons": reason_rows,
        "rejection_reason_counts": reason_counts,
        "canonical_peptides": canonical_count,
        "canonical_peptide_clusters": canonical_count,
        "results": results,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def load_records_file(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    payload = load_json(path)
    if isinstance(payload, Mapping):
        records = payload.get("records", [])
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        records = list(payload)
    else:
        raise ValueError("records file must be a JSON array or an object with a 'records' array")
    if not records or not all(isinstance(item, Mapping) for item in records):
        raise ValueError("records must be a nonempty array of objects")
    return [dict(item) for item in records]


def load_paper_text_file(path: str | os.PathLike[str]) -> Any:
    text = Path(path).read_text(encoding="utf-8-sig")
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            return json.loads(text)
        except ValueError:
            return text
    return text


def _resolve_db(explicit: str | None) -> Path:
    value = explicit or os.environ.get("PEPFORGE_DB_PATH")
    if not value:
        raise SystemExit("error: pass --db or set PEPFORGE_DB_PATH")
    return Path(value)


def _resolve_contract(explicit: str | None) -> CompiledContract:
    return load_contract(explicit)


def _cmd_compile(args: argparse.Namespace) -> int:
    spec = _resolve_contract(args.contract)
    report = compile_contract(spec, _resolve_db(args.db), force=args.force)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    spec = _resolve_contract(args.contract)
    records = load_records_file(args.records)
    paper_text = load_paper_text_file(args.paper_text)
    results = [score_record(record, paper_text, spec) for record in records]
    report = {
        "rubric_version": RUBRIC_VERSION,
        "contract_sha256": spec.sha256,
        "thresholds": thresholds_dict(spec),
        "records": results,
        "summary": {
            "total": len(results),
            "verified": sum(1 for item in results if item["verified"]),
            "rejected": sum(1 for item in results if not item["verified"]),
            "mean_s_rev": round(sum(item["s_rev"] for item in results) / len(results), 6),
        },
    }
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    spec = _resolve_contract(args.contract)
    db_path = _resolve_db(args.db)
    records = load_records_file(args.records)
    paper_text = load_paper_text_file(args.paper_text)
    paper = load_json(args.paper) if args.paper else None
    connection = connect(db_path)
    try:
        results = [
            write_pending_record(connection, record, paper_text, spec, paper=paper, reviewer=args.reviewer)
            for record in records
        ]
    finally:
        connection.close()
    print(json.dumps({"count": len(results), "results": results}, indent=2, sort_keys=True))
    return 0


def _cmd_verdict(args: argparse.Namespace) -> int:
    spec = _resolve_contract(args.contract)
    connection = connect(_resolve_db(args.db))
    try:
        result = submit_review_verdict(
            connection, args.record_id, args.verdict, args.reviewer,
            notes=args.notes, contract=spec,
            paper_text=load_paper_text_file(args.paper_text) if args.paper_text else None,
        )
    finally:
        connection.close()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    connection = connect(_resolve_db(args.db), readonly=True)
    try:
        summary = list_paper_summary(connection, limit=args.limit)
        if args.canonical:
            summary["canonical_peptides"] = canonical_peptide_rows(connection, limit=args.limit)
    finally:
        connection.close()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    report = export_run_outputs(
        _resolve_db(args.db),
        args.export_dir,
        include_rejected=not args.exclude_rejected,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--contract", help="frozen contract.json (or PEPFORGE_CONTRACT_PATH)")
    parser.add_argument("--db", help="SQLite database path (or PEPFORGE_DB_PATH)")
    sub = parser.add_subparsers(dest="command", required=True)

    compile_parser = sub.add_parser("compile", help="compile contract.json into a new SQLite database")
    compile_parser.add_argument("--force", action="store_true", help="replace an existing database")
    compile_parser.set_defaults(func=_cmd_compile)

    score_parser = sub.add_parser("score", help="evaluate S_rev for a JSON records file")
    score_parser.add_argument("--records", required=True)
    score_parser.add_argument("--paper-text", required=True)
    score_parser.add_argument("--output")
    score_parser.set_defaults(func=_cmd_score)

    ingest_parser = sub.add_parser("ingest", help="store scored records as pending")
    ingest_parser.add_argument("--records", required=True)
    ingest_parser.add_argument("--paper-text", required=True)
    ingest_parser.add_argument("--paper", help="optional paper metadata JSON")
    ingest_parser.add_argument("--reviewer")
    ingest_parser.set_defaults(func=_cmd_ingest)

    verdict_parser = sub.add_parser("verdict", help="record a human review verdict")
    verdict_parser.add_argument("--record-id", required=True)
    verdict_parser.add_argument("--verdict", required=True, choices=[VERDICT_VERIFIED, VERDICT_REJECTED])
    verdict_parser.add_argument("--reviewer", required=True)
    verdict_parser.add_argument("--notes", default="")
    verdict_parser.add_argument("--paper-text")
    verdict_parser.set_defaults(func=_cmd_verdict)

    summary_parser = sub.add_parser("summary", help="summarize papers and optionally canonical peptides")
    summary_parser.add_argument("--limit", type=int, default=50)
    summary_parser.add_argument("--canonical", action="store_true")
    summary_parser.set_defaults(func=_cmd_summary)

    export_parser = sub.add_parser("export", help="write deterministic T5 CSV/JSON/QA exports")
    export_parser.add_argument("--export-dir", required=True)
    export_parser.add_argument(
        "--exclude-rejected",
        action="store_true",
        help="omit rejected rows from all_records.csv/experiment_records.csv",
    )
    export_parser.set_defaults(func=_cmd_export)
    return parser


def _normalize_global_flags(argv: Sequence[str]) -> list[str]:
    """Allow ``--contract``/``--db`` before or after the subcommand."""
    tokens = list(argv)
    extracted: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in {"--contract", "--db"} and index + 1 < len(tokens):
            extracted.extend([token, tokens[index + 1]])
            del tokens[index:index + 2]
            continue
        if token.startswith("--contract=") or token.startswith("--db="):
            extracted.append(token)
            tokens.pop(index)
            continue
        index += 1
    return extracted + tokens


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_normalize_global_flags(raw_argv))
    try:
        return int(args.func(args) or 0)
    except (ValueError, KeyError, FileNotFoundError, FileExistsError, sqlite3.Error) as error:
        print("error: %s" % error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
