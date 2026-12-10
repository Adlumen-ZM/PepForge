"""Shared host-only evaluation primitives for PepForge.

This module is intentionally dependency-light: it uses only the standard library
and falls back to deterministic pure-Python implementations for every optional
``[eval]`` package (PyYAML, numpy, scipy, sklearn, sqlglot).  All database access
is strictly read-only (``mode=ro`` SQLite URIs), and helpers never print or
serialize ``.env`` secret values.

Public entry point::

    python -m eval.common --run-dir runs/<experiment>/<run> [--json]
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import re
import sqlite3
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote as urlquote

__all__ = [
    "MISSINGNESS_TOKENS",
    "REPO_ROOT",
    "clamp",
    "convert_unit_value",
    "deep_merge",
    "extract_number",
    "first_present",
    "is_informative_value",
    "load_gold_records",
    "load_readonly_rows",
    "load_records_file",
    "load_run_bundle",
    "load_yaml",
    "mean",
    "median",
    "normalize_operator",
    "normalize_sequence",
    "normalize_text",
    "normalize_unit",
    "ols_fit",
    "ols_slope",
    "pearson_r",
    "quantile",
    "rankdata",
    "read_csv_rows",
    "read_json",
    "read_jsonl",
    "record_components",
    "record_field_value",
    "redact_payload",
    "redact_text",
    "roc_auc",
    "safe_div",
    "secret_values",
    "slug",
    "spearman_rho",
    "to_float",
    "to_int",
    "unit_dimension",
    "utc_now",
    "write_json_atomic",
    "write_text_atomic",
]

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Tokens that mean "the source did not report this".  ``none`` is deliberately
#: absent: it is an explicit statement of absence, not missing data.
MISSINGNESS_TOKENS: frozenset[str] = frozenset(
    {
        "null",
        "none_missing",
        "not_reported",
        "not reported",
        "not-reported",
        "nr",
        "nan",
        "unclear",
        "unknown",
        "not available",
        "not_available",
        "not applicable",
        "not_applicable",
        "n/a",
        "na",
        "tbd",
    }
)

#: Structural placeholders that are never informative regardless of configuration.
_STRUCTURAL_MISSING: frozenset[str] = frozenset({"", "-", "--", "?", "n.a.", "n.a"})

_OPERATOR_ALIASES: dict[str, str] = {
    "=": "eq",
    "==": "eq",
    "eq": "eq",
    "equals": "eq",
    "equal": "eq",
    "exact": "eq",
    "approx": "approx",
    "approximately": "approx",
    "~": "approx",
    "≈": "approx",
    "ca": "approx",
    "circa": "approx",
    "range": "approx",
    "between": "approx",
    "±": "approx",
    "<": "lt",
    "lt": "lt",
    "less_than": "lt",
    "<=": "le",
    "=<": "le",
    "≤": "le",
    "le": "le",
    "lte": "le",
    ">": "gt",
    "gt": "gt",
    "greater_than": "gt",
    ">=": "ge",
    "=>": "ge",
    "≥": "ge",
    "ge": "ge",
    "gte": "ge",
}

_AA_SEQUENCE_RE = re.compile(r"^[A-Z]+$")
_NUMBER_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_SEQUENCE_ANNOTATION_RE = re.compile(r"[\(\[]([^\)\]]{1,80})[\)\]]")


# ---------------------------------------------------------------------------
# Generic IO helpers
# ---------------------------------------------------------------------------


class _Missing:
    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<missing>"


_MISSING = _Missing()


def utc_now() -> str:
    """Return a second-resolution UTC timestamp (``...Z``)."""

    from datetime import datetime, timezone

    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def read_json(path: str | Path, default: Any = _MISSING) -> Any:
    """Read UTF-8 JSON; return ``default`` when absent and one was supplied."""

    target = Path(path)
    try:
        with target.open("r", encoding="utf-8-sig") as handle:
            return json.load(handle)
    except FileNotFoundError:
        if default is not _MISSING:
            return default
        raise
    except (OSError, ValueError) as error:
        if default is not _MISSING:
            return default
        raise ValueError(f"Cannot read JSON file {target}: {error}") from error


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read JSON Lines, skipping blank or malformed lines."""

    target = Path(path)
    if not target.is_file():
        return []
    events: list[dict[str, Any]] = []
    try:
        text = target.read_text(encoding="utf-8-sig")
    except OSError:
        return events
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, Mapping):
            events.append(dict(value))
    return events


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    """Read a CSV export as dictionaries (UTF-8 BOM tolerated)."""

    target = Path(path)
    if not target.is_file():
        return []
    try:
        with target.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            return [dict(row) for row in reader]
    except OSError:
        return []


def write_text_atomic(path: str | Path, text: str) -> Path:
    """Write UTF-8/LF text atomically via a sibling temp file."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    os.replace(temporary, target)
    return target


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    """Write deterministic UTF-8 JSON atomically."""

    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n"
    return write_text_atomic(path, text)


def deep_merge(base: Mapping[str, Any], delta: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings without mutating either input."""

    result: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in delta.items():
        if isinstance(result.get(key), Mapping) and isinstance(value, Mapping):
            result[str(key)] = deep_merge(result[key], value)  # type: ignore[arg-type]
        else:
            result[str(key)] = copy.deepcopy(value)
    return result


def as_mapping(value: Any) -> dict[str, Any]:
    """Coerce a mapping-like object to a plain ``dict`` (empty when impossible)."""

    if isinstance(value, Mapping):
        return dict(value)
    for attribute in ("model_dump", "dict", "raw"):
        method = getattr(value, attribute, None)
        if callable(method):
            try:
                dumped = method()
            except TypeError:
                continue
            if isinstance(dumped, Mapping):
                return dict(dumped)
        elif isinstance(method, Mapping):
            return dict(method)
    return {}


# ---------------------------------------------------------------------------
# Minimal YAML fallback (no PyYAML on the bare host)
# ---------------------------------------------------------------------------


class _AliasRef:
    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name


def _strip_yaml_comment(line: str) -> str:
    quote: str | None = None
    escaped = False
    for index, char in enumerate(line):
        if escaped:
            escaped = False
            continue
        if quote == '"' and char == "\\":
            escaped = True
            continue
        if quote:
            if char == quote:
                quote = None
            continue
        if char in {'"', "'"}:
            quote = char
        elif char == "#" and (index == 0 or line[index - 1].isspace()):
            return line[:index].rstrip()
    return line.rstrip()


def _split_top_level(text: str, separators: str = ",") -> list[str]:
    parts: list[str] = []
    depth = 0
    quote: str | None = None
    start = 0
    escaped = False
    for index, char in enumerate(text):
        if escaped:
            escaped = False
            continue
        if quote == '"' and char == "\\":
            escaped = True
            continue
        if quote:
            if char == quote:
                quote = None
            continue
        if char in {'"', "'"}:
            quote = char
        elif char in "[{(":
            depth += 1
        elif char in "]})":
            depth = max(0, depth - 1)
        elif char in separators and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return parts


def _split_yaml_key(text: str) -> tuple[str, str] | None:
    depth = 0
    quote: str | None = None
    escaped = False
    for index, char in enumerate(text):
        if escaped:
            escaped = False
            continue
        if quote == '"' and char == "\\":
            escaped = True
            continue
        if quote:
            if char == quote:
                quote = None
            continue
        if char in {'"', "'"}:
            quote = char
        elif char in "[{(":
            depth += 1
        elif char in "]})":
            depth = max(0, depth - 1)
        elif char == ":" and depth == 0:
            if index + 1 == len(text) or text[index + 1].isspace():
                key = text[:index].strip().strip("'\"")
                return key, text[index + 1 :].strip()
    return None


def _parse_yaml_scalar(text: str) -> Any:
    text = text.strip()
    if not text:
        return None
    if text.startswith("*"):
        return _AliasRef(text[1:].strip())
    if len(text) >= 2 and text[0] == text[-1] == "'":
        return text[1:-1].replace("''", "'")
    if len(text) >= 2 and text[0] == text[-1] == '"':
        try:
            return json.loads(text)
        except ValueError:
            return text[1:-1]
    lowered = text.lower()
    if lowered in {"null", "~"}:
        return None
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(part) for part in _split_top_level(inner)]
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1].strip()
        mapping: dict[str, Any] = {}
        if not inner:
            return mapping
        for part in _split_top_level(inner):
            pair = _split_yaml_key(part.strip())
            if pair is None:
                continue
            key, value = pair
            mapping[key] = _parse_yaml_scalar(value)
        return mapping
    if re.fullmatch(r"[+-]?\d+", text):
        try:
            return int(text)
        except ValueError:
            pass
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?", text):
        try:
            return float(text)
        except ValueError:
            pass
    return text


class _MiniYamlParser:
    """Indentation-based YAML subset parser used only when PyYAML is absent.

    Supports nested mappings/sequences, flow collections, quoted scalars,
    comments, anchors and aliases, which covers the PepForge menus and configs.
    """

    def __init__(self, text: str) -> None:
        self.lines: list[tuple[int, str]] = []
        for raw in text.splitlines():
            expanded = raw.replace("\t", "  ")
            stripped = _strip_yaml_comment(expanded)
            if not stripped.strip() or stripped.strip() in {"---", "..."}:
                continue
            indent = len(stripped) - len(stripped.lstrip(" "))
            self.lines.append((indent, stripped.strip()))
        self.index = 0
        self.anchors: dict[str, Any] = {}

    def parse(self) -> Any:
        if not self.lines:
            return None
        return self._parse_node(self.lines[0][0])

    def _is_sequence_line(self, content: str) -> bool:
        return content == "-" or content.startswith("- ")

    def _parse_node(self, indent: int) -> Any:
        if self.index >= len(self.lines):
            return None
        if self._is_sequence_line(self.lines[self.index][1]):
            return self._parse_sequence(self.lines[self.index][0])
        return self._parse_mapping(self.lines[self.index][0])

    def _parse_sequence(self, indent: int) -> list[Any]:
        items: list[Any] = []
        while self.index < len(self.lines):
            current_indent, content = self.lines[self.index]
            if current_indent != indent or not self._is_sequence_line(content):
                break
            item_text = content[1:].strip()
            self.index += 1
            if not item_text:
                if self.index < len(self.lines) and self.lines[self.index][0] > indent:
                    items.append(self._parse_node(self.lines[self.index][0]))
                else:
                    items.append(None)
                continue
            anchor: str | None = None
            if item_text.startswith("&"):
                head, _, tail = item_text.partition(" ")
                anchor = head[1:]
                item_text = tail.strip()
            pair = _split_yaml_key(item_text)
            if pair is not None:
                item: dict[str, Any] = {}
                first_key, rest = pair
                if rest:
                    value: Any = _parse_yaml_scalar(rest)
                elif self.index < len(self.lines) and self.lines[self.index][0] > indent + 1:
                    value = self._parse_node(self.lines[self.index][0])
                else:
                    value = None
                item[self._key(first_key)] = self._resolve(value)
                # Continuation keys of a sequence mapping item.
                continuation_indent = self.lines[self.index][0] if self.index < len(self.lines) else indent
                if (
                    self.index < len(self.lines)
                    and continuation_indent > indent
                    and not self._is_sequence_line(self.lines[self.index][1])
                ):
                    extra = self._parse_mapping(continuation_indent)
                    item.update(extra)
                items.append(self._resolve(item))
                if anchor:
                    self.anchors[anchor] = copy.deepcopy(self._resolve(item))
                continue
            value = _parse_yaml_scalar(item_text)
            items.append(self._resolve(value))
            if anchor:
                self.anchors[anchor] = copy.deepcopy(self._resolve(value))
        return items

    def _parse_mapping(self, indent: int) -> dict[str, Any]:
        mapping: dict[str, Any] = {}
        while self.index < len(self.lines):
            current_indent, content = self.lines[self.index]
            if current_indent != indent or self._is_sequence_line(content):
                break
            pair = _split_yaml_key(content)
            if pair is None:
                self.index += 1
                continue
            key, rest = pair
            self.index += 1
            anchor: str | None = None
            rest = rest.strip()
            if rest.startswith("&"):
                head, _, tail = rest.partition(" ")
                anchor = head[1:]
                rest = tail.strip()
            if rest:
                value: Any = _parse_yaml_scalar(rest)
            elif self.index < len(self.lines) and self.lines[self.index][0] > indent:
                value = self._parse_node(self.lines[self.index][0])
            else:
                value = None
            value = self._resolve(value)
            mapping[self._key(key)] = value
            if anchor:
                self.anchors[anchor] = copy.deepcopy(value)
        return mapping

    @staticmethod
    def _key(key: str) -> Any:
        if re.fullmatch(r"[+-]?\d+", key):
            return int(key)
        return key

    def _resolve(self, value: Any) -> Any:
        if isinstance(value, _AliasRef):
            if value.name in self.anchors:
                return copy.deepcopy(self.anchors[value.name])
            return None
        if isinstance(value, list):
            return [self._resolve(item) for item in value]
        if isinstance(value, dict):
            return {key: self._resolve(item) for key, item in value.items()}
        return value


def load_yaml(path: str | Path) -> Any:
    """Load YAML via PyYAML when available, else a deterministic subset parser."""

    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8-sig")
    except FileNotFoundError as error:
        raise ValueError(f"YAML file does not exist: {target}") from error
    except OSError as error:
        raise ValueError(f"Cannot read YAML file {target}: {error}") from error
    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError:
        return _MiniYamlParser(text).parse()
    try:
        return yaml.safe_load(text)
    except Exception as error:  # pragma: no cover - depends on PyYAML version
        raise ValueError(f"Invalid YAML in {target}: {error}") from error


# ---------------------------------------------------------------------------
# Scalar normalization and numeric coercion
# ---------------------------------------------------------------------------


def to_float(value: Any, default: float | None = None) -> float | None:
    """Coerce a finite scalar to ``float`` (booleans excluded)."""

    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, Mapping):
        for key in ("value", "numeric", "value_numeric", "metric_value"):
            if key in value:
                return to_float(value[key], default)
        return default
    else:
        match = _NUMBER_RE.search(str(value))
        if not match:
            return default
        try:
            number = float(match.group(0))
        except ValueError:
            return default
    if math.isnan(number) or math.isinf(number):
        return default
    return number


def extract_number(value: Any) -> float | None:
    """Alias of :func:`to_float` kept for readability in scoring code."""

    return to_float(value)


def to_int(value: Any, default: int | None = None) -> int | None:
    number = to_float(value)
    return default if number is None else int(number)


def first_present(mapping: Mapping[str, Any] | None, *keys: str, default: Any = None) -> Any:
    """Return the first non-empty value among ``keys``."""

    if not mapping:
        return default
    for key in keys:
        if key in mapping:
            value = mapping[key]
            if value not in (None, "", [], {}):
                return value
    return default


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if math.isnan(value):
        return low
    return max(low, min(high, value))


def safe_div(numerator: float, denominator: float, default: float | None = None) -> float | None:
    if denominator == 0 or denominator is None:
        return default
    return numerator / denominator


def mean(values: Iterable[float | None]) -> float | None:
    numbers = [float(value) for value in values if value is not None and not math.isnan(float(value))]
    return sum(numbers) / len(numbers) if numbers else None


def median(values: Iterable[float | None]) -> float | None:
    numbers = sorted(
        float(value) for value in values if value is not None and not math.isnan(float(value))
    )
    if not numbers:
        return None
    middle = len(numbers) // 2
    if len(numbers) % 2:
        return numbers[middle]
    return (numbers[middle - 1] + numbers[middle]) / 2.0


def quantile(values: Iterable[float | None], q: float) -> float | None:
    """Linear-interpolation quantile (numpy's default ``linear`` method)."""

    numbers = sorted(
        float(value) for value in values if value is not None and not math.isnan(float(value))
    )
    if not numbers:
        return None
    q = clamp(q)
    if len(numbers) == 1:
        return numbers[0]
    position = q * (len(numbers) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return numbers[lower]
    fraction = position - lower
    return numbers[lower] * (1.0 - fraction) + numbers[upper] * fraction


def slug(value: Any) -> str:
    """Lowercase alphanumeric token form used to compare entity/metric labels."""

    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).strip().casefold()
    text = text.replace("μ", "u").replace("µ", "u")
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text


def normalize_text(value: Any) -> str:
    """Case-folded, markup-free, whitespace-collapsed text."""

    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"<[^>]{1,400}>", " ", text)
    text = text.replace("\u00ad", "").replace("\u200b", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip().casefold()


def normalize_sequence(value: Any) -> str:
    """Return the uppercase one-letter residue core of a sequence string.

    Handles ``Ac-AKR-NH2``, ``akr``, ``AKR (amidation)`` and separators.
    """

    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).strip()
    text = _SEQUENCE_ANNOTATION_RE.sub(" ", text)
    text = re.sub(r"(?i)^\s*(?:ac|acetyl|h|d)[-_\s]+", "", text)
    text = re.sub(r"(?i)[-_\s]+(?:nh2|amide|amidation|oh)\s*$", "", text)
    core = re.sub(r"[^A-Za-z]", "", text).upper()
    return core if _AA_SEQUENCE_RE.match(core) else core


def normalize_operator(value: Any) -> str | None:
    """Canonicalize an operator to ``eq|lt|le|gt|ge|approx``."""

    if value is None:
        return None
    text = unicodedata.normalize("NFKC", str(value)).strip().casefold().replace(" ", "_")
    if text in _OPERATOR_ALIASES:
        return _OPERATOR_ALIASES[text]
    compact = text.replace("_", "")
    return _OPERATOR_ALIASES.get(compact)


#: Common interchange aliases used by DB exports and agent payloads.
RECORD_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "metric_value": ("value_canonical", "value_numeric", "metric_value", "value"),
    "metric_sd": ("metric_sd", "value_sd", "sd", "standard_deviation"),
    "metric_unit": ("metric_unit_canonical", "metric_unit", "unit", "units"),
    "metric_type": ("metric_name", "metric_type", "activity_label", "metric"),
    "value_op": ("value_op", "op", "operator"),
    "sequence_normalized": ("sequence_normalized", "sequence", "sequence_raw"),
    "sequence_raw": ("sequence_raw", "sequence"),
    "entity_name_raw": ("entity_name_raw", "entity_name", "entity_name_normalized"),
    "target_substrate": ("target_substrate", "target", "target_name", "target_entity"),
    "target_material_class": ("target_material_class", "target_class"),
    "assay_category": ("assay_category", "assay", "assay_type"),
    "validation_method": ("validation_method", "metric_name"),
    "peptide_concentration": ("peptide_concentration", "concentration", "dose"),
    "condition_ph": ("condition_ph", "ph"),
    "condition_temperature_c": ("condition_temperature_c", "temperature_c", "temperature"),
    "condition_buffer_or_medium": (
        "condition_buffer_or_medium",
        "buffer",
        "medium",
        "buffer_or_medium",
    ),
}

_COMPONENT_SOURCE_KEYS = (
    "components",
    "entity_components",
    "conditions",
    "core_conditions",
    "condition_fields",
    "context",
    "metadata",
)


def record_components(record: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten component/condition containers into ``slug -> value``."""

    components: dict[str, Any] = {}
    for source_key in _COMPONENT_SOURCE_KEYS:
        source = record.get(source_key)
        if isinstance(source, Mapping):
            for key, value in source.items():
                components.setdefault(slug(key), value)
        elif isinstance(source, Sequence) and not isinstance(source, (str, bytes, bytearray)):
            for item in source:
                if isinstance(item, Mapping):
                    name = first_present(
                        item,
                        "component_type",
                        "name",
                        "field",
                        "condition",
                        "type",
                        "key",
                        default=None,
                    )
                    if name is None:
                        continue
                    value = first_present(
                        item,
                        "component_value",
                        "value",
                        "text",
                        "condition_value",
                        "raw",
                        default=None,
                    )
                    if value is None:
                        status = first_present(item, "status", "missingness", default=None)
                        value = None if status is None else {"status": status}
                    components.setdefault(slug(name), value)
                elif isinstance(item, str) and "=" in item:
                    key, _, value = item.partition("=")
                    components.setdefault(slug(key), value.strip())
    return components


def record_field_value(record: Mapping[str, Any], field: str) -> Any:
    """Read a catalog field from an exported record or nested agent payload."""

    if not isinstance(record, Mapping):
        return None
    if field in record and record[field] is not None:
        return record[field]
    nested_payload = record.get("payload")
    if isinstance(nested_payload, Mapping):
        if field in nested_payload and nested_payload[field] is not None:
            return nested_payload[field]
    for alias in RECORD_FIELD_ALIASES.get(field, ()):  # canonical interchange columns
        if alias in record and record[alias] is not None:
            return record[alias]
        if isinstance(nested_payload, Mapping) and nested_payload.get(alias) is not None:
            return nested_payload[alias]
    components = record_components(record)
    component_key = slug(field)
    if component_key in components:
        return components[component_key]
    for alias in RECORD_FIELD_ALIASES.get(field, ()):
        if slug(alias) in components:
            return components[slug(alias)]
    for container_key in ("record", "fields", "values", "data", "annotation"):
        container = record.get(container_key)
        if isinstance(container, Mapping):
            value = record_field_value(container, field)
            if value is not None:
                return value
    return None


def normalize_unit(value: Any) -> str:
    """Normalize a unit symbol while preserving molar-case semantics."""

    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).strip()
    text = text.replace("μ", "u").replace("µ", "u")
    text = text.replace("·", "").replace("⋅", "").replace("*", "")
    text = re.sub(r"\s+", "", text)
    text = text.rstrip(".")
    text = re.sub(r"(?i)^per(?=[a-z])", "/", text)
    return text


def _as_text_token(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip().casefold()
    text = re.sub(r"[\s\-]+", "_", text)
    return text.strip("_")


_NORMALIZED_MISSING_TOKENS = frozenset(
    _as_text_token(token) for token in MISSINGNESS_TOKENS
)


def is_informative_value(
    val: Any,
    treat_missingness_tokens_as_null: bool = True,
    *,
    none_is_informative: bool = True,
) -> bool:
    """Return whether ``val`` carries reported information.

    ``None``, ``""``, ``"null"``, ``"not_reported"`` and ``"unclear"`` are never
    informative.  ``"none"`` is treated as explicitly reported absence when
    ``none_is_informative`` is true (pass ``False`` to treat it as missing).
    Structured missingness objects (``{"status": "not_reported"}``) are handled.
    """

    if val is None:
        return False
    if isinstance(val, Mapping):
        status = first_present(val, "status", "missingness", "state", default=None)
        if isinstance(status, str) and status.strip():
            status_token = _as_text_token(status)
            if status_token in {"database_null", "null"}:
                return False
            if treat_missingness_tokens_as_null and status_token in _NORMALIZED_MISSING_TOKENS:
                return False
        if "value" in val:
            inner = val.get("value")
            if inner is None or (isinstance(inner, str) and not inner.strip()):
                return False
            return is_informative_value(
                inner,
                treat_missingness_tokens_as_null,
                none_is_informative=none_is_informative,
            )
        values = [item for key, item in val.items() if key not in {"unit", "value_op", "status"}]
        return any(
            is_informative_value(
                item,
                treat_missingness_tokens_as_null,
                none_is_informative=none_is_informative,
            )
            for item in values
        )
    if isinstance(val, (list, tuple, set)):
        return any(
            is_informative_value(
                item,
                treat_missingness_tokens_as_null,
                none_is_informative=none_is_informative,
            )
            for item in val
        )
    if isinstance(val, bool):
        return True
    if isinstance(val, (int, float)):
        return not (isinstance(val, float) and (math.isnan(val) or math.isinf(val)))
    text = str(val).strip()
    if not text:
        return False
    token = _as_text_token(text)
    if token in _STRUCTURAL_MISSING:
        return False
    if token == "none":
        return bool(none_is_informative)
    if treat_missingness_tokens_as_null:
        if token in _NORMALIZED_MISSING_TOKENS:
            return False
        if token in {"-", "--"}:
            return False
    return True


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------

_SI_PREFIXES: dict[str, float] = {
    "a": 1e-18,
    "f": 1e-15,
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "c": 1e-2,
    "d": 1e-1,
    "": 1.0,
    "da": 1e1,
    "h": 1e2,
    "k": 1e3,
    "M": 1e6,
    "G": 1e9,
}

_MASS_PREFIXES: dict[str, float] = {
    "": 1.0,
    "f": 1e-15,
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "c": 1e-2,
    "d": 1e-1,
    "k": 1e3,
    "M": 1e6,
}

_VOLUME_PREFIXES: dict[str, float] = {
    "": 1.0,
    "f": 1e-15,
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "c": 1e-2,
    "d": 1e-1,
    "L": 1.0,
}

_PERCENT_UNITS = frozenset({"%", "percent", "pct", "percentage"})
_FRACTION_UNITS = frozenset({"fraction", "ratio"})
_COUNT_UNITS = frozenset({"count", "counts", "cells", "cfu", "au"})


def _unit_spec(unit: str) -> tuple[str, float] | None:
    """Return ``(dimension, factor_to_base)`` for a supported unit."""

    key = normalize_unit(unit)
    if not key:
        return None
    if key in _PERCENT_UNITS:
        return ("fraction", 0.01)
    if key in _FRACTION_UNITS:
        return ("fraction", 1.0)
    if key in _COUNT_UNITS:
        return ("count", 1.0)

    # Molar concentration (case-sensitive M).
    molar = re.fullmatch(r"([a-zA-Z]?)(M|molar)", key)
    if molar:
        prefix, suffix = molar.group(1), molar.group(2)
        if suffix == "molar":
            return ("molar", 1.0) if not prefix else None
        if prefix in _SI_PREFIXES:
            return ("molar", _SI_PREFIXES[prefix])
        return None
    mol_per_litre = re.fullmatch(r"([a-zA-Z]?)(?:mol|mole|moles)/(?:l|L)", key)
    if mol_per_litre:
        prefix = mol_per_litre.group(1)
        if prefix in _SI_PREFIXES:
            return ("molar", _SI_PREFIXES[prefix])
        return None

    # Mass concentration, e.g. ng/mL, ug/mL, mg/L, g/L, ng/dL.
    mass = re.fullmatch(r"([a-zA-Z]?)(g|gram|grams)/([a-zA-Z]?)(?:l|L|liter|litre)", key)
    if mass:
        mass_prefix, _, volume_prefix = mass.groups()
        if mass_prefix not in _MASS_PREFIXES or volume_prefix not in _VOLUME_PREFIXES:
            return None
        grams = _MASS_PREFIXES[mass_prefix]
        litres = _VOLUME_PREFIXES[volume_prefix]
        return ("mass_concentration", grams / litres)

    mass_molar = re.fullmatch(r"([a-zA-Z]?)(g|gram|grams)/(?:mol|mole)", key)
    if mass_molar and mass_molar.group(1) in _MASS_PREFIXES:
        return ("mass_per_mole", _MASS_PREFIXES[mass_molar.group(1)])

    return None


def unit_dimension(unit: Any) -> str | None:
    spec = _unit_spec(normalize_unit(unit))
    return spec[0] if spec else None


def _contract_unit_tables(
    contract: Any,
) -> tuple[dict[str, float], dict[str, str]]:
    if contract is None:
        return {}, {}
    raw: Any = contract
    for attribute in ("raw", "contract"):
        if hasattr(raw, attribute):
            raw = getattr(raw, attribute)
            break
    if isinstance(raw, (str, os.PathLike)):
        try:
            raw = read_json(raw, default={})
        except ValueError:
            raw = {}
    if not isinstance(raw, Mapping):
        raw = as_mapping(contract)
    factor_map: dict[str, float] = {}
    canonical: dict[str, str] = {}

    source = first_present(raw, "units", "unit_system", "unit_table", default={})
    if isinstance(source, Mapping):
        for symbol, value in source.items():
            key = normalize_unit(symbol)
            if not key:
                continue
            if isinstance(value, Mapping):
                factor = to_float(first_present(value, "factor", "multiplier"), 1.0)
                factor_map[key] = 1.0 if factor is None else factor
                target = first_present(value, "canonical_unit", "base", default=None)
                if target:
                    canonical[key] = str(target)
            else:
                factor = to_float(value, 1.0)
                factor_map[key] = 1.0 if factor is None else factor
    for alias_key in ("unit_factors", "base_units"):
        extra = raw.get(alias_key)
        if isinstance(extra, Mapping):
            for symbol, value in extra.items():
                key = normalize_unit(symbol)
                if key:
                    factor = to_float(value, 1.0)
                    factor_map.setdefault(key, 1.0 if factor is None else factor)
    for alias_key in ("canonical_units", "base_units"):
        extra = raw.get(alias_key)
        if isinstance(extra, Mapping):
            for symbol, value in extra.items():
                key = normalize_unit(symbol)
                if key:
                    canonical.setdefault(key, str(value))
    object_factors = getattr(contract, "unit_factors", None)
    if isinstance(object_factors, Mapping):
        for symbol, value in object_factors.items():
            factor = to_float(value, 1.0)
            if factor is not None:
                factor_map.setdefault(normalize_unit(symbol), factor)
    object_canonical = getattr(contract, "canonical_units", None)
    if isinstance(object_canonical, Mapping):
        for symbol, value in object_canonical.items():
            canonical.setdefault(normalize_unit(symbol), str(value))
    return factor_map, canonical


def convert_unit_value(
    value: Any,
    from_unit: Any,
    to_unit: Any,
    contract: Any = None,
) -> float | None:
    """Convert ``value`` between supported units, or return ``None``.

    Supports SI molar prefixes, mass concentrations (``ng/mL`` … ``g/L``),
    percent/fraction and contract-declared factors.  Conversion never guesses
    across dimensions (e.g. molar to mass concentration).
    """

    number = to_float(value)
    if number is None:
        return None
    source = normalize_unit(from_unit)
    target = normalize_unit(to_unit)
    if source == target:
        return number
    if not source or not target:
        return None

    factors, canonical = _contract_unit_tables(contract)
    if source in factors and target in factors:
        denominator = factors[target]
        if denominator:
            return number * factors[source] / denominator
    if source in canonical and target in canonical:
        if (
            normalize_unit(canonical[source]) == normalize_unit(canonical[target])
            and source in factors
            and target in factors
        ):
            source_factor = factors[source]
            target_factor = factors[target]
            if source_factor and target_factor:
                return number * source_factor / target_factor

    source_spec = _unit_spec(source)
    target_spec = _unit_spec(target)
    if source_spec is None or target_spec is None:
        return None
    if source_spec[0] != target_spec[0]:
        return None
    if target_spec[1] == 0:
        return None
    return number * source_spec[1] / target_spec[1]


# ---------------------------------------------------------------------------
# Pure-Python statistics (deterministic, no numpy/scipy requirement)
# ---------------------------------------------------------------------------


def _numeric_pairs(xs: Iterable[Any], ys: Iterable[Any]) -> tuple[list[float], list[float]]:
    x_values = list(xs)
    y_values = list(ys)
    paired_x: list[float] = []
    paired_y: list[float] = []
    for x_value, y_value in zip(x_values, y_values):
        x_number = to_float(x_value)
        y_number = to_float(y_value)
        if x_number is None or y_number is None:
            continue
        paired_x.append(x_number)
        paired_y.append(y_number)
    return paired_x, paired_y


def rankdata(values: Iterable[float]) -> list[float]:
    """Average-rank transform (ties receive the mean of their rank positions)."""

    numbers = [float(value) for value in values]
    order = sorted(range(len(numbers)), key=lambda index: numbers[index])
    ranks = [0.0] * len(numbers)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and numbers[order[end]] == numbers[order[index]]:
            end += 1
        average = (index + 1 + end) / 2.0
        for position in range(index, end):
            ranks[order[position]] = average
        index = end
    return ranks


def pearson_r(xs: Iterable[Any], ys: Iterable[Any]) -> float | None:
    """Pearson product-moment correlation; ``None`` for degenerate samples."""

    x_values, y_values = _numeric_pairs(xs, ys)
    count = len(x_values)
    if count < 2:
        return None
    mean_x = sum(x_values) / count
    mean_y = sum(y_values) / count
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_values, y_values))
    variance_x = sum((x - mean_x) ** 2 for x in x_values)
    variance_y = sum((y - mean_y) ** 2 for y in y_values)
    if variance_x <= 0.0 or variance_y <= 0.0:
        return None
    rho = covariance / math.sqrt(variance_x * variance_y)
    if math.isnan(rho) or math.isinf(rho):
        return None
    return max(-1.0, min(1.0, rho))


def spearman_rho(xs: Iterable[Any], ys: Iterable[Any]) -> float | None:
    """Tie-aware Spearman rank correlation (Pearson correlation of average ranks)."""

    x_values, y_values = _numeric_pairs(xs, ys)
    if len(x_values) < 2:
        return None
    return pearson_r(rankdata(x_values), rankdata(y_values))


def roc_auc(y_true: Iterable[Any], y_score: Iterable[Any]) -> float | None:
    """Exact tie-aware Mann-Whitney AUROC.

    Returns ``None`` when fewer than two scored samples or when only one class
    is present.
    """

    positives: list[float] = []
    negatives: list[float] = []
    for label, score in zip(list(y_true), list(y_score)):
        score_number = to_float(score)
        if score_number is None:
            continue
        true_value = to_float(label, default=None)
        if true_value is None:
            if isinstance(label, bool):
                true_value = 1.0 if label else 0.0
            elif isinstance(label, str):
                true_value = 1.0 if label.strip().casefold() in {"1", "true", "yes", "verified", "positive"} else 0.0
            else:
                continue
        if true_value > 0:
            positives.append(score_number)
        else:
            negatives.append(score_number)
    if not positives or not negatives:
        return None
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def ols_fit(xs: Iterable[Any], ys: Iterable[Any]) -> tuple[float, float] | None:
    """Ordinary least squares ``(intercept, slope)`` or ``None``."""

    x_values, y_values = _numeric_pairs(xs, ys)
    count = len(x_values)
    if count < 2:
        return None
    mean_x = sum(x_values) / count
    mean_y = sum(y_values) / count
    variance_x = sum((x - mean_x) ** 2 for x in x_values)
    if variance_x <= 0.0:
        return None
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_values, y_values))
    slope = covariance / variance_x
    intercept = mean_y - slope * mean_x
    if math.isnan(slope) or math.isinf(slope):
        return None
    return intercept, slope


def ols_slope(xs: Iterable[Any], ys: Iterable[Any]) -> float | None:
    """Ordinary least squares slope or ``None`` for degenerate samples."""

    fit = ols_fit(xs, ys)
    return None if fit is None else fit[1]


# ---------------------------------------------------------------------------
# Record loading
# ---------------------------------------------------------------------------


def _coerce_record_row(row: Mapping[str, Any]) -> dict[str, Any]:
    record = {str(key): value for key, value in row.items()}
    payload = record.get("payload")
    if payload is None and isinstance(record.get("payload_json"), str):
        try:
            parsed = json.loads(record["payload_json"] or "{}")
        except ValueError:
            parsed = None
        if isinstance(parsed, Mapping):
            payload = dict(parsed)
            record["payload"] = payload
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            record.setdefault(str(key), value)
    for numeric_key in (
        "value_numeric",
        "value_canonical",
        "value_low",
        "value_high",
        "metric_value",
        "metric_sd",
        "s_rev",
        "c_seq",
        "c_val",
        "c_cite",
        "c_comp",
        "quote_similarity",
        "publication_year",
    ):
        if numeric_key in record:
            number = to_float(record[numeric_key])
            if number is not None:
                record[numeric_key] = number
    if "metric_value" not in record:
        record["metric_value"] = first_present(
            record, "value_canonical", "value_numeric", default=None
        )
    if "metric_unit" not in record:
        record["metric_unit"] = first_present(
            record, "metric_unit_canonical", default=None
        )
    record["_value_op_normalized"] = normalize_operator(record.get("value_op"))
    return record


def _flatten_record_payload(payload: Any) -> list[dict[str, Any]]:
    """Flatten common record containers (``records``, ``papers[].records``)."""

    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
        return [dict(item) for item in payload if isinstance(item, Mapping)]
    if not isinstance(payload, Mapping):
        return []
    for key in ("records", "gold_records", "predictions", "items", "annotations", "data"):
        value = payload.get(key)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            records = [dict(item) for item in value if isinstance(item, Mapping)]
            if records:
                return records
    papers = payload.get("papers")
    if isinstance(papers, Sequence) and not isinstance(papers, (str, bytes, bytearray)):
        flattened: list[dict[str, Any]] = []
        for paper in papers:
            if not isinstance(paper, Mapping):
                continue
            paper_id = first_present(paper, "paper_id", "paperId", "id", default=None)
            nested = paper.get("records") or paper.get("gold_records")
            if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes, bytearray)):
                for item in nested:
                    if isinstance(item, Mapping):
                        record = dict(item)
                        if paper_id is not None:
                            record.setdefault("paper_id", paper_id)
                        flattened.append(record)
            else:
                flattened.append(dict(paper))
        if flattened:
            return flattened
    if payload and all(not isinstance(value, (Mapping, list)) for value in payload.values()):
        return [dict(payload)]
    if "record" in payload and isinstance(payload["record"], Mapping):
        return [dict(payload["record"])]
    return []


def load_records_file(path: str | Path) -> list[dict[str, Any]]:
    """Load JSON/JSONL/CSV predictions or gold records."""

    target = Path(path)
    suffix = target.suffix.casefold()
    if suffix == ".csv":
        rows = read_csv_rows(target)
        return [_coerce_record_row(row) for row in rows]
    if suffix in {".jsonl", ".ndjson"}:
        return [_coerce_record_row(row) for row in read_jsonl(target)]
    payload = read_json(target)
    return [_coerce_record_row(record) for record in _flatten_record_payload(payload)]


def load_gold_records(path: str | Path) -> list[dict[str, Any]]:
    """Alias of :func:`load_records_file` for host-only gold annotations."""

    return load_records_file(path)


# ---------------------------------------------------------------------------
# Read-only SQLite access and run bundles
# ---------------------------------------------------------------------------


def _readonly_connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(str(path))
    uri = "file:%s?mode=ro" % urlquote(path.as_posix(), safe="/:")
    connection = sqlite3.connect(uri, uri=True, timeout=30.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    return connection


def load_readonly_rows(
    db_path: str | Path,
    query: str,
    params: Sequence[Any] = (),
) -> list[dict[str, Any]]:
    """Run a single readonly SQL query against a run database.

    Raises ``ValueError`` for anything that is not a plain ``SELECT``/``WITH``
    statement, so evaluation code can never mutate a run database.
    """

    statement = query.strip().lstrip("(").strip()
    if not re.match(r"(?is)^(select|with)\b", statement):
        raise ValueError("only readonly SELECT/WITH queries are permitted")
    connection = _readonly_connect(db_path)
    try:
        rows = connection.execute(query, tuple(params)).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def _db_tables(db_path: str | Path) -> set[str]:
    try:
        rows = load_readonly_rows(
            db_path, "SELECT name FROM sqlite_master WHERE type IN ('table','view')"
        )
    except (OSError, ValueError, sqlite3.Error):
        return set()
    return {str(row.get("name")) for row in rows if row.get("name")}


def _db_rows(db_path: str | Path) -> dict[str, list[dict[str, Any]]]:
    tables = _db_tables(db_path)
    result: dict[str, list[dict[str, Any]]] = {
        "records": [],
        "papers": [],
        "review_logs": [],
        "components": [],
        "evidences": [],
    }
    queries = {
        "records": "SELECT * FROM paper_entity_records ORDER BY record_id",
        "papers": "SELECT * FROM papers ORDER BY paper_id",
        "review_logs": "SELECT * FROM review_logs ORDER BY created_at, review_id",
        "components": "SELECT * FROM entity_components ORDER BY record_id, component_index",
        "evidences": "SELECT * FROM evidences ORDER BY record_id, evidence_id",
    }
    table_names = {
        "records": "paper_entity_records",
        "papers": "papers",
        "review_logs": "review_logs",
        "components": "entity_components",
        "evidences": "evidences",
    }
    for key, query in queries.items():
        if table_names[key] not in tables:
            continue
        try:
            rows = load_readonly_rows(db_path, query)
        except (OSError, ValueError, sqlite3.Error):
            continue
        result[key] = [_coerce_record_row(row) if key == "records" else dict(row) for row in rows]
    return result


def _candidate_papers(candidates: Any) -> list[dict[str, Any]]:
    if not isinstance(candidates, Mapping):
        return []
    papers = candidates.get("papers")
    if isinstance(papers, Sequence) and not isinstance(papers, (str, bytes, bytearray)):
        return [dict(item) for item in papers if isinstance(item, Mapping)]
    return []


def _screened_papers(screened: Any) -> list[dict[str, Any]]:
    return _candidate_papers(screened)


def load_run_bundle(run_dir: Path, *, include_db: bool = False) -> dict[str, Any]:
    """Load every host-side artifact for one completed run.

    Reads ``run_meta.json``, ``resolved_config.json``, ``contract.json``,
    ``candidates.json``, ``screened.json``, ``traces/pipeline.jsonl`` and the
    ``exports/*`` files.  When exports are missing the verified/all record sets
    fall back to a strictly readonly ``pepforge.sqlite`` query.  Review logs are
    read from the database only when ``include_db`` is true or when exports are
    unavailable.
    """

    directory = Path(run_dir).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"run directory does not exist: {directory}")

    def _load(name: str, loader: Any, default: Any) -> tuple[Any, bool]:
        path = directory / name
        if not path.is_file():
            return default, False
        try:
            return loader(path), True
        except (OSError, ValueError):
            return default, False

    run_meta, has_meta = _load("run_meta.json", read_json, {})
    resolved_config, has_config = _load("resolved_config.json", read_json, {})
    contract, has_contract = _load("contract.json", read_json, {})
    candidates, has_candidates = _load("candidates.json", read_json, {})
    screened, has_screened = _load("screened.json", read_json, {})
    equals_json, has_results = _load("exports/results.json", read_json, {})

    verified_records, has_verified = _load(
        "exports/verified_records.csv", read_csv_rows, []
    )
    all_records, has_all = _load("exports/all_records.csv", read_csv_rows, [])
    trace_events = read_jsonl(directory / "traces" / "pipeline.jsonl")
    has_traces = bool(trace_events)

    run_meta = as_mapping(run_meta)
    resolved_config = as_mapping(resolved_config)
    contract = as_mapping(contract)
    candidates = as_mapping(candidates)
    screened = as_mapping(screened)
    results = as_mapping(equals_json)
    typed_verified = [_coerce_record_row(row) for row in verified_records]
    typed_all = [_coerce_record_row(row) for row in all_records]

    db_path: Path | None = None
    for candidate in (
        run_meta.get("database"),
        run_meta.get("db_path"),
        directory / "pepforge.sqlite",
    ):
        if candidate:
            path = Path(str(candidate))
            if not path.is_absolute():
                path = directory / path
            if path.is_file():
                db_path = path
                break

    db_payload: dict[str, list[dict[str, Any]]] = {
        "records": [],
        "papers": [],
        "review_logs": [],
        "components": [],
        "evidences": [],
    }
    needs_db = include_db or not (has_verified and has_all)
    db_records: list[dict[str, Any]] = []
    if db_path is not None and needs_db:
        db_payload = _db_rows(db_path)
        db_records = db_payload["records"]
    elif db_path is not None and (typed_verified or typed_all):
        # Flat CSV exports omit payload_json, so enrich exported rows from the
        # readonly database when it is available (never a write).
        try:
            db_records = [
                _coerce_record_row(row)
                for row in load_readonly_rows(
                    db_path, "SELECT * FROM paper_entity_records ORDER BY record_id"
                )
            ]
        except (OSError, ValueError, sqlite3.Error):
            db_records = []
        db_payload["records"] = db_records

    if db_records and (typed_verified or typed_all):
        by_record_id = {
            str(record.get("record_id")): record
            for record in db_records
            if record.get("record_id") is not None
        }
        for collection in (typed_verified, typed_all):
            for index, record in enumerate(collection):
                source = by_record_id.get(str(record.get("record_id")))
                if source is None:
                    continue
                merged = dict(source)
                merged.update(record)
                payload = source.get("payload")
                if isinstance(payload, Mapping):
                    merged["payload"] = payload
                    for key, value in payload.items():
                        merged.setdefault(str(key), value)
                collection[index] = merged

    if not typed_verified and db_payload["records"]:
        typed_verified = [
            record for record in db_payload["records"] if record.get("status") == "verified"
        ]
    if not typed_all and db_payload["records"]:
        typed_all = list(db_payload["records"])

    if not results and db_payload["records"]:
        counts = {
            status: sum(
                1 for record in db_payload["records"] if record.get("status") == status
            )
            for status in ("pending", "verified", "rejected")
        }
        counts["total"] = len(db_payload["records"])
        results = {"schema_version": 1, "source": "sqlite", "counts": counts}

    missing = [
        name
        for name, present in (
            ("run_meta.json", has_meta),
            ("resolved_config.json", has_config),
            ("contract.json", has_contract),
            ("candidates.json", has_candidates),
            ("screened.json", has_screened),
            ("traces/pipeline.jsonl", has_traces),
            ("exports/results.json", has_results),
            ("exports/verified_records.csv", has_verified),
            ("exports/all_records.csv", has_all),
        )
        if not present
    ]

    bundle: dict[str, Any] = {
        "run_dir": directory,
        "run_meta": run_meta,
        "resolved_config": resolved_config,
        "contract": contract,
        "candidates": candidates,
        "candidate_papers": _candidate_papers(candidates),
        "screened": screened,
        "screened_papers": _screened_papers(screened),
        "trace_events": trace_events,
        "verified_records": typed_verified,
        "all_records": typed_all,
        "results": results,
        "review_logs": db_payload["review_logs"],
        "db_papers": db_payload["papers"],
        "components": db_payload["components"],
        "evidences": db_payload["evidences"],
        "db_records": db_payload["records"],
        "db_path": db_path,
        "missing": missing,
        "sources": {
            "run_meta": "file" if has_meta else "missing",
            "resolved_config": "file" if has_config else "missing",
            "contract": "file" if has_contract else "missing",
            "candidates": "file" if has_candidates else "missing",
            "screened": "file" if has_screened else "missing",
            "pipeline": "file" if has_traces else "missing",
            "exports": "file" if (has_verified or has_all) else ("sqlite" if db_payload["records"] else "missing"),
        },
    }
    return bundle


# ---------------------------------------------------------------------------
# Secret hygiene
# ---------------------------------------------------------------------------

_SECRET_ENV_NAME_RE = re.compile(r"(?i)(?:key|token|secret|password|passwd|credential|auth)")
_SECRET_PLACEHOLDER = "***REDACTED***"


def secret_values(env_path: str | Path | None = None) -> tuple[str, ...]:
    """Collect secret values for redaction without ever printing them.

    Reads ``.env`` (skipping comments) plus sensitive process-environment
    variables.  Only values of at least six characters are retained, which
    avoids masking ordinary words.
    """

    values: set[str] = set()

    def _add(name: str, value: str | None) -> None:
        if not value or len(value) < 6:
            return
        if not _SECRET_ENV_NAME_RE.search(name):
            return
        values.add(value.strip())

    candidate = Path(env_path) if env_path is not None else REPO_ROOT / ".env"
    try:
        lines = candidate.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, _, value = stripped.partition("=")
        name = name.strip()
        value = value.strip().strip("'\"")
        _add(name, value)
    for name, value in os.environ.items():
        _add(name, value)
    return tuple(sorted(values))


def redact_text(text: Any, secrets: Sequence[str] = ()) -> str:
    """Replace known secret values in ``text`` with a fixed placeholder."""

    rendered = "" if text is None else str(text)
    for secret in secrets:
        if secret:
            rendered = rendered.replace(secret, _SECRET_PLACEHOLDER)
    return rendered


def redact_payload(value: Any, secrets: Sequence[str] = ()) -> Any:
    """Recursively redact secrets from JSON-like payloads."""

    if isinstance(value, str):
        return redact_text(value, secrets)
    if isinstance(value, Mapping):
        return {str(key): redact_payload(item, secrets) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_payload(item, secrets) for item in value]
    return value


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> Any:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m eval.common",
        description="Inspect a PepForge run bundle without touching the database.",
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed run directory.")
    parser.add_argument(
        "--include-db",
        action="store_true",
        help="Also load readonly review logs and component rows.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for :mod:`eval.common`."""

    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        bundle = load_run_bundle(args.run_dir, include_db=bool(args.include_db))
    except (OSError, ValueError) as error:
        parser.error(str(error))
        return 2
    summary = {
        "run_dir": str(bundle["run_dir"]),
        "run_id": bundle["run_meta"].get("run_id"),
        "status": bundle["run_meta"].get("status"),
        "missing": bundle["missing"],
        "sources": bundle["sources"],
        "n_candidates": len(bundle["candidate_papers"]),
        "n_screened": len(bundle["screened_papers"]),
        "n_trace_events": len(bundle["trace_events"]),
        "n_verified": len(bundle["verified_records"]),
        "n_all": len(bundle["all_records"]),
        "db_path": str(bundle["db_path"]) if bundle["db_path"] else None,
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(f"Run: {summary['run_dir']}")
        print(f"Status: {summary['status'] or 'unknown'}")
        print(
            "Records: %d verified / %d exported"
            % (summary["n_verified"], summary["n_all"])
        )
        print(f"Candidates: {summary['n_candidates']} (screened {summary['n_screened']})")
        print(f"Trace events: {summary['n_trace_events']}")
        print(f"Missing artifacts: {', '.join(summary['missing']) or 'none'}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
