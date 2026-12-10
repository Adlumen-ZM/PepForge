"""Field-importance diagnostics for PepForge (host-only, layer 2 + layer 3).

The module measures per-field coverage, normalized entropy, effective
information (``I_eff``), SQL query utility (layer 3A) and downstream ML
permutation utility (layer 3B), then classifies fields into actionable
diagnostics.

``sqlglot`` is used for AST-level SQL column extraction when installed; a
deterministic regex extractor is the fallback.  ``sklearn``/``lightgbm`` are
optional for permutation importance; pure-Python ridge and boosted-stump models
reproduce the same contract deterministically without them.

CLI::

    python -m eval.eval_field_importance --run-dir runs/<experiment>/<run> --json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable

from eval.common import (
    REPO_ROOT,
    as_mapping,
    clamp,
    first_present,
    is_informative_value,
    load_run_bundle,
    load_yaml,
    mean,
    median,
    quantile,
    record_field_value,
    safe_div,
    slug,
    to_float,
    to_int,
)

__all__ = [
    "DEFAULT_CATALOG_PATH",
    "DEFAULT_TIER_WEIGHTS",
    "classify_field_diagnostics",
    "compute_coverage_and_wic",
    "compute_ml_permutation_utility",
    "compute_normalized_entropy",
    "compute_sql_query_utility",
    "load_menu_catalog",
]

DEFAULT_CATALOG_PATH = REPO_ROOT / "skills" / "pepforge" / "menus" / "menu_catalog.yaml"
DEFAULT_TIER_WEIGHTS: dict[int, float] = {1: 1.0, 2: 0.6, 3: 0.3}

_DEFAULT_SPEC: dict[str, Any] = {
    "tier": 3,
    "weight": 0.3,
    "field_type": "free_text",
    "ncns_role": None,
    "enum": (),
}

#: Interchange/DB column aliases used when a SQL query refers to schema columns
#: rather than catalog field names.
SQL_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "paper_id": ("paper_id", "paperid", "doi", "pmid", "pmcid"),
    "doi": ("doi", "paper_doi"),
    "pmid": ("pmid", "pubmed_id"),
    "title": ("title",),
    "journal_title": ("journal_title", "journal"),
    "publication_year": ("publication_year", "year"),
    "entity_name_raw": ("entity_name_raw", "entity_name", "entity_name_normalized"),
    "entity_role": ("entity_role",),
    "sequence_status": ("sequence_status",),
    "sequence_raw": ("sequence_raw",),
    "sequence_normalized": (
        "sequence_normalized",
        "sequence",
        "peptide_sequence",
        "sequence_text",
    ),
    "sequence_length": ("sequence_length", "length"),
    "entity_type": ("entity_type",),
    "modification_category": ("modification_category", "modification_signature"),
    "assay_category": ("assay_category", "assay", "assay_type"),
    "validation_method": ("validation_method", "validation_method_raw", "method"),
    "metric_type": ("metric_type", "metric_name", "activity_label", "metric"),
    "value_op": ("value_op", "op", "operator"),
    "metric_value": (
        "metric_value",
        "value_canonical",
        "value_numeric",
        "value_low",
        "value_high",
        "value_raw",
        "value",
    ),
    "metric_unit": (
        "metric_unit",
        "metric_unit_canonical",
        "unit",
        "units",
    ),
    "metric_sd": ("metric_sd", "value_sd", "sd"),
    "qualitative_outcome": ("qualitative_outcome", "outcome"),
    "peptide_concentration": (
        "peptide_concentration",
        "concentration",
        "dose",
        "peptide_concentration_value",
    ),
    "target_material_class": ("target_material_class", "target_class"),
    "target_substrate": (
        "target_substrate",
        "target",
        "target_name",
        "target_entity",
        "substrate",
    ),
    "condition_ph": ("condition_ph", "ph"),
    "condition_temperature_c": (
        "condition_temperature_c",
        "temperature_c",
        "temperature",
    ),
    "condition_buffer_or_medium": (
        "condition_buffer_or_medium",
        "buffer",
        "medium",
        "buffer_or_medium",
    ),
    "control_type": ("control_type", "control"),
    "evidence_level": ("evidence_level",),
    "section_path": ("section_path",),
    "quote_snippet": ("quote_snippet", "quote", "evidence_quote"),
    "page_no": ("page_no", "page_ref", "page"),
    "table_ref": ("table_ref", "table"),
    "figure_ref": ("figure_ref", "figure"),
}

_CONTINUOUS_FIELD_TYPES = frozenset(
    {"numeric_continuous", "numeric_discrete", "numeric", "integer", "float", "structured"}
)


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


def load_menu_catalog(catalog_path: str | Path = DEFAULT_CATALOG_PATH) -> dict[str, Any]:
    """Load the atomic field menu catalog.

    Returns ``fields`` (tier, weight, field_type, ncns_role, enum, description),
    policy tier weights, controlled vocabularies and missingness codes.  Weight
    follows the tier policy (Tier 1 = 1.0, Tier 2 = 0.6, Tier 3 = 0.3).
    """

    path = Path(catalog_path)
    raw = load_yaml(path)
    if not isinstance(raw, Mapping):
        raise ValueError(f"menu catalog must be a mapping: {path}")
    policies = as_mapping(raw.get("policies"))
    tiers_raw = as_mapping(policies.get("tiers"))
    tier_weights: dict[int, float] = dict(DEFAULT_TIER_WEIGHTS)
    tier_meanings: dict[int, str] = {}
    for tier_key, tier_spec in tiers_raw.items():
        tier = to_int(tier_key)
        if tier is None:
            continue
        spec = as_mapping(tier_spec)
        weight = to_float(spec.get("weight"), DEFAULT_TIER_WEIGHTS.get(tier, 0.3))
        tier_weights[tier] = 0.3 if weight is None else weight
        if spec.get("meaning") is not None:
            tier_meanings[tier] = str(spec["meaning"])

    enums_raw = as_mapping(raw.get("enums"))
    enums = {
        str(name): [str(item) for item in values]
        for name, values in enums_raw.items()
        if isinstance(values, Sequence) and not isinstance(values, (str, bytes))
    }
    missingness = as_mapping(policies.get("missingness"))
    missingness_codes = [
        str(item)
        for item in (missingness.get("codes") or ["not_reported", "none", "unclear"])
    ]

    fields: dict[str, dict[str, Any]] = {}
    for name, spec_raw in as_mapping(raw.get("fields")).items():
        spec = as_mapping(spec_raw)
        tier = to_int(spec.get("tier"), 3) or 3
        declared_weight = to_float(spec.get("weight"))
        weight = tier_weights.get(tier, declared_weight if declared_weight is not None else 0.3)
        enum_values = spec.get("enum")
        if not isinstance(enum_values, Sequence) or isinstance(enum_values, (str, bytes)):
            enum_values = ()
        fields[str(name)] = {
            "name": str(name),
            "tier": tier,
            "weight": weight,
            "declared_weight": declared_weight,
            "field_type": str(spec.get("field_type") or "free_text"),
            "ncns_role": (
                None if spec.get("ncns_role") in (None, "") else str(spec.get("ncns_role"))
            ),
            "enum": tuple(str(item) for item in enum_values),
            "format": str(spec.get("format") or ""),
            "description": str(spec.get("description") or ""),
        }

    return {
        "catalog_id": str(raw.get("catalog_id") or path.stem),
        "version": str(raw.get("version") or ""),
        "description": str(raw.get("description") or ""),
        "catalog_path": str(path),
        "fields": fields,
        "field_names": list(fields),
        "tiers": {tier: {"weight": weight, "meaning": tier_meanings.get(tier, "")} for tier, weight in sorted(tier_weights.items())},
        "tier_weights": tier_weights,
        "enums": enums,
        "missingness_codes": missingness_codes,
    }


def _catalog_field(catalog: Mapping[str, Any], field: str) -> dict[str, Any]:
    fields = as_mapping(catalog.get("fields"))
    spec = fields.get(field)
    if isinstance(spec, Mapping):
        return dict(spec)
    return {**_DEFAULT_SPEC, "name": field}


def _resolve_fields(fields: Any, catalog: Mapping[str, Any]) -> list[str]:
    catalog_fields = as_mapping(catalog.get("fields"))
    if fields is None:
        return list(catalog_fields)
    if isinstance(fields, Mapping):
        resolved: list[str] = []
        for key, value in fields.items():
            candidate = value if isinstance(value, str) and value in catalog_fields else key
            if str(candidate) not in resolved:
                resolved.append(str(candidate))
        return resolved
    return [str(field) for field in fields]


def _as_records(records: Any) -> list[dict[str, Any]]:
    if isinstance(records, Mapping):
        for key in ("verified_records", "all_records", "records", "record_rows"):
            value = records.get(key)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                return [dict(item) for item in value if isinstance(item, Mapping)]
        return []
    if isinstance(records, Sequence) and not isinstance(records, (str, bytes)):
        return [dict(item) for item in records if isinstance(item, Mapping)]
    return []


# ---------------------------------------------------------------------------
# Layer 2: coverage / WIC / entropy
# ---------------------------------------------------------------------------


def compute_coverage_and_wic(
    records: Any,
    fields: Any,
    catalog: Mapping[str, Any],
) -> dict[str, Any]:
    """Per-field coverage ``Cov(f)`` and whole-table weighted information coverage.

    ``Cov(f)`` is the fraction of records carrying an informative (non-missing)
    value.  ``WIC = sum(w_f * Cov(f)) / sum(w_f)`` over the evaluated fields.
    """

    rows = _as_records(records)
    field_list = _resolve_fields(fields, catalog)
    record_count = len(rows)
    per_field: dict[str, dict[str, Any]] = {}
    total_weight = 0.0
    weighted_coverage = 0.0
    for field in field_list:
        spec = _catalog_field(catalog, field)
        informative = 0
        for record in rows:
            value = record_field_value(record, field)
            if is_informative_value(value):
                informative += 1
        coverage = safe_div(informative, record_count, default=0.0) or 0.0
        weight = to_float(spec.get("weight"), 0.3) or 0.3
        total_weight += weight
        weighted_coverage += weight * coverage
        per_field[field] = {
            "field": field,
            "coverage": coverage,
            "n_records": record_count,
            "n_informative": informative,
            "tier": to_int(spec.get("tier"), 3),
            "weight": weight,
            "field_type": spec.get("field_type"),
            "ncns_role": spec.get("ncns_role"),
        }
    coverages = [row["coverage"] for row in per_field.values()]
    return {
        "n_records": record_count,
        "n_fields": len(field_list),
        "fields": per_field,
        "mean_coverage": mean(coverages),
        "total_weight": total_weight,
        "wic": safe_div(weighted_coverage, total_weight),
        "weighted_information_coverage": safe_div(weighted_coverage, total_weight),
    }


def _categorical_token(value: Any, enum_values: Sequence[str]) -> str:
    if isinstance(value, Mapping):
        value = first_present(value, "value", "text", "normalized", default=value)
    if isinstance(value, bool):
        return "true" if value else "false"
    token = slug(value)
    if not enum_values:
        return token
    for enum_value in enum_values:
        if slug(enum_value) == token:
            return slug(enum_value)
    return token


def _entropy_from_counts(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counts:
        if count <= 0:
            continue
        probability = count / total
        entropy -= probability * math.log2(probability)
    return entropy


def _fd_bin_count(values: Sequence[float], max_bins: int) -> int:
    if len(values) < 2:
        return 0
    q1 = quantile(values, 0.25)
    q3 = quantile(values, 0.75)
    if q1 is None or q3 is None:
        return 0
    interquartile = q3 - q1
    minimum = min(values)
    maximum = max(values)
    span = maximum - minimum
    if interquartile <= 0 or span <= 0:
        return 0
    width = 2.0 * interquartile * (len(values) ** (-1.0 / 3.0))
    if width <= 0:
        return 0
    bins = int(math.ceil(span / width))
    return max(2, min(int(max_bins), bins))


def _equal_width_counts(values: Sequence[float], bins: int) -> tuple[list[int], list[float], int]:
    minimum = min(values)
    maximum = max(values)
    if bins < 2 or maximum <= minimum:
        return [len(values)], [minimum, maximum], 1
    width = (maximum - minimum) / bins
    edges = [minimum + width * index for index in range(bins + 1)]
    counts = [0] * bins
    for value in values:
        position = int((value - minimum) / width) if width > 0 else 0
        position = max(0, min(bins - 1, position))
        counts[position] += 1
    used = sum(1 for count in counts if count > 0)
    return counts, edges, used


def _quantile_bin_counts(values: Sequence[float], bins: int) -> tuple[list[int], list[float], int]:
    if bins < 2:
        minimum = min(values)
        maximum = max(values)
        return [len(values)], [minimum, maximum], 1
    edges = sorted(
        {
            float(quantile(values, index / bins))
            for index in range(bins + 1)
            if quantile(values, index / bins) is not None
        }
    )
    if len(edges) < 2:
        return [len(values)], list(edges), 1
    counts = [0] * (len(edges) - 1)
    for value in values:
        position = bisect_right(edges, value) - 1
        if value >= edges[-1]:
            position = len(edges) - 2
        position = max(0, min(len(edges) - 2, position))
        counts[position] += 1
    used = sum(1 for count in counts if count > 0)
    return counts, edges, used


def _compute_field_entropy(values: Sequence[Any], spec: Mapping[str, Any], bins: int) -> dict[str, Any]:
    field_type = str(spec.get("field_type") or "free_text")
    enum_values = spec.get("enum") or ()
    informative_values = [value for value in values if is_informative_value(value)]
    n_informative = len(informative_values)
    if n_informative < 2:
        return {
            "n_informative": n_informative,
            "n_unique": len({_categorical_token(value, enum_values) for value in informative_values}),
            "h_norm": 0.0,
            "binning": None,
            "bins_used": 0,
            "transform": None,
            "entropy_bits": 0.0,
        }

    numeric_values = [
        number
        for number in (to_float(value) for value in informative_values)
        if number is not None
    ]
    is_continuous = field_type in _CONTINUOUS_FIELD_TYPES
    if not is_continuous and field_type not in {"categorical", "identifier", "free_text"}:
        is_continuous = len(numeric_values) >= max(2, int(0.8 * n_informative))
    if is_continuous and len(numeric_values) >= 2:
        unique_count = len(set(numeric_values))
        if unique_count <= 1:
            return {
                "n_informative": n_informative,
                "n_unique": unique_count,
                "h_norm": 0.0,
                "binning": "numeric",
                "bins_used": 1,
                "transform": "linear",
                "entropy_bits": 0.0,
            }
        positive = all(number > 0 for number in numeric_values)
        minimum, maximum = min(numeric_values), max(numeric_values)
        transform = "log10" if positive and maximum / minimum >= 10.0 else "linear"
        transformed = (
            [math.log10(number) for number in numeric_values] if transform == "log10" else list(numeric_values)
        )
        fd_bins = _fd_bin_count(transformed, bins)
        if fd_bins >= 2:
            binning = "freedman_diaconis"
            counts, edges, used = _equal_width_counts(transformed, fd_bins)
        else:
            binning = "quantile"
            counts, edges, used = _quantile_bin_counts(
                transformed, min(int(bins), max(2, unique_count))
            )
        entropy_bits = _entropy_from_counts(counts)
        h_norm = clamp(entropy_bits / math.log2(used)) if used >= 2 else 0.0
        return {
            "n_informative": n_informative,
            "n_unique": unique_count,
            "h_norm": h_norm,
            "binning": binning,
            "bins_used": used,
            "bin_edges": edges,
            "transform": transform,
            "entropy_bits": entropy_bits,
        }

    tokens = [_categorical_token(value, enum_values) for value in informative_values]
    counts_by_token = Counter(tokens)
    unique_count = len(counts_by_token)
    if unique_count <= 1:
        return {
            "n_informative": n_informative,
            "n_unique": unique_count,
            "h_norm": 0.0,
            "binning": "categorical",
            "bins_used": unique_count,
            "transform": None,
            "entropy_bits": 0.0,
        }
    entropy_bits = _entropy_from_counts(list(counts_by_token.values()))
    h_norm = clamp(entropy_bits / math.log2(unique_count))
    return {
        "n_informative": n_informative,
        "n_unique": unique_count,
        "h_norm": h_norm,
        "binning": "categorical",
        "bins_used": unique_count,
        "transform": None,
        "entropy_bits": entropy_bits,
    }


def compute_normalized_entropy(
    records: Any,
    fields: Any,
    catalog: Mapping[str, Any],
    bins: int = 10,
) -> dict[str, Any]:
    """Normalized entropy and effective information per field.

    Entropy is computed only over non-null informative values.  Fields with fewer
    than two informative values or fewer than two distinct values score 0.
    Continuous values are ``log10`` transformed when strictly positive and
    spanning at least 10x, then Freedman–Diaconis (clamped ``2..bins``) or
    equal-frequency quantile bins are used.  ``I_eff(f) = Cov(f) * H_norm(f)``.
    """

    rows = _as_records(records)
    field_list = _resolve_fields(fields, catalog)
    max_bins = max(2, int(bins))
    coverage = compute_coverage_and_wic(rows, field_list, catalog)
    per_field: dict[str, dict[str, Any]] = {}
    for field in field_list:
        spec = _catalog_field(catalog, field)
        values = [record_field_value(record, field) for record in rows]
        entropy_row = _compute_field_entropy(values, spec, max_bins)
        cov = to_float(coverage["fields"].get(field, {}).get("coverage"), 0.0) or 0.0
        h_norm = clamp(float(entropy_row["h_norm"]))
        per_field[field] = {
            "field": field,
            "coverage": cov,
            "h_norm": h_norm,
            "i_eff": cov * h_norm,
            "tier": to_int(spec.get("tier"), 3),
            "weight": to_float(spec.get("weight"), 0.3),
            "field_type": spec.get("field_type"),
            **entropy_row,
        }
    return {
        "n_records": len(rows),
        "n_fields": len(field_list),
        "bins": max_bins,
        "fields": per_field,
        "mean_h_norm": mean(row["h_norm"] for row in per_field.values()),
        "mean_i_eff": mean(row["i_eff"] for row in per_field.values()),
        "wic": coverage["wic"],
    }


# ---------------------------------------------------------------------------
# Layer 3A: SQL query utility
# ---------------------------------------------------------------------------


def _candidate_fields(candidate_fields: Any) -> list[str]:
    if candidate_fields is None:
        return []
    if isinstance(candidate_fields, Mapping):
        resolved: list[str] = []
        for key, value in candidate_fields.items():
            candidate = value if isinstance(value, str) else key
            if str(candidate) not in resolved:
                resolved.append(str(candidate))
            if isinstance(value, str) and key not in resolved:
                resolved.append(str(key))
        return resolved
    return [str(field) for field in candidate_fields]


def _alias_index(candidate_fields: Sequence[str]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for field in candidate_fields:
        aliases = {field.casefold(), slug(field)}
        aliases.update(alias.casefold() for alias in SQL_FIELD_ALIASES.get(field, ()))
        aliases.update(slug(alias) for alias in SQL_FIELD_ALIASES.get(field, ()))
        for alias in aliases:
            if not alias:
                continue
            index.setdefault(alias, set()).add(field)
    return index


def _sql_text(query: Any) -> tuple[str, bool, list[str]]:
    if isinstance(query, str):
        return query, bool(query.strip()), []
    if isinstance(query, Mapping):
        sql = first_present(
            query, "sql", "query", "statement", "text", "sql_text", default=""
        )
        success_value = first_present(query, "success", "valid", "ok", default=None)
        success = True if success_value is None else bool(success_value)
        hints = first_present(
            query,
            "referenced_fields",
            "field_hints",
            "fields",
            "referenced_columns",
            "columns",
            default=[],
        )
        hint_fields: list[str] = []
        if isinstance(hints, Mapping):
            hint_fields = [str(key) for key in hints]
        elif isinstance(hints, Sequence) and not isinstance(hints, (str, bytes)):
            for hint in hints:
                if isinstance(hint, Mapping):
                    name = first_present(hint, "field", "name", "column", default=None)
                    if name is not None:
                        hint_fields.append(str(name))
                elif hint is not None:
                    hint_fields.append(str(hint))
        elif isinstance(hints, str):
            hint_fields = [part.strip() for part in hints.split(",") if part.strip()]
        return str(sql or ""), success, hint_fields
    return "", False, []


def _component_type_literals_regex(sql: str) -> set[str]:
    literals: set[str] = set()
    patterns = (
        (r"component_type\s*=\s*'([^']+)'", True),
        (r'component_type\s*=\s*"([^"]+)"', True),
        (r"component_type\s+in\s*\(([^)]*)\)", False),
    )
    for pattern, direct in patterns:
        for match in re.finditer(pattern, sql, re.IGNORECASE):
            payload = match.group(1)
            if direct:
                token = payload.strip()
                if token:
                    literals.add(token)
                continue
            for token in re.findall(r"['\"]([^'\"]+)['\"]", payload):
                literals.add(token)
    return literals


def _map_literals_to_fields(
    literals: Sequence[str], alias_index: Mapping[str, set[str]]
) -> set[str]:
    resolved: set[str] = set()
    for literal in literals:
        token = slug(literal)
        if token in alias_index:
            resolved.update(alias_index[token])
    return resolved


def _ast_extract(
    sql: str, alias_index: Mapping[str, set[str]]
) -> tuple[set[str], set[str], set[str]] | None:
    """Return ``(fields, unresolved_identifiers, component_literals)`` or ``None``."""

    try:
        import sqlglot  # type: ignore[import-not-found]
        from sqlglot import exp  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        trees = sqlglot.parse(sql, read="sqlite")
    except Exception:
        return None
    identifiers: set[str] = set()
    literals: set[str] = set()
    for tree in trees:
        if tree is None:
            continue
        try:
            columns = list(tree.find_all(exp.Column))
        except Exception:
            return None
        for column in columns:
            name = getattr(column, "name", None)
            if name:
                identifiers.add(str(name))
        try:
            equals_nodes = list(tree.find_all(exp.EQ))
        except Exception:
            equals_nodes = []
        for node in equals_nodes:
            left = getattr(node, "left", None)
            right = getattr(node, "right", None)
            left_name = getattr(left, "name", None) if left is not None else None
            if left_name and slug(str(left_name)) == "component_type":
                value = getattr(right, "this", None)
                is_string = getattr(right, "is_string", False)
                if value is not None and (is_string or isinstance(value, str)):
                    literals.add(str(value))
        try:
            in_nodes = list(tree.find_all(exp.In))
        except Exception:
            in_nodes = []
        for node in in_nodes:
            left = getattr(node, "this", None)
            left_name = getattr(left, "name", None) if left is not None else None
            if not left_name or slug(str(left_name)) != "component_type":
                continue
            expressions = getattr(node, "expressions", []) or []
            for expression in expressions:
                value = getattr(expression, "this", None)
                is_string = getattr(expression, "is_string", False)
                if value is not None and (is_string or isinstance(value, str)):
                    literals.add(str(value))
    resolved: set[str] = set()
    unresolved: set[str] = set()
    for identifier in identifiers:
        key = slug(identifier)
        if key in alias_index:
            resolved.update(alias_index[key])
        else:
            unresolved.add(identifier)
    return resolved, unresolved, literals


def _regex_extract(
    sql: str, alias_index: Mapping[str, set[str]]
) -> tuple[set[str], set[str], set[str]]:
    without_comments = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    without_comments = re.sub(r"--[^\n]*", " ", without_comments)
    literals = _component_type_literals_regex(without_comments)
    without_strings = re.sub(r"'(?:''|[^'])*'", " ", without_comments)
    without_strings = re.sub(r'"(?:""|[^"])*"', " ", without_strings)
    identifiers = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", without_strings))
    resolved: set[str] = set()
    unresolved: set[str] = set()
    for identifier in identifiers:
        key = slug(identifier)
        if key in alias_index:
            resolved.update(alias_index[key])
        else:
            unresolved.add(identifier)
    return resolved, unresolved, literals


def _hint_fields(
    hints: Sequence[str],
    candidate_fields: Sequence[str],
    alias_index: Mapping[str, set[str]],
) -> set[str]:
    resolved: set[str] = set()
    for hint in hints:
        key = slug(hint)
        if key in alias_index:
            resolved.update(alias_index[key])
        elif hint in candidate_fields:
            resolved.add(hint)
    return resolved


def compute_sql_query_utility(
    queries: Any,
    candidate_fields: Any,
    filter_success: bool = True,
) -> dict[str, Any]:
    """Layer 3A SQL utility ``U_query(f)`` in ``[0, 1]``.

    Counts a field once per successful query that references it.  ``sqlglot``
    AST column extraction is always preferred; regex extraction is used only
    when the package is absent or a statement fails to parse.  ``field_hints`` /
    ``referenced_fields`` are consulted only to resolve identifiers the AST
    index could not map (fallback/validation), never to override AST evidence.
    """

    fields = _candidate_fields(candidate_fields)
    alias_index = _alias_index(fields)
    if isinstance(queries, Mapping):
        if any(key in queries for key in ("sql", "query", "statement", "text")):
            queries = [queries]
        else:
            queries = first_present(
                queries, "queries", "sql_queries", "statements", default=[]
            )
    query_list = list(queries or [])
    counts: Counter[str] = Counter()
    query_hits: dict[str, list[int]] = {field: [] for field in fields}
    n_queries = 0
    n_used = 0
    n_ast = 0
    n_regex = 0
    n_hints = 0
    component_literals: dict[str, str] = {}

    for index, query in enumerate(query_list):
        sql, success, hints = _sql_text(query)
        if filter_success and not success:
            continue
        if not sql.strip():
            continue
        n_used += 1
        extracted = _ast_extract(sql, alias_index)
        if extracted is None:
            resolved, unresolved, literals = _regex_extract(sql, alias_index)
            n_regex += 1
        else:
            resolved, unresolved, literals = extracted
            n_ast += 1

        resolved = set(resolved)
        resolved.update(_map_literals_to_fields(sorted(literals), alias_index))
        if hints:
            hint_set = _hint_fields(hints, fields, alias_index)
            generic_unresolved = {
                slug(identifier)
                for identifier in unresolved
            } & {"component_value", "component_normalized", "raw_value", "payload_json"}
            if not resolved and hint_set:
                resolved.update(hint_set)
                n_hints += 1
            elif generic_unresolved and hint_set:
                resolved.update(hint_set)
                n_hints += 1
            else:
                hint_slugs = {slug(hint) for hint in hints}
                for identifier in unresolved:
                    if slug(identifier) in hint_slugs:
                        resolved.update(hint_set)
                        n_hints += 1
                        break

        for literal in sorted(literals):
            token = slug(literal)
            if token in {slug(field) for field in fields}:
                component_literals[literal] = token

        for field in resolved:
            if field in counts or field in fields:
                counts[field] += 1
                query_hits.setdefault(field, []).append(index)
    n_queries = n_used
    per_field = {
        field: {
            "field": field,
            "count": counts.get(field, 0),
            "u_query": clamp(counts.get(field, 0) / n_queries) if n_queries else 0.0,
            "queries": query_hits.get(field, []),
        }
        for field in fields
    }
    return {
        "n_queries": n_queries,
        "n_candidates": len(fields),
        "backend": (
            "sqlglot"
            if n_ast and not n_regex
            else ("regex" if n_regex and not n_ast else ("mixed" if n_ast or n_regex else "none"))
        ),
        "n_ast_queries": n_ast,
        "n_regex_queries": n_regex,
        "hint_fallbacks": n_hints,
        "fields": per_field,
        "u_query": {field: row["u_query"] for field, row in per_field.items()},
        "component_literals": component_literals,
    }


# ---------------------------------------------------------------------------
# Layer 3B: ML permutation utility
# ---------------------------------------------------------------------------


def _encode_field(values: Sequence[Any], field_type: str) -> tuple[list[float], bool]:
    """Encode a field into numeric values and report whether it is numeric."""

    numeric: list[float | None] = []
    raw_numeric_count = 0
    for value in values:
        if not is_informative_value(value):
            numeric.append(None)
            continue
        number = to_float(value)
        numeric.append(number)
        if number is not None:
            raw_numeric_count += 1
    informative_count = sum(1 for value in values if is_informative_value(value))
    numeric_ratio = raw_numeric_count / informative_count if informative_count else 0.0
    wants_numeric = field_type in _CONTINUOUS_FIELD_TYPES
    if wants_numeric or numeric_ratio >= 0.9:
        numeric_values = [number for number in numeric if number is not None]
        fill = median(numeric_values)
        fill_value = 0.0 if fill is None else fill
        return [fill_value if number is None else number for number in numeric], True

    tokens = [_categorical_token(value, ()) if is_informative_value(value) else "" for value in values]
    unique_tokens = sorted({token for token in tokens if token})
    codes = {token: index for index, token in enumerate(unique_tokens)}
    fill_code = 0.0
    if unique_tokens:
        non_missing_codes = [codes[token] for token in tokens if token]
        fill_value = median([float(code) for code in non_missing_codes])
        fill_code = 0.0 if fill_value is None else fill_value
    return [float(codes.get(token, fill_code)) for token in tokens], False


def _standardize(matrix: Sequence[Sequence[float]]) -> tuple[list[list[float]], list[float], list[float]]:
    if not matrix:
        return [], [], []
    column_count = len(matrix[0])
    means = [0.0] * column_count
    deviations = [0.0] * column_count
    for column in range(column_count):
        values = [row[column] for row in matrix]
        average = sum(values) / len(values)
        variance = sum((value - average) ** 2 for value in values) / len(values)
        means[column] = average
        deviations[column] = math.sqrt(variance)
    standardized = [
        [
            (row[column] - means[column]) / deviations[column]
            if deviations[column] > 0
            else 0.0
            for column in range(column_count)
        ]
        for row in matrix
    ]
    return standardized, means, deviations


def _solve_linear_system(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float] | None:
    size = len(vector)
    augmented = [list(matrix[row]) + [float(vector[row])] for row in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        for index in range(column, size + 1):
            augmented[column][index] /= pivot_value
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor == 0.0:
                continue
            for index in range(column, size + 1):
                augmented[row][index] -= factor * augmented[column][index]
    return [augmented[row][size] for row in range(size)]


def _fit_ridge(
    matrix: Sequence[Sequence[float]],
    targets: Sequence[Sequence[float]],
    alpha: float = 1.0,
) -> list[tuple[list[float], float]]:
    rows = len(matrix)
    columns = len(matrix[0]) if matrix else 0
    if rows == 0 or columns == 0:
        return [([0.0] * columns, 0.0) for _ in targets]
    normal = [[0.0] * columns for _ in range(columns)]
    for row in matrix:
        for i in range(columns):
            for j in range(i, columns):
                normal[i][j] += row[i] * row[j]
    for i in range(columns):
        for j in range(i):
            normal[i][j] = normal[j][i]
    for i in range(columns):
        normal[i][i] += alpha
    coefficients: list[tuple[list[float], float]] = []
    for target in targets:
        target_mean = sum(target) / len(target) if target else 0.0
        centered = [float(value) - target_mean for value in target]
        rhs = [0.0] * columns
        for row_index, row in enumerate(matrix):
            for column in range(columns):
                rhs[column] += row[column] * centered[row_index]
        solved = _solve_linear_system(normal, rhs)
        coefficients.append((solved if solved is not None else [0.0] * columns, target_mean))
    return coefficients


def _ridge_scores(
    matrix: Sequence[Sequence[float]],
    coefficients: Sequence[tuple[Sequence[float], float]],
) -> list[list[float]]:
    return [
        [
            sum(value * coefficient for value, coefficient in zip(row, beta)) + intercept
            for beta, intercept in coefficients
        ]
        for row in matrix
    ]


def _best_stump(
    matrix: Sequence[Sequence[float]],
    residuals: Sequence[float],
) -> tuple[int, float, float, float] | None:
    """Return ``(feature, threshold, left_value, right_value)`` minimizing SSE."""

    if not matrix:
        return None
    column_count = len(matrix[0])
    total = len(matrix)
    best: tuple[float, int, float, float, float] | None = None
    for feature in range(column_count):
        pairs = sorted((matrix[row][feature], residuals[row]) for row in range(total))
        unique_values = sorted({value for value, _ in pairs})
        candidates = (
            [unique_values[len(unique_values) // 4], unique_values[len(unique_values) // 2], unique_values[(3 * len(unique_values)) // 4]]
            if len(unique_values) > 1
            else unique_values
        )
        for threshold in sorted(set(candidates)):
            left = [residual for value, residual in pairs if value <= threshold]
            right = [residual for value, residual in pairs if value > threshold]
            if not left or not right:
                continue
            left_mean = sum(left) / len(left)
            right_mean = sum(right) / len(right)
            sse = sum((value - left_mean) ** 2 for value in left) + sum(
                (value - right_mean) ** 2 for value in right
            )
            if best is None or sse < best[0]:
                best = (sse, feature, threshold, left_mean, right_mean)
    if best is None:
        return None
    _, feature, threshold, left_value, right_value = best
    return feature, threshold, left_value, right_value


def _fit_stumps(
    matrix: Sequence[Sequence[float]],
    target: Sequence[float],
    *,
    n_estimators: int = 25,
    learning_rate: float = 0.2,
) -> list[tuple[int, float, float, float]]:
    base = sum(target) / len(target) if target else 0.0
    predictions = [base] * len(target)
    stumps: list[tuple[int, float, float, float]] = []
    for _ in range(max(1, int(n_estimators))):
        residuals = [target[index] - predictions[index] for index in range(len(target))]
        stump = _best_stump(matrix, residuals)
        if stump is None:
            break
        feature, threshold, left_value, right_value = stump
        stumps.append(stump)
        for index, row in enumerate(matrix):
            prediction = left_value if row[feature] <= threshold else right_value
            predictions[index] += learning_rate * prediction
    return stumps


def _stump_scores(
    matrix: Sequence[Sequence[float]],
    stumps: Sequence[tuple[int, float, float, float]],
    base: float = 0.0,
    learning_rate: float = 0.2,
) -> list[float]:
    scores = [base] * len(matrix)
    for feature, threshold, left_value, right_value in stumps:
        for index, row in enumerate(matrix):
            scores[index] += learning_rate * (
                left_value if row[feature] <= threshold else right_value
            )
    return scores


def _prepare_matrix(
    records: Sequence[Mapping[str, Any]],
    fields: Sequence[str],
    catalog: Mapping[str, Any],
) -> list[list[float]]:
    columns: list[list[float]] = []
    for field in fields:
        spec = _catalog_field(catalog, field)
        values = [record_field_value(record, field) for record in records]
        encoded, _ = _encode_field(values, str(spec.get("field_type") or "free_text"))
        columns.append(encoded)
    if not columns:
        return [[] for _ in records]
    return [[columns[column][row] for column in range(len(columns))] for row in range(len(records))]


def _target_series(
    records: Sequence[Mapping[str, Any]],
    target_field: str,
    *,
    force_categorical: bool = False,
) -> tuple[str, list[float], list[int] | None, list[str] | None]:
    raw_values = [record_field_value(record, target_field) for record in records]
    numeric = [to_float(value) for value in raw_values]
    informative = [value for value in raw_values if is_informative_value(value)]
    numeric_count = sum(1 for number in numeric if number is not None)
    numeric_ratio = numeric_count / len(informative) if informative else 0.0
    if (
        not force_categorical
        and numeric_ratio >= 0.9
        and len({number for number in numeric if number is not None}) > 2
    ):
        fill = median([number for number in numeric if number is not None]) or 0.0
        return "regression", [fill if number is None else number for number in numeric], None, None
    tokens = [
        _categorical_token(value, ()) if is_informative_value(value) else ""
        for value in raw_values
    ]
    classes = sorted({token for token in tokens if token})
    if len(classes) < 2:
        return "constant", [0.0] * len(records), None, classes
    codes = {token: index for index, token in enumerate(classes)}
    labels = [codes.get(token, 0) for token in tokens]
    return "classification", [float(label) for label in labels], labels, classes


def _normalize_importances(
    fields: Sequence[str],
    means: Sequence[float],
    deviations: Sequence[float],
) -> dict[str, Any]:
    positive = [max(0.0, float(value)) for value in means]
    total = sum(positive)
    per_field: dict[str, dict[str, Any]] = {}
    for index, field in enumerate(fields):
        normalized = positive[index] / total if total > 0 else 0.0
        per_field[field] = {
            "field": field,
            "u_ml": clamp(normalized),
            "importance_mean": float(means[index]) if index < len(means) else 0.0,
            "importance_std": float(deviations[index]) if index < len(deviations) else 0.0,
        }
    return per_field


def _permutation_importance_pure(
    matrix: Sequence[Sequence[float]],
    y: Sequence[float],
    kind: str,
    repeats: int,
    seed: int,
    model: str,
) -> tuple[list[float], list[float], float, str]:
    count = len(matrix)
    column_count = len(matrix[0]) if matrix else 0
    if count < 2 or column_count == 0:
        return [0.0] * column_count, [0.0] * column_count, 0.0, "none"
    standardized, _, _ = _standardize(matrix)

    def _fit(features: Sequence[Sequence[float]]) -> Callable[[Sequence[Sequence[float]]], list[float]]:
        if kind == "regression":
            if model == "ridge":
                coefficients = _fit_ridge(features, [list(y)], alpha=1.0)
                return lambda rows: [
                    scores[0] for scores in _ridge_scores(rows, coefficients)
                ]
            stumps = _fit_stumps(features, y)
            base = sum(y) / len(y)
            return lambda rows: _stump_scores(rows, stumps, base=base)
        classes = sorted({int(value) for value in y})
        coefficients: list[list[float]] = []
        stump_sets: list[list[tuple[int, float, float, float]]] = []
        bases: list[float] = []
        for label in classes:
            target = [1.0 if int(value) == label else 0.0 for value in y]
            if model == "ridge":
                coefficients.append(_fit_ridge(features, [target], alpha=1.0)[0])
            else:
                stump_sets.append(_fit_stumps(features, target))
                bases.append(sum(target) / len(target))

        def _predict(rows: Sequence[Sequence[float]]) -> list[float]:
            if model == "ridge":
                scores = _ridge_scores(rows, coefficients)
                return [
                    float(max(range(len(classes)), key=lambda index: scores[row][index]))
                    for row in range(len(rows))
                ]
            score_matrix = [
                _stump_scores(rows, stumps, base=bases[index])
                for index, stumps in enumerate(stump_sets)
            ]
            return [
                float(max(range(len(classes)), key=lambda index: score_matrix[index][row]))
                for row in range(len(rows))
            ]

        return _predict

    predictor = _fit(standardized)
    predictions = predictor(standardized)
    if kind == "regression":
        baseline = sum((predictions[row] - y[row]) ** 2 for row in range(count)) / count

        def score(values: Sequence[float]) -> float:
            return sum((values[row] - y[row]) ** 2 for row in range(count)) / count

        higher_is_better = False
    else:
        labels = [int(value) for value in y]
        baseline = sum(
            1.0 for row in range(count) if int(predictions[row]) == labels[row]
        ) / count

        def score(values: Sequence[float]) -> float:
            return sum(
                1.0 for row in range(count) if int(values[row]) == labels[row]
            ) / count

        higher_is_better = True

    means = [0.0] * column_count
    deviations = [0.0] * column_count
    for column in range(column_count):
        deltas: list[float] = []
        for repeat in range(max(1, int(repeats))):
            rng = random.Random(seed + repeat * 1009 + column * 9176)
            order = list(range(count))
            rng.shuffle(order)
            permuted = [list(row) for row in standardized]
            for row_index, source in enumerate(order):
                permuted[row_index][column] = standardized[source][column]
            permuted_predictions = predictor(permuted)
            permuted_score = score(permuted_predictions)
            delta = baseline - permuted_score if higher_is_better else permuted_score - baseline
            deltas.append(float(delta))
        means[column] = sum(deltas) / len(deltas)
        if len(deltas) > 1:
            average = means[column]
            deviations[column] = math.sqrt(
                sum((delta - average) ** 2 for delta in deltas) / (len(deltas) - 1)
            )
    return means, deviations, float(baseline), f"pure:{model}"


def _permutation_importance_sklearn(
    matrix: Sequence[Sequence[float]],
    y: Sequence[float],
    kind: str,
    repeats: int,
    seed: int,
) -> tuple[list[float], list[float], float, str] | None:
    try:
        import numpy as np  # type: ignore[import-not-found]
        from sklearn.inspection import permutation_importance  # type: ignore[import-not-found]
    except ImportError:
        return None
    features = np.asarray(matrix, dtype=float)
    targets = np.asarray(y, dtype=float)
    if features.size == 0:
        return None
    estimator: Any = None
    try:
        if kind == "regression":
            from lightgbm import LGBMRegressor  # type: ignore[import-not-found]

            estimator = LGBMRegressor(
                n_estimators=100,
                random_state=seed,
                verbose=-1,
                force_row_wise=True,
            )
            backend = "lightgbm:LGBMRegressor"
        else:
            from lightgbm import LGBMClassifier  # type: ignore[import-not-found]

            estimator = LGBMClassifier(
                n_estimators=100,
                random_state=seed,
                verbose=-1,
                force_row_wise=True,
            )
            backend = "lightgbm:LGBMClassifier"
        estimator.fit(features, targets.astype(int) if kind != "regression" else targets)
    except Exception:
        try:
            if kind == "regression":
                from sklearn.ensemble import RandomForestRegressor  # type: ignore[import-not-found]

                estimator = RandomForestRegressor(
                    n_estimators=100, random_state=seed, n_jobs=1
                )
                backend = "sklearn:RandomForestRegressor"
            else:
                from sklearn.ensemble import RandomForestClassifier  # type: ignore[import-not-found]

                estimator = RandomForestClassifier(
                    n_estimators=100, random_state=seed, n_jobs=1
                )
                backend = "sklearn:RandomForestClassifier"
            estimator.fit(features, targets.astype(int) if kind != "regression" else targets)
        except Exception:
            return None
    try:
        result = permutation_importance(
            estimator,
            features,
            targets.astype(int) if kind != "regression" else targets,
            n_repeats=max(1, int(repeats)),
            random_state=seed,
        )
        means = [float(value) for value in result.importances_mean]
        deviations = [float(value) for value in result.importances_std]
        baseline = float(
            estimator.score(features, targets.astype(int) if kind != "regression" else targets)
        )
    except Exception:
        return None
    return means, deviations, baseline, backend


def compute_ml_permutation_utility(
    records: Any,
    fields: Any,
    target_field: str,
    repeats: int = 10,
    seed: int = 42,
    *,
    catalog: Mapping[str, Any] | None = None,
    model: str = "auto",
) -> dict[str, Any]:
    """Layer 3B normalized permutation importance ``U_ML(f)`` in ``[0, 1]``.

    Uses LightGBM when installed, then scikit-learn RandomForest, and finally a
    deterministic pure-Python ridge or boosted-stump model.  Importance is the
    mean performance drop from permuting each field, clamped at zero and
    normalized to sum to one across the evaluated fields.
    """

    rows = _as_records(records)
    catalog_data = catalog if catalog is not None else load_menu_catalog()
    field_list = _resolve_fields(fields, catalog_data)
    target = str(target_field)
    target_spec = _catalog_field(catalog_data, target)
    target_type = str(target_spec.get("field_type") or "free_text")
    force_categorical = bool(target_spec.get("enum")) or target_type in {
        "categorical",
        "identifier",
    }
    kind, y, labels, classes = _target_series(
        rows, target, force_categorical=force_categorical
    )
    matrix = _prepare_matrix(rows, field_list, catalog_data)
    base_payload: dict[str, Any] = {
        "target_field": target,
        "target_kind": kind,
        "n": len(rows),
        "n_fields": len(field_list),
        "repeats": max(1, int(repeats)),
        "seed": int(seed),
        "classes": classes,
        "fields": {},
        "u_ml": {field: 0.0 for field in field_list},
        "backend": "none",
        "baseline_score": None,
        "metric": "mse" if kind == "regression" else "accuracy",
    }
    if kind == "constant" or len(rows) < 2 or not field_list:
        base_payload["note"] = "target is constant or insufficient data"
        return base_payload

    result: tuple[list[float], list[float], float, str] | None = None
    if model in {"auto", "sklearn", "lightgbm"}:
        result = _permutation_importance_sklearn(
            matrix, y, kind, repeats, seed
        )
    if result is None:
        pure_model = model if model in {"ridge", "stump", "stumps"} else (
            "ridge" if kind == "regression" and model != "stump" else "stump"
        )
        if pure_model == "stumps":
            pure_model = "stump"
        result = _permutation_importance_pure(
            matrix, y, kind, repeats, seed, pure_model
        )

    means, deviations, baseline, backend = result
    per_field = _normalize_importances(field_list, means, deviations)
    for field, row in per_field.items():
        row["tier"] = _catalog_field(catalog_data, field).get("tier")
    base_payload.update(
        {
            "fields": per_field,
            "u_ml": {field: row["u_ml"] for field, row in per_field.items()},
            "backend": backend,
            "baseline_score": baseline,
            "raw_importances": {
                field: {
                    "mean": per_field[field]["importance_mean"],
                    "std": per_field[field]["importance_std"],
                }
                for field in field_list
            },
        }
    )
    return base_payload


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def classify_field_diagnostics(
    field_rows: Any,
    *,
    high_coverage: float = 0.8,
    low_coverage: float = 0.5,
    high_value: float = 0.35,
    high_ml: float = 0.05,
    high_query: float = 0.2,
) -> dict[str, Any]:
    """Label fields as golden core, redundant, sparse-high-value, or low priority.

    * ``golden_core``: high coverage and high effective value.
    * ``pseudo_high_cov_redundant``: high coverage but little entropy/utility.
    * ``high_value_sparse``: sparse coverage but high entropy/utility.
    * ``low_priority_sparse``: everything else.
    """

    if isinstance(field_rows, Mapping):
        raw_rows = field_rows.get("fields")
        if isinstance(raw_rows, Mapping):
            rows = []
            for field, row in raw_rows.items():
                if isinstance(row, Mapping):
                    rows.append({"field": field, **dict(row)})
                else:
                    rows.append({"field": field, "coverage": to_float(row)})
        elif isinstance(raw_rows, Sequence) and not isinstance(raw_rows, (str, bytes)):
            rows = [dict(row) for row in raw_rows if isinstance(row, Mapping)]
        else:
            rows = [
                {"field": field, **dict(row)}
                for field, row in field_rows.items()
                if isinstance(row, Mapping) and field not in {"fields", "u_query", "u_ml"}
            ]
    elif isinstance(field_rows, Sequence) and not isinstance(field_rows, (str, bytes)):
        rows = [dict(row) for row in field_rows if isinstance(row, Mapping)]
    else:
        rows = []

    annotated: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    by_field: dict[str, str] = {}
    for row in rows:
        field = str(first_present(row, "field", "name", "column", default="") or "")
        coverage = to_float(first_present(row, "coverage", "cov", default=0.0), 0.0) or 0.0
        h_norm = to_float(first_present(row, "h_norm", "entropy_norm", default=None))
        i_eff = to_float(first_present(row, "i_eff", "effective_information", default=None))
        if i_eff is None:
            i_eff = coverage * h_norm if h_norm is not None else None
        u_ml = to_float(first_present(row, "u_ml", "ml_utility", default=None))
        u_query = to_float(first_present(row, "u_query", "query_utility", default=None))
        value_components = [value for value in (i_eff, u_ml, u_query) if value is not None]
        value_score = max(value_components) if value_components else 0.0
        is_high_value = (
            (i_eff is not None and i_eff >= high_value)
            or (u_ml is not None and u_ml >= high_ml)
            or (u_query is not None and u_query >= high_query)
        )
        if coverage >= high_coverage and is_high_value:
            diagnostic = "golden_core"
        elif coverage >= high_coverage:
            diagnostic = "pseudo_high_cov_redundant"
        elif is_high_value:
            diagnostic = "high_value_sparse"
        else:
            diagnostic = "low_priority_sparse"
        annotated_row = dict(row)
        annotated_row.update(
            {
                "field": field,
                "diagnostic": diagnostic,
                "coverage": coverage,
                "value_score": value_score,
            }
        )
        annotated.append(annotated_row)
        counts[diagnostic] += 1
        by_field[field] = diagnostic

    return {
        "fields": annotated,
        "by_field": by_field,
        "counts": {
            label: counts.get(label, 0)
            for label in (
                "golden_core",
                "pseudo_high_cov_redundant",
                "high_value_sparse",
                "low_priority_sparse",
            )
        },
        "thresholds": {
            "high_coverage": high_coverage,
            "low_coverage": low_coverage,
            "high_value": high_value,
            "high_ml": high_ml,
            "high_query": high_query,
        },
    }


# ---------------------------------------------------------------------------
# Composite convenience + CLI
# ---------------------------------------------------------------------------


def evaluate_field_importance(
    run_dir: str | Path,
    *,
    catalog_path: str | Path = DEFAULT_CATALOG_PATH,
    target_field: str = "metric_value",
    queries: Any = None,
    pred_source: str = "verified",
    bins: int = 10,
    ml_repeats: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Convenience composite used by the run matrix (layer 2 + 3 diagnostics)."""

    bundle = load_run_bundle(Path(run_dir))
    if pred_source == "all":
        records = bundle["all_records"]
    else:
        records = bundle["verified_records"]
    catalog = load_menu_catalog(catalog_path)
    coverage = compute_coverage_and_wic(records, None, catalog)
    entropy = compute_normalized_entropy(records, None, catalog, bins=bins)
    sql_queries = queries if queries is not None else bundle["trace_events"]
    sql_utility = compute_sql_query_utility(sql_queries, list(catalog["fields"]))
    ml_fields = [field for field in catalog["fields"] if field != target_field]
    ml_utility = compute_ml_permutation_utility(
        records,
        ml_fields,
        target_field,
        repeats=ml_repeats,
        seed=seed,
        catalog=catalog,
    )

    merged_rows: list[dict[str, Any]] = []
    for field in catalog["fields"]:
        entropy_row = entropy["fields"].get(field, {})
        merged_rows.append(
            {
                **coverage["fields"].get(field, {}),
                **entropy_row,
                "u_query": sql_utility["fields"].get(field, {}).get("u_query", 0.0),
                "u_ml": ml_utility["fields"].get(field, {}).get("u_ml", 0.0),
            }
        )
    diagnostics = classify_field_diagnostics(merged_rows)
    return {
        "run_dir": str(bundle["run_dir"]),
        "catalog_id": catalog["catalog_id"],
        "n_records": len(records),
        "coverage": coverage,
        "entropy": entropy,
        "sql": sql_utility,
        "ml": ml_utility,
        "diagnostics": diagnostics,
        "wic": coverage["wic"],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.eval_field_importance",
        description="Compute field coverage, entropy, SQL and ML utility diagnostics.",
    )
    parser.add_argument("--run-dir", type=Path, default=None, help="Completed run directory.")
    parser.add_argument(
        "--catalog", type=Path, default=DEFAULT_CATALOG_PATH, help="Menu catalog YAML."
    )
    parser.add_argument("--target-field", default="metric_value", help="ML target field.")
    parser.add_argument("--bins", type=int, default=10, help="Maximum entropy bins.")
    parser.add_argument("--repeats", type=int, default=10, help="Permutation repeats.")
    parser.add_argument("--seed", type=int, default=42, help="Permutation seed.")
    parser.add_argument(
        "--pred-source",
        choices=("verified", "all"),
        default="verified",
        help="Records used for coverage/entropy/ML.",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=None,
        help="JSON list of SQL query strings/objects for layer 3A utility.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Write full JSON here.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for :mod:`eval.eval_field_importance`."""

    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.run_dir is None:
        parser.error("--run-dir is required")
        return 2
    try:
        queries = None
        if args.queries is not None:
            queries = json.loads(args.queries.read_text(encoding="utf-8-sig"))
            if isinstance(queries, Mapping):
                queries = first_present(
                    queries, "queries", "sql", "statements", default=[]
                )
        payload = evaluate_field_importance(
            args.run_dir,
            catalog_path=args.catalog,
            target_field=args.target_field,
            pred_source=args.pred_source,
            queries=queries,
            bins=args.bins,
            ml_repeats=args.repeats,
            seed=args.seed,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
        return 2
    if args.out is not None:
        from eval.common import write_json_atomic

        write_json_atomic(args.out, payload)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str))
    else:
        print(f"Run: {payload['run_dir']}")
        print(f"Records: {payload['n_records']}  WIC: {payload['wic']}")
        print(f"SQL backend: {payload['sql']['backend']}  ML backend: {payload['ml']['backend']}")
        for label, count in payload["diagnostics"]["counts"].items():
            print(f"{label}: {count}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    sys.exit(main())
