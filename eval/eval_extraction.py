"""Extraction-quality metrics for PepForge host-only evaluation.

Implements greedy maximum-weight record matching, five-tuple NCNS (strict and
relaxed), review-score calibration, long-horizon drift and per-run efficiency.
All heavy statistics fall back to deterministic pure Python; only the standard
library is required.

CLI::

    python -m eval.eval_extraction --run-dir runs/<experiment>/<run> --gold benchmarks/gold.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from eval.common import (
    REPO_ROOT,
    as_mapping,
    convert_unit_value,
    first_present,
    load_gold_records,
    load_run_bundle,
    mean,
    normalize_operator,
    normalize_sequence,
    normalize_unit,
    ols_fit,
    record_field_value,
    roc_auc,
    safe_div,
    slug,
    spearman_rho,
    to_float,
)

__all__ = [
    "compute_long_horizon_drift",
    "compute_ncns",
    "compute_review_calibration",
    "discover_gold_path",
    "evaluate_run_extraction",
    "match_records",
    "record_match_keys",
    "summarize_run_efficiency",
]


# ---------------------------------------------------------------------------
# Record key extraction
# ---------------------------------------------------------------------------


def _normalize_paper_id(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().casefold()
    text = text.removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    text = text.removeprefix("doi:").removeprefix("pmid:").removeprefix("pmcid:")
    return text.strip()


def _record_value(record: Mapping[str, Any], *fields: str) -> Any:
    for field in fields:
        value = record_field_value(record, field)
        if value is not None and value != "":
            return value
    return None


def _sequence_key(record: Mapping[str, Any]) -> str:
    return normalize_sequence(
        _record_value(record, "sequence_normalized", "sequence_raw", "entity_name_raw")
    )


def _metric_key(record: Mapping[str, Any]) -> str:
    return slug(_record_value(record, "metric_type", "assay_category", "validation_method"))


def _target_key(record: Mapping[str, Any]) -> str:
    return slug(_record_value(record, "target_substrate", "target_material_class"))


def _unit_key(record: Mapping[str, Any]) -> str:
    return normalize_unit(_record_value(record, "metric_unit"))


def _operator_key(record: Mapping[str, Any]) -> str:
    return normalize_operator(_record_value(record, "value_op")) or "eq"


def _numeric_value(record: Mapping[str, Any]) -> float | None:
    value = record_field_value(record, "metric_value")
    number = to_float(value)
    if number is not None:
        return number
    low = to_float(_record_value(record, "value_low"))
    high = to_float(_record_value(record, "value_high"))
    if low is not None and high is not None:
        return (low + high) / 2.0
    return None


def record_match_keys(record: Mapping[str, Any]) -> dict[str, str]:
    """Return the four matching keys plus presentation aliases."""

    return {
        "paper_id": _normalize_paper_id(_record_value(record, "paper_id")),
        "sequence": _sequence_key(record),
        "metric": _metric_key(record),
        "target": _target_key(record),
        "unit": _unit_key(record),
        "op": _operator_key(record),
    }


def _relative_error(pred_value: float | None, gold_value: float | None) -> float | None:
    if pred_value is None or gold_value is None:
        return None
    if gold_value == 0.0:
        return 0.0 if pred_value == 0.0 else math.inf
    return abs(pred_value - gold_value) / abs(gold_value)


# ---------------------------------------------------------------------------
# Greedy maximum-weight bipartite matching
# ---------------------------------------------------------------------------


def match_records(
    pred_records: Sequence[Mapping[str, Any]],
    gold_records: Sequence[Mapping[str, Any]],
    contract: Any = None,
    value_rel_tol: float = 0.01,
) -> dict[str, Any]:
    """Greedily match predicted to gold atomic records by four stable keys.

    A candidate edge requires equal non-empty paper id, sequence, metric and
    target keys; a missing key on either side acts as a wildcard for that key.
    Edge weight rewards operator/unit agreement and value closeness, so the
    greedy assignment prefers the most consistent partner while remaining
    deterministic (ties break by original indices).

    Returns matched pairs, unmatched predictions (FPs), unmatched golds (FNs)
    and record-level ``precision``/``recall``/``f1``.
    """

    tolerance = max(0.0, float(value_rel_tol))
    preds = [dict(record) for record in pred_records if isinstance(record, Mapping)]
    golds = [dict(record) for record in gold_records if isinstance(record, Mapping)]
    pred_keys = [record_match_keys(record) for record in preds]
    gold_keys = [record_match_keys(record) for record in golds]
    pred_values = [_numeric_value(record) for record in preds]
    gold_values = [_numeric_value(record) for record in golds]

    edges: list[tuple[float, int, int]] = []
    for pred_index, pred_key in enumerate(pred_keys):
        for gold_index, gold_key in enumerate(gold_keys):
            compatible = True
            for key in ("paper_id", "sequence", "metric", "target"):
                left = pred_key[key]
                right = gold_key[key]
                if left and right and left != right:
                    compatible = False
                    break
            if not compatible:
                continue
            weight = 1.0
            if pred_key["op"] == gold_key["op"]:
                weight += 0.15
            if pred_key["unit"] and pred_key["unit"] == gold_key["unit"]:
                weight += 0.15
            elif pred_key["unit"] and gold_key["unit"]:
                unit_value = convert_unit_value(
                    pred_values[pred_index],
                    pred_key["unit"],
                    gold_key["unit"],
                    contract,
                )
                if unit_value is not None:
                    weight += 0.1
            relative = _relative_error(pred_values[pred_index], gold_values[gold_index])
            if relative is not None:
                weight += 0.25 * max(0.0, 1.0 - min(relative, 1.0))
            edges.append((weight, pred_index, gold_index))

    edges.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_pred: set[int] = set()
    used_gold: set[int] = set()
    matched: list[dict[str, Any]] = []
    for weight, pred_index, gold_index in edges:
        if pred_index in used_pred or gold_index in used_gold:
            continue
        used_pred.add(pred_index)
        used_gold.add(gold_index)
        matched.append(
            {
                "pred": preds[pred_index],
                "gold": golds[gold_index],
                "weight": weight,
                "pred_index": pred_index,
                "gold_index": gold_index,
                "keys": pred_keys[pred_index],
                "relative_error": _relative_error(
                    pred_values[pred_index], gold_values[gold_index]
                ),
            }
        )

    unmatched_pred = [preds[index] for index in range(len(preds)) if index not in used_pred]
    unmatched_gold = [golds[index] for index in range(len(golds)) if index not in used_gold]
    true_positive = len(matched)
    precision = safe_div(true_positive, len(preds))
    recall = safe_div(true_positive, len(golds))
    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    elif precision is not None and recall is not None:
        f1 = 0.0

    return {
        "matched": matched,
        "matched_pairs": matched,
        "unmatched_pred": unmatched_pred,
        "unmatched_gold": unmatched_gold,
        "false_positives": unmatched_pred,
        "false_negatives": unmatched_gold,
        "n_pred": len(preds),
        "n_gold": len(golds),
        "tp": true_positive,
        "fp": len(unmatched_pred),
        "fn": len(unmatched_gold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "value_rel_tol": tolerance,
    }


# ---------------------------------------------------------------------------
# NCNS: normalized correctness of the five-tuple
# ---------------------------------------------------------------------------


def _iter_pairs(matched_pairs: Any) -> list[dict[str, Any]]:
    if isinstance(matched_pairs, Mapping):
        pairs = matched_pairs.get("matched") or matched_pairs.get("matched_pairs") or []
    else:
        pairs = matched_pairs
    normalized: list[dict[str, Any]] = []
    for item in pairs or []:
        if isinstance(item, Mapping) and isinstance(item.get("pred"), Mapping) and isinstance(
            item.get("gold"), Mapping
        ):
            normalized.append(
                {"pred": dict(item["pred"]), "gold": dict(item["gold"]), "raw": item}
            )
        elif (
            isinstance(item, Sequence)
            and not isinstance(item, (str, bytes, bytearray))
            and len(item) >= 2
            and isinstance(item[0], Mapping)
            and isinstance(item[1], Mapping)
        ):
            normalized.append({"pred": dict(item[0]), "gold": dict(item[1]), "raw": item})
    return normalized


def compute_ncns(
    matched_pairs: Any,
    contract: Any = None,
    value_rel_tol: float = 0.01,
) -> dict[str, Any]:
    """Evaluate normalized correctness of ``(peptide, assay, value, unit, target)``.

    ``ncns_strict`` requires an exactly equal normalized unit symbol, operator
    and value (relative tolerance); ``ncns_relaxed`` accepts any convertible
    unit (e.g. ``1000 nM`` vs ``1 uM``).  Alignment requires the peptide, assay
    and target components to agree.  Both scores are fractions in ``[0, 1]``
    (``None`` with no pairs), and per-pair mismatch reasons are returned.
    """

    pairs = _iter_pairs(matched_pairs)
    tolerance = max(0.0, float(value_rel_tol))
    details: list[dict[str, Any]] = []
    breakdown: dict[str, int] = {
        "peptide": 0,
        "assay": 0,
        "target": 0,
        "op": 0,
        "unit": 0,
        "value": 0,
    }
    strict_count = 0
    relaxed_count = 0
    convertible_count = 0

    for index, pair in enumerate(pairs):
        pred = pair["pred"]
        gold = pair["gold"]
        pred_sequence = _sequence_key(pred)
        gold_sequence = _sequence_key(gold)
        pred_metric = _metric_key(pred)
        gold_metric = _metric_key(gold)
        pred_target = _target_key(pred)
        gold_target = _target_key(gold)
        pred_op = _operator_key(pred)
        gold_op = _operator_key(gold)
        pred_unit = _unit_key(pred)
        gold_unit = _unit_key(gold)
        pred_value = _numeric_value(pred)
        gold_value = _numeric_value(gold)

        peptide_align = (
            pred_sequence == gold_sequence
            if pred_sequence and gold_sequence
            else not pred_sequence and not gold_sequence
        )
        assay_align = (
            pred_metric == gold_metric
            if pred_metric and gold_metric
            else not pred_metric and not gold_metric
        )
        target_align = (
            pred_target == gold_target
            if pred_target and gold_target
            else not pred_target and not gold_target
        )
        align = peptide_align and assay_align and target_align

        op_match = pred_op == gold_op
        unit_exact = pred_unit == gold_unit
        unit_convertible = unit_exact
        if not unit_exact and pred_unit and gold_unit and pred_value is not None:
            converted = convert_unit_value(pred_value, pred_unit, gold_unit, contract)
            if converted is not None:
                unit_convertible = True
                convertible_count += 1

        relative: float | None = None
        value_match = False
        if pred_value is not None and gold_value is not None:
            relative = _relative_error(pred_value, gold_value)
            if relative is not None:
                if unit_exact:
                    value_match = relative <= tolerance
                elif unit_convertible:
                    converted = convert_unit_value(pred_value, pred_unit, gold_unit, contract)
                    value_match = (
                        converted is not None
                        and _relative_error(converted, gold_value) is not None
                        and _relative_error(converted, gold_value) <= tolerance
                    )
        else:
            pred_text = slug(_record_value(pred, "metric_value", "value_raw"))
            gold_text = slug(_record_value(gold, "metric_value", "value_raw"))
            value_match = bool(pred_text) and pred_text == gold_text

        strict = bool(align and op_match and unit_exact and value_match)
        relaxed = bool(align and op_match and unit_convertible and value_match)
        strict_count += int(strict)
        relaxed_count += int(relaxed)

        mismatches: list[dict[str, Any]] = []
        if not peptide_align:
            mismatches.append(
                {
                    "component": "peptide",
                    "reason": "sequence_mismatch",
                    "pred": pred_sequence,
                    "gold": gold_sequence,
                }
            )
        if not assay_align:
            mismatches.append(
                {
                    "component": "assay",
                    "reason": "assay_mismatch",
                    "pred": pred_metric,
                    "gold": gold_metric,
                }
            )
        if not target_align:
            mismatches.append(
                {
                    "component": "target",
                    "reason": "target_mismatch",
                    "pred": pred_target,
                    "gold": gold_target,
                }
            )
        if not op_match:
            mismatches.append(
                {
                    "component": "op",
                    "reason": "op_mismatch",
                    "pred": pred_op,
                    "gold": gold_op,
                }
            )
        if not unit_exact:
            reason = "unit_convertible" if unit_convertible else "unit_not_convertible"
            mismatches.append(
                {
                    "component": "unit",
                    "reason": reason,
                    "pred": pred_unit,
                    "gold": gold_unit,
                }
            )
        if not value_match:
            mismatches.append(
                {
                    "component": "value",
                    "reason": "value_mismatch",
                    "pred": pred_value,
                    "gold": gold_value,
                    "relative_error": relative,
                }
            )
        for mismatch in mismatches:
            component = str(mismatch["component"])
            breakdown[component] = breakdown.get(component, 0) + 1

        details.append(
            {
                "index": index,
                "paper_id": _normalize_paper_id(_record_value(pred, "paper_id")),
                "align": align,
                "align_components": {
                    "peptide": peptide_align,
                    "assay": assay_align,
                    "target": target_align,
                },
                "op_match": op_match,
                "unit_exact": unit_exact,
                "unit_convertible": unit_convertible,
                "value_match": value_match,
                "relative_error": relative,
                "strict": int(strict),
                "relaxed": int(relaxed),
                "pred": {
                    "sequence": pred_sequence,
                    "assay": pred_metric,
                    "target": pred_target,
                    "value_op": pred_op,
                    "value": pred_value,
                    "unit": pred_unit,
                },
                "gold": {
                    "sequence": gold_sequence,
                    "assay": gold_metric,
                    "target": gold_target,
                    "value_op": gold_op,
                    "value": gold_value,
                    "unit": gold_unit,
                },
                "mismatches": mismatches,
            }
        )

    pair_count = len(details)
    return {
        "n_pairs": pair_count,
        "ncns_strict": safe_div(strict_count, pair_count),
        "ncns_relaxed": safe_div(relaxed_count, pair_count),
        "strict_count": strict_count,
        "relaxed_count": relaxed_count,
        "convertible_count": convertible_count,
        "value_rel_tol": tolerance,
        "mismatch_breakdown": breakdown,
        "mismatched_pairs": [detail for detail in details if not detail["strict"]],
        "per_pair": details,
    }


# ---------------------------------------------------------------------------
# Review calibration
# ---------------------------------------------------------------------------


def _binary_label(record: Mapping[str, Any], threshold: float) -> tuple[float | None, int | None]:
    raw = first_present(
        record,
        "y",
        "label",
        "gold",
        "target",
        "observed",
        "is_verified",
        "verified",
        default=None,
    )
    if raw is None:
        status = first_present(record, "status", "verdict", default=None)
        if isinstance(status, str):
            token = status.strip().casefold()
            if token == "verified":
                return 1.0, 1
            if token == "rejected":
                return 0.0, 0
            if token in {"pending", "unclear", "unknown"}:
                return None, None
        return None, None
    if isinstance(raw, bool):
        return (1.0 if raw else 0.0), (1 if raw else 0)
    if isinstance(raw, str):
        token = raw.strip().casefold()
        if token in {"1", "true", "yes", "verified", "positive"}:
            return 1.0, 1
        if token in {"0", "false", "no", "rejected", "negative"}:
            return 0.0, 0
    number = to_float(raw)
    if number is None:
        return None, None
    if number in (0.0, 1.0):
        return number, int(number)
    return number, 1 if number >= threshold else 0


def compute_review_calibration(
    records_with_srev: Sequence[Any],
    posterior_scores: Any = None,
    *,
    label_threshold: float = 0.5,
) -> dict[str, Any]:
    """Spearman correlation and tie-aware AUROC of review scores against labels.

    Labels come from ``y``/``label``/``gold``/``verified`` or from record status
    (verified=1, rejected=0, pending skipped).  Continuous outcomes are
    binarized with ``y >= label_threshold``; Spearman uses the raw outcome.
    ``posterior_scores`` may be a sequence aligned with the records or a mapping
    from record id to score.
    """

    threshold = float(label_threshold)
    records = list(records_with_srev or [])
    score_map: Mapping[Any, Any] | None = posterior_scores if isinstance(posterior_scores, Mapping) else None
    score_sequence: Sequence[Any] | None = (
        None
        if score_map is not None or posterior_scores is None
        else list(posterior_scores)
    )

    s_rev_values: list[float] = []
    y_raw: list[float] = []
    y_binary: list[int] = []
    for index, record in enumerate(records):
        if isinstance(record, Mapping):
            s_rev = first_present(
                record,
                "s_rev",
                "posterior",
                "posterior_score",
                "score",
                "review_score",
                default=None,
            )
            label_record: Mapping[str, Any] = record
        elif isinstance(record, Sequence) and not isinstance(record, (str, bytes)) and len(record) >= 2:
            s_rev = record[0]
            label_record = {"y": record[1]}
        else:
            s_rev = record
            label_record = {}
        if score_sequence is not None and index < len(score_sequence):
            s_rev = score_sequence[index]
        elif score_map is not None and isinstance(record, Mapping):
            record_id = first_present(record, "record_id", "id", default=None)
            if record_id is not None and record_id in score_map:
                s_rev = score_map[record_id]
        s_rev_number = to_float(s_rev)
        label_value, label_binary = _binary_label(label_record, threshold)
        if s_rev_number is None or label_value is None or label_binary is None:
            continue
        s_rev_values.append(s_rev_number)
        y_raw.append(label_value)
        y_binary.append(label_binary)

    positives = sum(y_binary)
    return {
        "n": len(s_rev_values),
        "spearman": spearman_rho(s_rev_values, y_raw),
        "auroc": roc_auc(y_binary, s_rev_values),
        "label_threshold": threshold,
        "positives": positives,
        "negatives": len(y_binary) - positives,
        "s_rev_mean": mean(s_rev_values),
    }


# ---------------------------------------------------------------------------
# Long-horizon drift
# ---------------------------------------------------------------------------


def _score_number(item: Any) -> float | None:
    if isinstance(item, Mapping):
        return to_float(
            first_present(item, "q", "score", "quality", "value", "s_rev", default=None)
        )
    return to_float(item)


def compute_long_horizon_drift(
    ordered_paper_scores: Sequence[Any],
    window_k: int = 10,
) -> dict[str, Any]:
    """Rolling/cumulative quality and OLS drift over an ordered paper sequence.

    ``q_i`` is the per-paper quality, ``q_tilde_i`` the trailing mean over
    ``window_k`` papers, ``Q_bar_n`` the cumulative mean, ``beta_drift`` the OLS
    slope of ``q_i`` against step index (``alpha`` its intercept) and
    ``delta_q`` the last-20% mean minus the first-20% mean.
    """

    scores = [value for item in ordered_paper_scores if (value := _score_number(item)) is not None]
    count = len(scores)
    window = max(1, int(window_k))
    if count == 0:
        return {
            "n": 0,
            "q": [],
            "q_tilde": [],
            "cumulative_mean": [],
            "q_bar": [],
            "q_bar_final": None,
            "Q_bar_n": None,
            "beta_drift": None,
            "alpha": None,
            "delta_q": None,
            "window_k": window,
            "first_mean": None,
            "last_mean": None,
        }

    rolling: list[float] = []
    cumulative: list[float] = []
    running_total = 0.0
    for index, value in enumerate(scores):
        start = max(0, index - window + 1)
        rolling.append(sum(scores[start : index + 1]) / (index - start + 1))
        running_total += value
        cumulative.append(running_total / (index + 1))

    fit = ols_fit(list(range(count)), scores)
    alpha = fit[0] if fit else None
    beta = fit[1] if fit else None
    rolling_fit = ols_fit(list(range(count)), rolling)
    beta_rolling = rolling_fit[1] if rolling_fit else None

    fraction = max(1, int(round(count * 0.2)))
    first_mean = mean(scores[:fraction])
    last_mean = mean(scores[-fraction:])
    delta = (
        last_mean - first_mean
        if first_mean is not None and last_mean is not None
        else None
    )

    return {
        "n": count,
        "q": scores,
        "q_tilde": rolling,
        "cumulative_mean": cumulative,
        "q_bar": cumulative,
        "q_bar_final": cumulative[-1] if cumulative else None,
        "Q_bar_n": cumulative[-1] if cumulative else None,
        "beta_drift": beta,
        "alpha": alpha,
        "beta_drift_rolling": beta_rolling,
        "delta_q": delta,
        "window_k": window,
        "first_mean": first_mean,
        "last_mean": last_mean,
        "first_window_size": fraction,
        "last_window_size": fraction,
    }


# ---------------------------------------------------------------------------
# Run efficiency
# ---------------------------------------------------------------------------

_TOKEN_KEYS = (
    "uncached_input_tokens",
    "cached_input_tokens",
    "cache_creation_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
)


def _token_totals(values: Mapping[str, Any]) -> dict[str, float]:
    totals = {key: float(to_float(values.get(key), 0.0) or 0.0) for key in _TOKEN_KEYS}
    explicit_total = to_float(values.get("total_tokens"))
    # Match runner/orchestrate.py: total = uncached + cached + output.
    totals["total_tokens"] = (
        explicit_total
        if explicit_total is not None and explicit_total > 0
        else totals["uncached_input_tokens"]
        + totals["cached_input_tokens"]
        + totals["output_tokens"]
    )
    totals["input_tokens"] = totals["uncached_input_tokens"] + totals["cached_input_tokens"]
    return totals


def _usage_row(values: Mapping[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = _token_totals(values)
    for key in (*_TOKEN_KEYS, "total_tokens", "input_tokens"):
        row[key] = int(round(float(row[key])))
    row["calls"] = int(to_float(values.get("calls"), 0.0) or 0)
    row["turns"] = int(to_float(values.get("turns"), 0.0) or 0)
    row["tool_calls"] = int(to_float(values.get("tool_calls"), 0.0) or 0)
    row["cost_usd"] = float(to_float(values.get("cost_usd"), 0.0) or 0.0)
    row["duration_sec"] = float(to_float(values.get("duration_sec"), 0.0) or 0.0)
    return row


def summarize_run_efficiency(run_dir: str | Path) -> dict[str, Any]:
    """Aggregate tokens, cost, duration, calls and per-verified-record yield.

    Uses ``run_meta["usage"]`` when present and otherwise replays
    ``traces/pipeline.jsonl`` ``agent_call`` events.  Stage breakdown keys are
    the runner stage labels (``t4_extract``, ``t4_review``, …).
    """

    bundle = load_run_bundle(Path(run_dir))
    meta = as_mapping(bundle["run_meta"])
    usage = as_mapping(meta.get("usage"))
    events = [
        event
        for event in bundle["trace_events"]
        if str(event.get("event")) == "agent_call"
    ]

    source = "run_meta"
    if not usage or not any(
        (to_float(usage.get(key), 0.0) or 0.0) > 0 for key in _TOKEN_KEYS
    ):
        source = "pipeline_events" if events else "none"
        aggregate: dict[str, float] = {key: 0.0 for key in _TOKEN_KEYS}
        aggregate.update({"calls": 0.0, "turns": 0.0, "tool_calls": 0.0, "cost_usd": 0.0, "duration_sec": 0.0})
        for event in events:
            aggregate["calls"] += 1.0
            for key in _TOKEN_KEYS:
                aggregate[key] += float(to_float(event.get(key), 0.0) or 0.0)
            for key in ("turns", "tool_calls", "cost_usd", "duration_sec"):
                aggregate[key] += float(to_float(event.get(key), 0.0) or 0.0)
        usage = aggregate

    totals = _usage_row(usage)
    stages: dict[str, dict[str, Any]] = {}
    by_stage = as_mapping(usage.get("by_stage"))
    if by_stage:
        for stage, values in sorted(by_stage.items(), key=lambda item: str(item[0])):
            if isinstance(values, Mapping):
                stages[str(stage)] = _usage_row(values)
    elif events:
        grouped: dict[str, dict[str, float]] = {}
        for event in events:
            stage = str(event.get("stage") or "unknown")
            bucket = grouped.setdefault(
                stage,
                {
                    **{key: 0.0 for key in _TOKEN_KEYS},
                    "calls": 0.0,
                    "turns": 0.0,
                    "tool_calls": 0.0,
                    "cost_usd": 0.0,
                    "duration_sec": 0.0,
                },
            )
            bucket["calls"] += 1.0
            for key in _TOKEN_KEYS:
                bucket[key] += float(to_float(event.get(key), 0.0) or 0.0)
            for key in ("turns", "tool_calls", "cost_usd", "duration_sec"):
                bucket[key] += float(to_float(event.get(key), 0.0) or 0.0)
        stages = {stage: _usage_row(values) for stage, values in sorted(grouped.items())}

    verified = bundle["verified_records"]
    n_verified = len(verified)
    if n_verified == 0:
        counts = as_mapping(meta.get("counts"))
        n_verified = int(to_float(counts.get("verified_records"), 0.0) or 0)
    paper_ids = {
        str(record.get("paper_id") or record.get("paperId") or "").strip()
        for record in verified
        if str(record.get("paper_id") or record.get("paperId") or "").strip()
    }
    n_verified_papers = len(paper_ids)

    per_record = {
        "tokens": safe_div(totals["total_tokens"], n_verified),
        "cost_usd": safe_div(totals["cost_usd"], n_verified),
        "duration_sec": safe_div(totals["duration_sec"], n_verified),
        "tool_calls": safe_div(totals["tool_calls"], n_verified),
    }
    return {
        "run_dir": str(bundle["run_dir"]),
        "source": source,
        **totals,
        "n_verified_records": n_verified,
        "n_verified_papers": n_verified_papers,
        "per_verified_record": per_record,
        "cost_per_verified_record": per_record["cost_usd"],
        "tokens_per_verified_record": per_record["tokens"],
        "stages": stages,
    }


# ---------------------------------------------------------------------------
# Composite evaluation
# ---------------------------------------------------------------------------


def _discover_gold(run_dir: Path) -> Path | None:
    candidates = [
        run_dir / "gold.json",
        run_dir / "gold_records.json",
        REPO_ROOT / "benchmarks" / "gold.json",
        REPO_ROOT / "benchmarks" / "gold_records.json",
        REPO_ROOT / "benchmarks" / "records.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    gold_dir = REPO_ROOT / "benchmarks" / "gold"
    if gold_dir.is_dir():
        matches = sorted(gold_dir.glob("*.json")) + sorted(gold_dir.glob("*.jsonl"))
        if matches:
            return matches[0]
    return None


def discover_gold_path(run_dir: str | Path) -> Path | None:
    """Public host-only gold discovery (run-local first, then benchmarks)."""

    return _discover_gold(Path(run_dir))


def _ordered_paper_scores(bundle: Mapping[str, Any]) -> list[float]:
    records = bundle.get("verified_records") or bundle.get("all_records") or []
    ordered: list[dict[str, Any]] = []
    meta = as_mapping(bundle.get("run_meta"))
    paper_results = meta.get("paper_results")
    if isinstance(paper_results, Sequence) and not isinstance(paper_results, (str, bytes)):
        for item in paper_results:
            if isinstance(item, Mapping):
                ordered.append(dict(item))
    paper_order = [
        str(item.get("paper_id")).strip()
        for item in ordered
        if item.get("paper_id") is not None
    ]
    by_paper: dict[str, list[float]] = {}
    for record in records:
        paper_id = str(record.get("paper_id") or record.get("paperId") or "").strip()
        score = to_float(record.get("s_rev"))
        if not paper_id or score is None:
            continue
        by_paper.setdefault(paper_id, []).append(score)
    if not paper_order:
        paper_order = list(by_paper)
    scores: list[float] = []
    for paper_id in paper_order:
        values = by_paper.get(paper_id)
        if values:
            average = mean(values)
            if average is not None:
                scores.append(average)
    return scores


def evaluate_run_extraction(
    run_dir: str | Path,
    gold_path: str | Path | None = None,
    *,
    contract: Any = None,
    value_rel_tol: float = 0.01,
    label_threshold: float = 0.5,
    drift_window: int = 10,
    pred_source: str = "verified",
    include_fields: bool = True,
) -> dict[str, Any]:
    """Evaluate one completed run against host-only gold annotations.

    ``pred_source`` selects ``verified`` records (default), ``all`` exported
    records, or ``non_rejected`` records.  When gold is unavailable, matching
    and NCNS metrics are ``None`` while review calibration, drift and efficiency
    are still reported.
    """

    bundle = load_run_bundle(Path(run_dir))
    resolved_contract = contract if contract is not None else bundle["contract"]
    gold_file = Path(gold_path) if gold_path is not None else _discover_gold(Path(run_dir))
    gold_records: list[dict[str, Any]] = []
    gold_available = False
    if gold_file is not None:
        if not Path(gold_file).is_file():
            raise FileNotFoundError(f"gold file does not exist: {gold_file}")
        gold_records = load_gold_records(gold_file)
        gold_available = bool(gold_records)

    if pred_source == "all":
        predictions = list(bundle["all_records"])
    elif pred_source == "non_rejected":
        predictions = [
            record
            for record in bundle["all_records"]
            if str(record.get("status") or "").casefold() != "rejected"
        ]
    else:
        predictions = list(bundle["verified_records"])

    matching: dict[str, Any] | None = None
    ncns: dict[str, Any] | None = None
    if gold_available:
        matching = match_records(
            predictions, gold_records, resolved_contract, value_rel_tol=value_rel_tol
        )
        ncns = compute_ncns(matching, resolved_contract, value_rel_tol=value_rel_tol)

    review = compute_review_calibration(
        bundle["all_records"], label_threshold=label_threshold
    )
    drift = compute_long_horizon_drift(_ordered_paper_scores(bundle), drift_window)
    efficiency = summarize_run_efficiency(Path(run_dir))

    coverage: dict[str, Any] | None = None
    if include_fields:
        try:
            from eval.eval_field_importance import (
                compute_coverage_and_wic,
                load_menu_catalog,
            )

            catalog = load_menu_catalog()
            coverage = compute_coverage_and_wic(predictions, None, catalog)
        except (OSError, ValueError):
            coverage = None

    return {
        "run_dir": str(bundle["run_dir"]),
        "gold_path": str(gold_file) if gold_file is not None else None,
        "gold_available": gold_available,
        "pred_source": pred_source,
        "n_pred": len(predictions),
        "n_gold": len(gold_records),
        "matching": matching,
        "ncns": ncns,
        "record_precision": matching["precision"] if matching else None,
        "record_recall": matching["recall"] if matching else None,
        "record_f1": matching["f1"] if matching else None,
        "ncns_strict": ncns["ncns_strict"] if ncns else None,
        "ncns_relaxed": ncns["ncns_relaxed"] if ncns else None,
        "review": review,
        "drift": drift,
        "efficiency": efficiency,
        "wic": coverage.get("wic") if coverage else None,
        "field_coverage": coverage,
        "run_id": bundle["run_meta"].get("run_id"),
        "status": bundle["run_meta"].get("status"),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.eval_extraction",
        description="Score PepForge extraction quality against host-only gold.",
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed run directory.")
    parser.add_argument("--gold", type=Path, default=None, help="Gold records JSON/JSONL/CSV.")
    parser.add_argument(
        "--pred-source",
        choices=("verified", "all", "non_rejected"),
        default="verified",
        help="Which exported records to score (default: verified).",
    )
    parser.add_argument(
        "--value-rel-tol", type=float, default=0.01, help="Relative value tolerance."
    )
    parser.add_argument("--drift-window", type=int, default=10, help="Rolling drift window.")
    parser.add_argument("--out", type=Path, default=None, help="Write the full JSON report here.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    return parser


def _summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    review = as_mapping(payload.get("review"))
    drift = as_mapping(payload.get("drift"))
    efficiency = as_mapping(payload.get("efficiency"))
    return {
        "run_dir": payload.get("run_dir"),
        "gold_available": payload.get("gold_available"),
        "record_precision": payload.get("record_precision"),
        "record_recall": payload.get("record_recall"),
        "record_f1": payload.get("record_f1"),
        "ncns_strict": payload.get("ncns_strict"),
        "ncns_relaxed": payload.get("ncns_relaxed"),
        "s_rev_spearman": review.get("spearman"),
        "s_rev_auroc": review.get("auroc"),
        "drift_slope": drift.get("beta_drift"),
        "wic": payload.get("wic"),
        "total_tokens": efficiency.get("total_tokens"),
        "cost_usd": efficiency.get("cost_usd"),
        "duration_sec": efficiency.get("duration_sec"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for :mod:`eval.eval_extraction`."""

    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        payload = evaluate_run_extraction(
            args.run_dir,
            args.gold,
            value_rel_tol=args.value_rel_tol,
            drift_window=args.drift_window,
            pred_source=args.pred_source,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
        return 2
    summary = _summary(payload)
    if args.out is not None:
        from eval.common import write_json_atomic

        write_json_atomic(args.out, payload)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str))
    else:
        for key, value in summary.items():
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    sys.exit(main())
