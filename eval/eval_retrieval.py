"""Retrieval-stage metrics for PepForge host-only evaluation.

Everything here is pure Python: no numpy/scipy is required.  The module covers
query validity (SVR), screening precision/recall/F-beta/NNR, work-saved-at-recall
(WSS@r%), downstream yield (papers/candidates), Pareto fronts and upstream to
downstream correlation.

CLI::

    python -m eval.eval_retrieval --run-dir runs/<experiment>/<run> --json
    python -m eval.eval_retrieval --pred predicted.json --gold gold.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from eval.common import (
    as_mapping,
    clamp,
    first_present,
    load_run_bundle,
    pearson_r,
    safe_div,
    spearman_rho,
    to_float,
)

__all__ = [
    "compute_downstream_pool_metrics",
    "compute_pareto_frontier",
    "compute_retrieval_metrics",
    "compute_svr",
    "compute_wss_at_recall",
    "correlate_upstream_downstream",
    "svr_breakdown",
]


# ---------------------------------------------------------------------------
# SVR
# ---------------------------------------------------------------------------


def _query_valid(item: Any) -> bool:
    if isinstance(item, str):
        return bool(item.strip())
    if isinstance(item, Mapping):
        for key in ("valid", "is_valid", "success", "ok"):
            if key in item:
                return bool(item[key])
        status = first_present(item, "status", "outcome", "state", default=None)
        if isinstance(status, str):
            token = status.strip().casefold().replace(" ", "_")
            if token in {"valid", "ok", "success", "succeeded", "completed", "complete"}:
                return True
            if token in {"invalid", "failed", "failure", "error", "rejected", "empty"}:
                return False
        error = item.get("error")
        if error not in (None, "", False):
            return False
        results = first_present(item, "results", "papers", "hits", "records", "documents")
        if isinstance(results, Sequence) and not isinstance(results, (str, bytes)):
            return len(results) > 0
        for key in ("query", "text", "sql", "prompt"):
            if isinstance(item.get(key), str):
                return bool(item[key].strip())
    return bool(item)


def svr_breakdown(query_results: Any) -> dict[str, Any]:
    """Return ``valid_queries``, ``total_generated`` and the SVR ratio."""

    if isinstance(query_results, Mapping):
        explicit_valid = first_present(
            query_results, "valid_queries", "valid", "n_valid", default=None
        )
        explicit_total = first_present(
            query_results, "total_generated", "total", "generated", "n_total", default=None
        )
        if explicit_total is not None:
            total = int(to_float(explicit_total, 0.0) or 0)
            valid = int(to_float(explicit_valid, 0.0) or 0)
            return {
                "valid_queries": valid,
                "total_generated": total,
                "svr": safe_div(valid, total),
            }
        queries = first_present(
            query_results, "queries", "query_results", "generated", "items", default=None
        )
        if queries is None:
            queries = []
    elif isinstance(query_results, (int, float)) and not isinstance(query_results, bool):
        total = int(query_results)
        return {"valid_queries": total, "total_generated": total, "svr": 1.0 if total else None}
    elif isinstance(query_results, (str, bytes)):
        queries = [query_results.decode() if isinstance(query_results, bytes) else query_results]
    else:
        queries = list(query_results or [])

    if isinstance(queries, Mapping):
        queries = list(queries.values())
    valid = sum(1 for item in queries if _query_valid(item))
    total = len(queries)
    return {
        "valid_queries": valid,
        "total_generated": total,
        "svr": safe_div(valid, total),
    }


def compute_svr(query_results: Any) -> float | None:
    """Search-validity rate: ``valid_queries / total_generated``.

    Accepts a list of query strings/result dicts, a mapping with explicit
    counters, or a generated-query count.  Returns ``None`` when nothing was
    generated.
    """

    return svr_breakdown(query_results)["svr"]


# ---------------------------------------------------------------------------
# Screening / retrieval classification metrics
# ---------------------------------------------------------------------------


def _identifier_set(values: Any) -> set[str]:
    if values is None:
        return set()
    if isinstance(values, (str, bytes)):
        return {str(values).strip().casefold()} if str(values).strip() else set()
    if isinstance(values, Mapping):
        values = list(values.keys())
    identifiers: set[str] = set()
    for item in values:
        if isinstance(item, Mapping):
            identifier = first_present(
                item, "paper_id", "paperId", "id", "doc_id", "pmid", "doi", default=None
            )
        else:
            identifier = item
        if identifier is None:
            continue
        text = str(identifier).strip().casefold()
        if text:
            identifiers.add(text)
    return identifiers


def compute_retrieval_metrics(
    predicted_ids: Any,
    gold_relevant_ids: Any,
    total_pool_ids: Any = None,
    beta_values: Sequence[float] = (2.0, 3.0),
) -> dict[str, Any]:
    """Confusion counts, precision, recall, F-beta variants and NNR.

    ``tn``/``fn`` are computed against ``total_pool_ids`` when supplied; without
    a pool, ``tn`` is 0 and every gold item is still counted as ``fn`` when
    missed.  ``nnr = (tp + fp) / tp`` is ``None`` when nothing relevant was
    retrieved.
    """

    predicted = _identifier_set(predicted_ids)
    gold = _identifier_set(gold_relevant_ids)
    pool_size: int | None = None
    if isinstance(total_pool_ids, (int, float)) and not isinstance(total_pool_ids, bool):
        pool_size = max(0, int(total_pool_ids))
        universe = predicted | gold
    else:
        universe = (
            _identifier_set(total_pool_ids) if total_pool_ids is not None else (predicted | gold)
        )

    true_positive = len(predicted & gold)
    false_positive = len(predicted - gold)
    false_negative = len(gold - predicted)
    if pool_size is not None:
        true_negative = max(0, pool_size - len(predicted | gold))
    else:
        true_negative = len(universe - predicted - gold) if total_pool_ids is not None else 0

    precision = safe_div(true_positive, true_positive + false_positive)
    recall = safe_div(true_positive, true_positive + false_negative)
    f_beta: dict[str, float | None] = {}
    for beta in beta_values:
        beta_float = float(beta)
        label = "F%s" % (("%g" % beta_float))
        if precision is None or recall is None:
            f_beta[label] = None
            continue
        beta_squared = beta_float * beta_float
        denominator = beta_squared * precision + recall
        f_beta[label] = safe_div(
            (1.0 + beta_squared) * precision * recall, denominator, default=0.0
        )
    nnr = safe_div(true_positive + false_positive, true_positive)

    return {
        "tp": true_positive,
        "fp": false_positive,
        "tn": true_negative,
        "fn": false_negative,
        "n_predicted": len(predicted),
        "n_gold": len(gold),
        "n_pool": len(universe),
        "precision": precision,
        "recall": recall,
        "f_beta": f_beta,
        "f2": f_beta.get("F2"),
        "f3": f_beta.get("F3"),
        "nnr": nnr,
    }


# ---------------------------------------------------------------------------
# WSS@r%
# ---------------------------------------------------------------------------


def _truthy_label(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) > 0
    if isinstance(value, str):
        return value.strip().casefold() in {"1", "true", "yes", "relevant", "gold", "positive"}
    return bool(value)


def _extract_binary_inputs(records: Sequence[Mapping[str, Any]]) -> tuple[list[int], list[int]]:
    predictions: list[int] = []
    gold: list[int] = []
    for record in records:
        pred_value = first_present(
            record, "pred", "predicted", "prediction", "included", "screened_in", default=None
        )
        gold_value = first_present(
            record, "gold", "relevant", "label", "y_true", "is_relevant", default=None
        )
        if gold_value is None:
            raise ValueError("each binary record needs a 'gold'/'relevant'/'label' value")
        gold.append(1 if _truthy_label(gold_value) else 0)
        predictions.append(1 if pred_value is not None and _truthy_label(pred_value) else 0)
    return predictions, gold


def _extract_ranked_inputs(records: Sequence[Mapping[str, Any]]) -> tuple[list[float], list[int]]:
    scores: list[float] = []
    labels: list[int] = []
    for record in records:
        score = first_present(
            record, "score", "s_rev", "confidence", "probability", "pred_score", default=None
        )
        label = first_present(
            record, "gold", "relevant", "label", "y_true", "is_relevant", default=None
        )
        score_number = to_float(score)
        if score_number is None or label is None:
            continue
        scores.append(score_number)
        labels.append(1 if _truthy_label(label) else 0)
    return scores, labels


def _wss_from_counts(tp: int, fp: int, tn: int, fn: int, target_recall: float) -> float | None:
    total = tp + fp + tn + fn
    if total == 0:
        return None
    return (tn + fn) / total - (1.0 - target_recall)


def compute_wss_at_recall(
    records_or_scores: Any,
    target_recall: float = 0.95,
) -> dict[str, Any]:
    """Cohen (2006) work-saved-at-recall with an operating cutoff.

    Two input shapes are supported:

    * binary evaluations: dicts with ``pred`` and ``gold`` labels;
    * ranked scores: dicts with ``score`` (or ``s_rev``/``confidence``) and a
      ``gold``/``label`` value; the minimal score cutoff reaching
      ``target_recall`` is selected (ties are included together).

    Returns ``wss`` (``WSS@r%``), the achieved recall/precision, the confusion
    counts and the cutoff (``None`` for binary input).
    """

    target = clamp(float(target_recall))
    if isinstance(records_or_scores, Mapping):
        payload = records_or_scores
        if all(key in payload for key in ("tp", "fp", "tn", "fn")):
            tp = int(to_float(payload.get("tp"), 0.0) or 0)
            fp = int(to_float(payload.get("fp"), 0.0) or 0)
            tn = int(to_float(payload.get("tn"), 0.0) or 0)
            fn = int(to_float(payload.get("fn"), 0.0) or 0)
            return {
                "wss": _wss_from_counts(tp, fp, tn, fn, target),
                "wss_at_recall": _wss_from_counts(tp, fp, tn, fn, target),
                "target_recall": target,
                "recall": safe_div(tp, tp + fn),
                "precision": safe_div(tp, tp + fp),
                "cutoff": None,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "n": tp + fp + tn + fn,
                "mode": "counts",
            }
        if "labels" in payload or "y_true" in payload:
            labels = payload.get("labels", payload.get("y_true"))
            scores = payload.get("scores", payload.get("y_score"))
            records_or_scores = [
                {"gold": label, "score": score}
                for label, score in zip(list(labels or []), list(scores or []))
            ]
        elif "records" in payload:
            records_or_scores = payload["records"]
        else:
            raise ValueError("unsupported WSS mapping input")
    if isinstance(records_or_scores, Sequence) and not isinstance(
        records_or_scores, (str, bytes, bytearray)
    ):
        raw_records = list(records_or_scores)
    else:
        raise TypeError("records_or_scores must be a sequence or mapping")

    if not raw_records:
        return {
            "wss": None,
            "wss_at_recall": None,
            "target_recall": target,
            "recall": None,
            "precision": None,
            "cutoff": None,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "n": 0,
            "mode": "empty",
        }

    first = raw_records[0]
    records: list[dict[str, Any]] = []
    for item in raw_records:
        if isinstance(item, Mapping):
            records.append(dict(item))
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) == 2:
            records.append({"score": item[0], "gold": item[1]})
        else:
            raise TypeError("WSS records must be mappings or (score, label) pairs")

    ranked = any(
        first_present(record, "score", "s_rev", "confidence", "probability", "pred_score") is not None
        for record in records
    ) and not all(
        first_present(record, "pred", "predicted", "prediction", "included") is not None
        for record in records
    )

    if ranked:
        scores, labels = _extract_ranked_inputs(records)
        total_positive = sum(labels)
        if not labels or total_positive == 0:
            return {
                "wss": None,
                "wss_at_recall": None,
                "target_recall": target,
                "recall": None,
                "precision": None,
                "cutoff": None,
                "tp": 0,
                "fp": len(labels),
                "tn": sum(1 for label in labels if label == 0),
                "fn": 0,
                "n": len(labels),
                "mode": "ranked",
            }
        order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
        best_cutoff = scores[order[0]] if order else None
        true_positive = 0
        predicted_positive = 0
        chosen_index = None
        index = 0
        while index < len(order):
            group_score = scores[order[index]]
            group_end = index
            while group_end < len(order) and scores[order[group_end]] == group_score:
                group_end += 1
            for position in range(index, group_end):
                predicted_positive += 1
                true_positive += labels[order[position]]
            if true_positive / total_positive >= target:
                chosen_index = group_end - 1
                best_cutoff = group_score
                break
            index = group_end
        if chosen_index is None:
            best_cutoff = min(scores)
            predicted_positive = len(scores)
            true_positive = total_positive
        n_total = len(labels)
        tp = true_positive
        fn = total_positive - tp
        fp = predicted_positive - tp
        tn = n_total - tp - fp - fn
        wss = _wss_from_counts(tp, fp, tn, fn, target)
        return {
            "wss": wss,
            "wss_at_recall": wss,
            "target_recall": target,
            "recall": safe_div(tp, tp + fn),
            "precision": safe_div(tp, tp + fp),
            "cutoff": best_cutoff,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "n": n_total,
            "mode": "ranked",
        }

    predictions, labels = _extract_binary_inputs(records)
    tp = sum(1 for pred, label in zip(predictions, labels) if pred and label)
    fp = sum(1 for pred, label in zip(predictions, labels) if pred and not label)
    fn = sum(1 for pred, label in zip(predictions, labels) if not pred and label)
    tn = sum(1 for pred, label in zip(predictions, labels) if not pred and not label)
    wss = _wss_from_counts(tp, fp, tn, fn, target)
    return {
        "wss": wss,
        "wss_at_recall": wss,
        "target_recall": target,
        "recall": safe_div(tp, tp + fn),
        "precision": safe_div(tp, tp + fp),
        "cutoff": None,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n": tp + fp + tn + fn,
        "mode": "binary",
    }


# ---------------------------------------------------------------------------
# Downstream pool metrics
# ---------------------------------------------------------------------------


def _load_bundle(run_dir: str | Path) -> dict[str, Any]:
    return load_run_bundle(Path(run_dir))


def compute_downstream_pool_metrics(run_dir: str | Path) -> dict[str, Any]:
    """Yield metrics from candidates/screened artifacts plus verified records.

    ``n_cand`` is the generated candidate pool, ``n_ver`` the verified record
    count, ``n_eff`` the number of papers contributing at least one verified
    record, ``vrpp = n_ver / n_eff`` and ``ephr = n_eff / n_cand``.
    """

    bundle = _load_bundle(run_dir)
    candidates = bundle["candidate_papers"]
    screened = bundle["screened_papers"]
    verified = bundle["verified_records"]

    n_cand = len(candidates)
    if n_cand == 0:
        n_cand = int(to_float(as_mapping(bundle["candidates"]).get("count"), 0.0) or 0)
    n_ver = len(verified)
    if n_ver == 0:
        counts = as_mapping(as_mapping(bundle["run_meta"]).get("counts"))
        n_ver = int(to_float(counts.get("verified_records"), 0.0) or 0)

    verified_papers = {
        str(record.get("paper_id") or record.get("paperId") or "").strip().casefold()
        for record in verified
        if str(record.get("paper_id") or record.get("paperId") or "").strip()
    }
    n_eff = len(verified_papers)

    n_screened = len(screened)
    if n_screened == 0:
        n_screened = int(
            to_float(as_mapping(bundle["screened"]).get("advanced"), 0.0) or 0
        )

    return {
        "run_dir": str(bundle["run_dir"]),
        "n_cand": n_cand,
        "n_screened": n_screened,
        "n_parsed": int(
            to_float(
                as_mapping(as_mapping(bundle["run_meta"]).get("counts")).get("parsed_papers"),
                0.0,
            )
            or 0
        ),
        "n_ver": n_ver,
        "n_eff": n_eff,
        "vrpp": safe_div(n_ver, n_eff),
        "ephr": safe_div(n_eff, n_cand),
        "n_verified_papers": n_eff,
        "n_candidates": n_cand,
        "n_verified_records": n_ver,
    }


# ---------------------------------------------------------------------------
# Pareto frontier and correlation
# ---------------------------------------------------------------------------


def _point_pair(point: Any) -> tuple[float, float] | None:
    if isinstance(point, Mapping):
        ephr = to_float(first_present(point, "ephr", "x", default=None))
        n_cand = to_float(first_present(point, "n_cand", "n_candidates", "y", default=None))
    elif isinstance(point, Sequence) and not isinstance(point, (str, bytes)) and len(point) >= 2:
        ephr = to_float(point[0])
        n_cand = to_float(point[1])
    else:
        return None
    if ephr is None or n_cand is None:
        return None
    return ephr, n_cand


def compute_pareto_frontier(points: Sequence[Any]) -> list[dict[str, Any]]:
    """Non-dominated ``(ephr, n_cand)`` points when maximizing both objectives.

    Duplicate coordinates are collapsed.  The frontier is returned ascending by
    ``ephr`` with an explicit ``dominated`` flag (always ``False``) so it can be
    plotted or joined back to run rows.
    """

    candidates: list[tuple[float, float, Any]] = []
    seen: set[tuple[float, float]] = set()
    for point in points:
        pair = _point_pair(point)
        if pair is None:
            continue
        if pair in seen:
            continue
        seen.add(pair)
        candidates.append((pair[0], pair[1], point))

    frontier: list[dict[str, Any]] = []
    best_candidates = -float("inf")
    for ephr, n_cand, original in sorted(candidates, key=lambda item: (-item[0], -item[1])):
        if n_cand > best_candidates:
            best_candidates = n_cand
            row: dict[str, Any] = dict(original) if isinstance(original, Mapping) else {}
            row["ephr"] = ephr
            row["n_cand"] = int(n_cand) if float(n_cand).is_integer() else n_cand
            row["dominated"] = False
            frontier.append(row)
    frontier.sort(key=lambda row: (row["ephr"], row["n_cand"]))
    return frontier


def _row_metric(row: Mapping[str, Any], names: Sequence[str]) -> float | None:
    for name in names:
        current: Any = row
        for part in name.split("."):
            if isinstance(current, Mapping) and part in current:
                current = current[part]
            elif isinstance(current, (list, tuple)) and part.isdigit():
                index = int(part)
                current = current[index] if index < len(current) else None
            else:
                current = None
                break
        number = to_float(current)
        if number is not None:
            return number
    return None


def correlate_upstream_downstream(run_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pearson/Spearman correlations between retrieval and downstream yield.

    Pairwise metrics: ``f2`` vs ``ephr``/``vrpp`` and ``nnr`` vs
    ``ephr``/``vrpp``.  Rows may nest metrics (e.g. ``f_beta.F2`` or
    ``retrieval.f2``).
    """

    upstream_names = {
        "f2": ("f2", "F2", "f_beta.F2", "retrieval.f2", "retrieval.f_beta.F2", "metrics.f2"),
        "nnr": ("nnr", "NNR", "retrieval.nnr", "metrics.nnr"),
    }
    downstream_names = {
        "ephr": ("ephr", "EPHR", "downstream.ephr", "pool.ephr"),
        "vrpp": ("vrpp", "VRPP", "downstream.vrpp", "pool.vrpp"),
    }

    columns: dict[str, list[float | None]] = {}
    for group in (upstream_names, downstream_names):
        for key, names in group.items():
            columns[key] = [_row_metric(row, names) for row in run_rows]

    pairs: dict[str, dict[str, Any]] = {}
    for upstream, _ in upstream_names.items():
        for downstream, _ in downstream_names.items():
            x_values = columns[upstream]
            y_values = columns[downstream]
            valid = [
                (x, y)
                for x, y in zip(x_values, y_values)
                if x is not None and y is not None
            ]
            pairs[f"{upstream}_{downstream}"] = {
                "n": len(valid),
                "pearson": pearson_r([x for x, _ in valid], [y for _, y in valid]),
                "spearman": spearman_rho([x for x, _ in valid], [y for _, y in valid]),
            }

    return {
        "n_rows": len(run_rows),
        "pairs": pairs,
        "pearson": {key: value["pearson"] for key, value in pairs.items()},
        "spearman": {key: value["spearman"] for key, value in pairs.items()},
        "upstream": {key: values for key, values in columns.items() if key in upstream_names},
        "downstream": {
            key: values for key, values in columns.items() if key in downstream_names
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.eval_retrieval",
        description="Compute PepForge retrieval-stage metrics.",
    )
    parser.add_argument("--run-dir", type=Path, default=None, help="Completed run directory.")
    parser.add_argument("--pred", type=Path, default=None, help="Predicted paper IDs (JSON/CSV).")
    parser.add_argument("--gold", type=Path, default=None, help="Gold paper IDs (JSON/CSV).")
    parser.add_argument("--pool", type=Path, default=None, help="Optional total candidate pool.")
    parser.add_argument(
        "--beta",
        type=float,
        action="append",
        default=[],
        help="F-beta value; repeatable (defaults to 2 and 3).",
    )
    parser.add_argument(
        "--target-recall", type=float, default=0.95, help="WSS target recall (default 0.95)."
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    return parser


def _load_id_list(path: Path | None) -> list[Any]:
    if path is None:
        return []
    if path.suffix.casefold() == ".csv":
        import csv

        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        return [row for row in rows]
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, Mapping):
        for key in ("paper_ids", "ids", "predicted_ids", "gold_relevant_ids", "papers"):
            if key in payload:
                return list(payload[key])
        return list(payload.keys())
    return list(payload)


def _paper_ids_from_bundle(bundle: Mapping[str, Any]) -> list[str]:
    return [
        str(item.get("paper_id"))
        for item in bundle.get("candidate_papers", [])
        if item.get("paper_id")
    ]


def _paper_ids_from_records(records: Sequence[Mapping[str, Any]]) -> list[str]:
    identifiers: list[str] = []
    for record in records:
        paper_id = first_present(record, "paper_id", "paperId", "doi", "pmid", default=None)
        if paper_id is not None:
            identifiers.append(str(paper_id))
    return identifiers


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for :mod:`eval.eval_retrieval`."""

    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    betas = tuple(args.beta) if args.beta else (2.0, 3.0)
    payload: dict[str, Any] = {}

    if args.run_dir is not None:
        bundle = load_run_bundle(args.run_dir)
        pool = _paper_ids_from_bundle(bundle)
        verified_ids = _paper_ids_from_records(bundle["verified_records"])
        payload["downstream"] = compute_downstream_pool_metrics(args.run_dir)
        payload["downstream"]["pareto_self"] = compute_pareto_frontier(
            [
                {
                    "ephr": payload["downstream"]["ephr"],
                    "n_cand": payload["downstream"]["n_cand"],
                }
            ]
        )
        if verified_ids:
            payload["retrieval_vs_verified"] = compute_retrieval_metrics(
                verified_ids, pool, pool, beta_values=betas
            )
        if args.gold is not None:
            gold_ids = _load_id_list(args.gold)
            predicted_ids = _load_id_list(args.pred) or verified_ids
            pool_ids = _load_id_list(args.pool) or pool
            payload["screening"] = compute_retrieval_metrics(
                predicted_ids, gold_ids, pool_ids, beta_values=betas
            )
            labels = set(_identifier_set(gold_ids))
            binary_records = [
                {"pred": paper_id in set(_identifier_set(predicted_ids)), "gold": paper_id in labels}
                for paper_id in (_identifier_set(pool_ids) or labels)
            ]
            payload["wss"] = compute_wss_at_recall(binary_records, args.target_recall)
        payload["svr"] = svr_breakdown(bundle["trace_events"])
    elif args.pred is not None and args.gold is not None:
        predicted_ids = _load_id_list(args.pred)
        gold_ids = _load_id_list(args.gold)
        pool_ids = _load_id_list(args.pool)
        payload["screening"] = compute_retrieval_metrics(
            predicted_ids, gold_ids, pool_ids or None, beta_values=betas
        )
        payload["svr"] = compute_svr(predicted_ids)
    else:
        parser.error("provide --run-dir or both --pred and --gold")
        return 2

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str))
    else:
        for key, value in payload.items():
            print(f"{key}: {json.dumps(value, default=str, sort_keys=True)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    sys.exit(main())
