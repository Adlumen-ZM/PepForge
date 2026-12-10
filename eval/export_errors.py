"""Error export for PepForge host-only evaluation.

Collects the four failure classes that matter for curation debugging:

* missed gold records (false negatives) and over-extractions (false positives);
* five-tuple NCNS unit/op/target/value mismatches;
* rejected database records and their review-log rejection reasons;
* extraction timeouts, agent-call failures and zero-record papers.

Everything is written as JSON plus a readable Markdown summary, with ``.env``
secret values redacted.  Database access is strictly read-only.

CLI::

    python -m eval.export_errors --run-dir runs/<experiment>/<run> --out-dir runs/<run>/eval
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from eval.common import (
    as_mapping,
    first_present,
    load_gold_records,
    load_run_bundle,
    record_field_value,
    redact_payload,
    secret_values,
    to_float,
    write_json_atomic,
    write_text_atomic,
)
from eval.eval_extraction import (
    compute_ncns,
    discover_gold_path,
    match_records,
)

__all__ = [
    "build_error_report",
    "collect_extraction_failures",
    "collect_missed_golds",
    "collect_ncns_mismatches",
    "collect_over_extractions",
    "collect_rejected_db_records",
    "collect_review_log_rejections",
    "render_markdown",
    "write_error_report",
]


def _compact(record: Mapping[str, Any], *keys: str) -> dict[str, Any]:
    return {
        key: value
        for key in keys
        if (value := record_field_value(record, key)) is not None and value != ""
    }


def _record_brief(record: Mapping[str, Any]) -> dict[str, Any]:
    brief = _compact(
        record,
        "record_id",
        "paper_id",
        "sequence_normalized",
        "metric_type",
        "metric_value",
        "metric_unit",
        "value_op",
        "target_substrate",
        "s_rev",
        "status",
        "verdict_reason",
        "quote_snippet",
    )
    if "status" not in brief and record.get("status") is not None:
        brief["status"] = record.get("status")
    if "verdict_reason" not in brief and record.get("verdict_reason") is not None:
        brief["verdict_reason"] = record.get("verdict_reason")
    return brief


def collect_missed_golds(matching: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Gold records that the run failed to extract (false negatives)."""

    if not matching:
        return []
    missed = matching.get("unmatched_gold") or matching.get("false_negatives") or []
    return [
        {
            "kind": "missed_gold",
            "record": _record_brief(record),
            "paper_id": record_field_value(record, "paper_id"),
        }
        for record in missed
        if isinstance(record, Mapping)
    ]


def collect_over_extractions(matching: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Predicted records without a matching gold annotation (false positives)."""

    if not matching:
        return []
    extra = matching.get("unmatched_pred") or matching.get("false_positives") or []
    return [
        {
            "kind": "over_extraction",
            "record": _record_brief(record),
            "paper_id": record_field_value(record, "paper_id"),
        }
        for record in extra
        if isinstance(record, Mapping)
    ]


def collect_ncns_mismatches(ncns: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Unit/operator/target/value mismatches from matched five-tuples."""

    if not ncns:
        return []
    mismatches: list[dict[str, Any]] = []
    for pair in ncns.get("per_pair") or []:
        if not isinstance(pair, Mapping):
            continue
        if pair.get("strict") and pair.get("relaxed"):
            continue
        components: list[str] = []
        for mismatch in pair.get("mismatches") or []:
            if isinstance(mismatch, Mapping):
                components.append(str(mismatch.get("component") or mismatch.get("reason")))
        mismatches.append(
            {
                "kind": "ncns_mismatch",
                "index": pair.get("index"),
                "paper_id": pair.get("paper_id"),
                "strict": pair.get("strict"),
                "relaxed": pair.get("relaxed"),
                "components": components,
                "pred": pair.get("pred"),
                "gold": pair.get("gold"),
                "mismatches": pair.get("mismatches") or [],
            }
        )
    return mismatches


def _merge_db_records(bundle: Mapping[str, Any], status: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source in (bundle.get("db_records") or [], bundle.get("all_records") or []):
        for record in source:
            if not isinstance(record, Mapping) or str(record.get("status")) != status:
                continue
            record_id = str(record.get("record_id") or "")
            key = record_id or json.dumps(_record_brief(record), sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            records.append(dict(record))
    return records


def collect_rejected_db_records(
    run_dir: str | Path,
    *,
    bundle: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Rows with ``status='rejected'`` from the readonly database/exports."""

    loaded = bundle if bundle is not None else load_run_bundle(Path(run_dir), include_db=True)
    rejected = _merge_db_records(loaded, "rejected")
    rows: list[dict[str, Any]] = []
    for record in rejected:
        rows.append(
            {
                "kind": "rejected_record",
                "record": _record_brief(record),
                "reason": record.get("verdict_reason"),
                "s_rev": to_float(record.get("s_rev")),
                "paper_id": record_field_value(record, "paper_id"),
            }
        )
    return rows


def collect_review_log_rejections(
    run_dir: str | Path,
    *,
    bundle: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Rejected verdicts recorded in ``review_logs`` (readonly database)."""

    loaded = bundle if bundle is not None else load_run_bundle(Path(run_dir), include_db=True)
    rows: list[dict[str, Any]] = []
    for log in loaded.get("review_logs") or []:
        if not isinstance(log, Mapping) or str(log.get("verdict")) != "rejected":
            continue
        notes = log.get("notes")
        reason = notes or log.get("feedback_json") or "(no reason recorded)"
        rows.append(
            {
                "kind": "review_log_rejection",
                "review_id": log.get("review_id"),
                "record_id": log.get("record_id"),
                "paper_id": log.get("paper_id"),
                "s_rev": to_float(log.get("s_rev")),
                "reason": reason,
                "notes": notes,
                "reviewer": log.get("reviewer"),
                "rubric_version": log.get("rubric_version"),
                "created_at": log.get("created_at"),
            }
        )
    return rows


def collect_extraction_failures(
    run_dir: str | Path,
    *,
    bundle: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Timeouts, failed extraction calls and zero-record papers."""

    loaded = bundle if bundle is not None else load_run_bundle(Path(run_dir))
    meta = as_mapping(loaded.get("run_meta"))
    failures: list[dict[str, Any]] = []

    for event in loaded.get("trace_events") or []:
        if not isinstance(event, Mapping):
            continue
        stage = str(event.get("stage") or "")
        if not stage.startswith("t4"):
            continue
        if event.get("success") is not False:
            continue
        error = str(event.get("error") or "agent call failed")
        lowered = error.casefold()
        failure_type = (
            "timeout"
            if "timeout" in lowered or "timed out" in lowered or "deadline" in lowered
            else "extraction_failure"
        )
        failures.append(
            {
                "kind": failure_type,
                "stage": stage,
                "paper_id": event.get("paper_id"),
                "round": event.get("round"),
                "timestamp": event.get("timestamp"),
                "error": error,
            }
        )

    paper_results = meta.get("paper_results")
    if isinstance(paper_results, Sequence) and not isinstance(paper_results, (str, bytes)):
        for paper in paper_results:
            if not isinstance(paper, Mapping):
                continue
            total_records = to_float(
                first_present(paper, "total_records", "records", default=None)
            )
            if total_records is not None and total_records <= 0:
                failures.append(
                    {
                        "kind": "zero_record_paper",
                        "paper_id": paper.get("paper_id"),
                        "error": "no atomic records were written for this paper",
                        "paper_result": {
                            key: paper.get(key)
                            for key in (
                                "paper_id",
                                "verified",
                                "rejected",
                                "pending",
                                "total_records",
                                "parsed_markdown",
                            )
                            if key in paper
                        },
                    }
                )

    if str(meta.get("status") or "") == "failed" and meta.get("error"):
        failures.append(
            {
                "kind": "run_failed",
                "stage": None,
                "paper_id": None,
                "error": str(meta.get("error")),
                "timestamp": meta.get("failed_at"),
            }
        )
    return failures


def _reason_counts(items: Sequence[Mapping[str, Any]], key: str = "reason") -> list[dict[str, Any]]:
    counter = Counter()
    for item in items:
        reason = item.get(key)
        if isinstance(reason, str) and reason.strip():
            counter[reason.strip()] += 1
    return [
        {"reason": reason, "count": count}
        for reason, count in sorted(counter.items(), key=lambda entry: (-entry[1], entry[0]))
    ]


def build_error_report(
    run_dir: str | Path,
    gold_path: str | Path | None = None,
    *,
    value_rel_tol: float = 0.01,
    max_markdown_items: int = 100,
) -> dict[str, Any]:
    """Build the complete JSON error report for one run (secrets redacted)."""

    directory = Path(run_dir)
    bundle = load_run_bundle(directory, include_db=True)
    resolved_gold = Path(gold_path) if gold_path is not None else discover_gold_path(directory)
    gold_records: list[dict[str, Any]] = []
    if resolved_gold is not None:
        if not Path(resolved_gold).is_file():
            raise FileNotFoundError(f"gold file does not exist: {resolved_gold}")
        gold_records = load_gold_records(resolved_gold)

    matching: dict[str, Any] | None = None
    ncns: dict[str, Any] | None = None
    if gold_records:
        matching = match_records(
            bundle["verified_records"],
            gold_records,
            bundle["contract"],
            value_rel_tol=value_rel_tol,
        )
        ncns = compute_ncns(matching, bundle["contract"], value_rel_tol=value_rel_tol)

    missed = collect_missed_golds(matching)
    over = collect_over_extractions(matching)
    mismatches = collect_ncns_mismatches(ncns)
    rejected = collect_rejected_db_records(directory, bundle=bundle)
    review_rejections = collect_review_log_rejections(directory, bundle=bundle)
    failures = collect_extraction_failures(directory, bundle=bundle)
    timeouts = [item for item in failures if item.get("kind") == "timeout"]

    reason_rows = _reason_counts(rejected)
    review_reason_rows = _reason_counts(review_rejections)
    mismatch_components = Counter(
        component
        for item in mismatches
        for component in item.get("components", [])
        if component
    )

    report = {
        "schema_version": 1,
        "run_dir": str(bundle["run_dir"]),
        "run_id": bundle["run_meta"].get("run_id"),
        "status": bundle["run_meta"].get("status"),
        "gold_path": str(resolved_gold) if resolved_gold is not None else None,
        "gold_available": bool(gold_records),
        "counts": {
            "missed_golds": len(missed),
            "over_extractions": len(over),
            "ncns_mismatches": len(mismatches),
            "rejected_records": len(rejected),
            "review_log_rejections": len(review_rejections),
            "extraction_failures": len(failures),
            "timeouts": len(timeouts),
            "zero_record_papers": sum(
                1 for item in failures if item.get("kind") == "zero_record_paper"
            ),
        },
        "matching": {
            "n_pred": matching["n_pred"] if matching else None,
            "n_gold": matching["n_gold"] if matching else None,
            "tp": matching["tp"] if matching else None,
            "precision": matching["precision"] if matching else None,
            "recall": matching["recall"] if matching else None,
            "f1": matching["f1"] if matching else None,
        },
        "ncns": (
            {
                "n_pairs": ncns["n_pairs"],
                "ncns_strict": ncns["ncns_strict"],
                "ncns_relaxed": ncns["ncns_relaxed"],
                "mismatch_breakdown": ncns["mismatch_breakdown"],
                "component_counts": dict(sorted(mismatch_components.items())),
            }
            if ncns
            else None
        ),
        "missed_golds": missed,
        "over_extractions": over,
        "ncns_mismatches": mismatches,
        "rejected_records": rejected,
        "review_log_rejections": review_rejections,
        "rejection_reasons": reason_rows,
        "review_rejection_reasons": review_reason_rows,
        "extraction_failures": failures,
        "max_markdown_items": max(1, int(max_markdown_items)),
    }
    return redact_payload(report, secret_values())


def _md_cell(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    return text.strip()


def _render_items(items: Sequence[Mapping[str, Any]], max_items: int) -> list[str]:
    lines: list[str] = []
    for item in items[:max_items]:
        if item.get("kind") in {"missed_gold", "over_extraction", "rejected_record"}:
            record = as_mapping(item.get("record"))
            lines.append(
                "- `%s` %s :: %s %s %s — %s"
                % (
                    _md_cell(record.get("paper_id")),
                    _md_cell(record.get("sequence_normalized") or "(no sequence)"),
                    _md_cell(record.get("metric_type") or "(metric)"),
                    _md_cell(record.get("value_op") or "="),
                    _md_cell(
                        "%s %s"
                        % (
                            record.get("metric_value") if record.get("metric_value") is not None else "",
                            record.get("metric_unit") or "",
                        )
                    ).strip(),
                    _md_cell(
                        record.get("verdict_reason")
                        or record.get("target_substrate")
                        or record.get("status")
                        or ""
                    ),
                )
            )
        elif item.get("kind") == "ncns_mismatch":
            pred = as_mapping(item.get("pred"))
            gold = as_mapping(item.get("gold"))
            lines.append(
                "- `%s` pair #%s: %s | pred %s %s %s vs gold %s %s %s"
                % (
                    _md_cell(item.get("paper_id")),
                    _md_cell(item.get("index")),
                    _md_cell(", ".join(item.get("components", []))),
                    _md_cell(pred.get("value")),
                    _md_cell(pred.get("unit")),
                    _md_cell(pred.get("value_op")),
                    _md_cell(gold.get("value")),
                    _md_cell(gold.get("unit")),
                    _md_cell(gold.get("value_op")),
                )
            )
        elif item.get("kind") == "review_log_rejection":
            lines.append(
                "- `%s` s_rev=%s: %s"
                % (
                    _md_cell(item.get("record_id")),
                    _md_cell(item.get("s_rev")),
                    _md_cell(item.get("reason")),
                )
            )
        else:
            lines.append(
                "- [%s] stage=%s paper=%s: %s"
                % (
                    _md_cell(item.get("kind")),
                    _md_cell(item.get("stage")),
                    _md_cell(item.get("paper_id")),
                    _md_cell(item.get("error") or item.get("error_reason")),
                )
            )
    if len(items) > max_items:
        lines.append(f"- … {len(items) - max_items} more item(s) in the JSON report")
    return lines


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a readable Markdown summary from an error report."""

    counts = as_mapping(report.get("counts"))
    max_items = int(to_float(report.get("max_markdown_items"), 100.0) or 100)
    lines = [
        "# PepForge error report",
        "",
        "Run: `%s`" % _md_cell(report.get("run_dir")),
        "",
        "Status: `%s`  Gold: `%s`" % (_md_cell(report.get("status")), _md_cell(report.get("gold_path"))),
        "",
        "## Summary",
        "",
        "| Category | Count |",
        "| --- | ---: |",
    ]
    for label in (
        "missed_golds",
        "over_extractions",
        "ncns_mismatches",
        "rejected_records",
        "review_log_rejections",
        "extraction_failures",
        "timeouts",
        "zero_record_papers",
    ):
        lines.append("| %s | %d |" % (label, int(counts.get(label, 0) or 0)))
    matching = as_mapping(report.get("matching"))
    if matching:
        lines.extend(
            [
                "",
                "Matching precision: %s / recall: %s / F1: %s"
                % (
                    _md_cell(matching.get("precision")),
                    _md_cell(matching.get("recall")),
                    _md_cell(matching.get("f1")),
                ),
            ]
        )
    ncns = as_mapping(report.get("ncns"))
    if ncns:
        lines.append(
            "NCNS strict: %s / relaxed: %s"
            % (_md_cell(ncns.get("ncns_strict")), _md_cell(ncns.get("ncns_relaxed")))
        )

    sections = (
        ("Missed golds (false negatives)", "missed_golds"),
        ("Over-extractions (false positives)", "over_extractions"),
        ("NCNS mismatches", "ncns_mismatches"),
        ("Rejected records", "rejected_records"),
        ("Review-log rejections", "review_log_rejections"),
        ("Extraction failures / timeouts", "extraction_failures"),
    )
    for title, key in sections:
        lines.extend(["", f"## {title}", ""])
        items = report.get(key) or []
        if items:
            lines.extend(_render_items(items, max_items))
        else:
            lines.append("- none")

    reasons = report.get("rejection_reasons") or []
    lines.extend(["", "## Rejection reason counts", ""])
    if reasons:
        for row in reasons[:max_items]:
            lines.append("- (%s) %s" % (_md_cell(row.get("count")), _md_cell(row.get("reason"))))
    else:
        lines.append("- none")

    lines.append("")
    return "\n".join(lines)


def write_error_report(
    report: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, str]:
    """Atomically write ``error_report.json`` and ``error_report.md``."""

    directory = Path(output_dir)
    json_path = directory / "error_report.json"
    markdown_path = directory / "error_report.md"
    safe_report = redact_payload(dict(report), secret_values())
    write_json_atomic(json_path, safe_report)
    write_text_atomic(markdown_path, render_markdown(safe_report))
    return {"json": str(json_path), "markdown": str(markdown_path)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.export_errors",
        description="Export PepForge extraction errors as JSON and Markdown.",
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed run directory.")
    parser.add_argument("--gold", type=Path, default=None, help="Host-only gold records.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: <run-dir>/eval).",
    )
    parser.add_argument(
        "--value-rel-tol", type=float, default=0.01, help="Relative value tolerance."
    )
    parser.add_argument(
        "--max-markdown-items", type=int, default=100, help="Per-section Markdown item cap."
    )
    parser.add_argument("--json", action="store_true", help="Emit the report JSON to stdout.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for :mod:`eval.export_errors`."""

    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        report = build_error_report(
            args.run_dir,
            args.gold,
            value_rel_tol=args.value_rel_tol,
            max_markdown_items=args.max_markdown_items,
        )
        output_dir = args.out_dir or (Path(args.run_dir) / "eval")
        paths = write_error_report(report, output_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
        return 2
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True, default=str))
    else:
        print(f"JSON report: {paths['json']}")
        print(f"Markdown summary: {paths['markdown']}")
        for label, count in report["counts"].items():
            print(f"{label}: {count}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    sys.exit(main())
