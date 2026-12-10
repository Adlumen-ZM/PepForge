"""Host-only evaluation suite for PepForge.

This package runs exclusively on the host/controller, after an agent run has
completed.  It must never be mounted into a runner container, copied into a
runner image, exposed as an agent tool, or returned to an in-progress run.

Modules
-------
``eval.common``
    Run-bundle loading, normalization/unit conversion helpers, pure-Python
    statistics, readonly SQLite access and secret redaction.
``eval.eval_retrieval``
    SVR, screening precision/recall/F-beta/NNR, WSS@r%, downstream yield,
    Pareto frontiers and upstream/downstream correlation.
``eval.eval_extraction``
    Record matching, five-tuple NCNS (strict/relaxed), review calibration,
    long-horizon drift, run efficiency and the composite extraction scorer.
``eval.eval_field_importance``
    Coverage/WIC, normalized entropy/effective information, SQL query utility,
    ML permutation utility and field diagnostics.
``eval.export_errors``
    Missed golds, over-extractions, NCNS mismatches, rejected records, review
    rejection reasons and extraction failures as JSON + Markdown.
``eval.run_matrix``
    Preset loading, git-clean checks, leak-safe Docker command construction and
    atomic ``experiments.csv`` upserts.

All modules expose composable functions and a ``main(argv=None)`` CLI entry
point, e.g. ``python -m eval.eval_retrieval --run-dir <run>``.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "common",
    "eval_extraction",
    "eval_field_importance",
    "eval_retrieval",
    "export_errors",
    "run_matrix",
]
