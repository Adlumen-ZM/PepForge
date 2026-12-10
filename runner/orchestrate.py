"""Validate one experiment and materialize reproducible dry-run metadata."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from configs.schema import PepForgeConfig, dump_resolved_config, load_config


def _run_directory(cfg: PepForgeConfig, requested: Path | None) -> Path:
    if requested is not None:
        return requested
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    return Path("runs") / cfg.experiment.name / f"{timestamp}_{uuid.uuid4().hex[:8]}"


def _write_run_meta(
    cfg: PepForgeConfig,
    run_dir: Path,
    config_path: Path | None,
    dry_run: bool,
) -> Path:
    output_path = run_dir / "run_meta.json"
    metadata = {
        "run_id": uuid.uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": cfg.experiment.name,
        "seed": cfg.experiment.seed,
        "status": "validated",
        "dry_run": dry_run,
        "config_path": str(config_path.resolve()) if config_path is not None else None,
        "python_version": platform.python_version(),
        "command": [sys.executable, *sys.argv],
    }
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a PepForge preset and write resolved dry-run metadata."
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.dry_run:
        parser.error("live orchestration is implemented in Step 2; Step 1 requires --dry-run")

    try:
        cfg = load_config(preset_path=args.config, overrides=args.overrides)
        run_dir = _run_directory(cfg, args.run_dir)
        config_output = dump_resolved_config(cfg, run_dir)
        meta_output = _write_run_meta(cfg, run_dir, args.config, args.dry_run)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Validated configuration: {cfg.experiment.name}")
    print(f"Resolved config: {config_output}")
    print(f"Run metadata: {meta_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
