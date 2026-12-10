"""PepForge runner interfaces and orchestration entry points.

The implementation is imported lazily so that lightweight consumers such as
``runner.sandbox`` remain importable on a host without the optional pipeline
dependencies installed.
"""

from __future__ import annotations

from typing import Any

__all__ = ["Orchestrator", "build_backend", "run_pipeline"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import orchestrate

        return getattr(orchestrate, name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
