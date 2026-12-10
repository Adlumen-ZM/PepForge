"""Backend-neutral request, result, usage, and trace contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any


@dataclass(slots=True)
class TaskRequest:
    """One fully staged agent task."""

    task: str
    paper_id: str = "paper"
    workspace: Path = Path("/tmp/work/batch")
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.workspace = Path(self.workspace)
        if not self.task:
            raise ValueError("TaskRequest.task must not be empty")
        if not self.paper_id:
            raise ValueError("TaskRequest.paper_id must not be empty")

    @property
    def prompt(self) -> str:
        """Alias for callers that describe the task as an agent prompt."""

        return self.task


@dataclass(slots=True)
class TokenUsage:
    uncached_input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def input_tokens(self) -> int:
        return self.uncached_input_tokens + self.cached_input_tokens


@dataclass(slots=True)
class TraceRecord:
    """Stable fields persisted for every backend, even when unavailable."""

    turns: int = 0
    tool_calls: int = 0
    uncached_input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    duration_sec: float = 0.0


# A descriptive alias used by orchestration/reporting code.
AgentTrace = TraceRecord


@dataclass(slots=True)
class AgentResult:
    success: bool = False
    output: str = ""
    trace: TraceRecord = field(default_factory=TraceRecord)
    error: str | None = None
    raw: Any = None


class AgentBackend(ABC):
    """Synchronous agent backend with explicit lifecycle management."""

    def __init__(self, config: Any = None) -> None:
        self.config = config

    @abstractmethod
    def run_task(self, request: TaskRequest) -> AgentResult:
        """Execute one task and return normalized output, trace, and errors."""

    @abstractmethod
    def close(self) -> None:
        """Release SDK clients and transport resources."""

    def __enter__(self) -> "AgentBackend":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
