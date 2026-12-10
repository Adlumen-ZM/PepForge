"""Backend-neutral request, result, usage, and trace contracts."""

from __future__ import annotations

import asyncio
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, TypeVar


@dataclass(slots=True)
class TaskRequest:
    """One fully staged agent task."""

    task: str
    paper_id: str = "paper"
    workspace: Path = Path("/tmp/work/batch")
    metadata: dict[str, Any] = field(default_factory=dict)
    system_prompt: str | None = None
    model: str | None = None
    mcp_servers: dict[str, dict[str, Any]] = field(default_factory=dict)
    tools: list[str] | dict[str, Any] | None = None
    allowed_tools: list[str] | None = None
    disallowed_tools: list[str] = field(default_factory=list)
    max_turns: int | None = None
    timeout_sec: int | None = None
    reasoning_effort: str | None = None
    setting_sources: list[str] | None = None
    claude_config_dir: Path | None = None
    codex_home: Path | None = None
    env: dict[str, str] = field(default_factory=dict)
    json_schema: dict[str, Any] | None = None
    skills: list[str] | Literal["all"] | None = None
    add_dirs: list[Path] = field(default_factory=list)
    sandbox_mode: Literal["read_only", "workspace_write", "full_access"] | None = None

    def __post_init__(self) -> None:
        self.workspace = Path(self.workspace)
        self.claude_config_dir = (
            Path(self.claude_config_dir) if self.claude_config_dir is not None else None
        )
        self.codex_home = Path(self.codex_home) if self.codex_home is not None else None
        self.add_dirs = [Path(path) for path in self.add_dirs]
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
    reasoning_output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    session_id: str | None = None


# A descriptive alias used by orchestration/reporting code.
AgentTrace = TraceRecord


@dataclass(slots=True)
class AgentResult:
    success: bool = False
    output: str = ""
    trace: TraceRecord = field(default_factory=TraceRecord)
    error: str | None = None
    raw: Any = None
    structured_output: Any = None
    session_id: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)


_ResultT = TypeVar("_ResultT")


def _run_coroutine_sync(factory: Callable[[], Awaitable[_ResultT]]) -> _ResultT:
    """Run a coroutine from synchronous code, including inside a running loop.

    A fresh thread owns the second event loop in the latter case; attempting to
    nest ``asyncio.run`` in the current thread would raise ``RuntimeError``.
    """

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(factory())

    outcome: list[_ResultT] = []
    failures: list[BaseException] = []

    def worker() -> None:
        try:
            outcome.append(asyncio.run(factory()))
        except BaseException as exc:  # propagate SDK and cancellation errors below
            failures.append(exc)

    thread = threading.Thread(target=worker, daemon=True, name="pepforge-backend-async")
    thread.start()
    thread.join()
    if failures:
        raise failures[0]
    if not outcome:  # defensive: a worker always records either result or failure
        raise RuntimeError("Asynchronous backend worker returned no result")
    return outcome[0]


def _redact(value: object, secrets: Iterable[str] = ()) -> str:
    """Return a string safe for persisted errors and stderr event records."""

    text = str(value)
    candidates = list(secrets)
    pattern = re.compile(
        r"(?i)\b((?:api[_-]?key|access[_-]?token|auth(?:orization)?|password|secret|token)"
        r"\s*[:=]\s*)([^\s,;]+)"
    )
    text = pattern.sub(lambda match: match.group(1) + "[REDACTED]", text)
    for secret in candidates:
        if secret and len(secret) >= 4:
            text = text.replace(secret, "[REDACTED]")
    return text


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
