"""Pure provider API backend placeholder for the Step 2 implementation."""

from __future__ import annotations

from configs.schema import BackendConfig

from .base import AgentBackend, AgentResult, TaskRequest


class PureAPIBackend(AgentBackend):
    def __init__(self, config: BackendConfig | None = None) -> None:
        super().__init__(config or BackendConfig(kind="pure_api"))

    def run_task(self, request: TaskRequest) -> AgentResult:
        del request
        raise NotImplementedError(
            "Pure API execution is deferred to Step 2 pending Docker inspection "
            "of supported provider options and usage response schemas."
        )

    def close(self) -> None:
        """No HTTP client is constructed by this Step 1 stub."""


PureApiBackend = PureAPIBackend

__all__ = ["PureAPIBackend", "PureApiBackend"]
