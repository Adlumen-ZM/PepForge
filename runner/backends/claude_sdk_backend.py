"""Claude Agent SDK backend placeholder for the Step 2 implementation."""

from __future__ import annotations

from configs.schema import BackendConfig

from .base import AgentBackend, AgentResult, TaskRequest


class ClaudeSDKBackend(AgentBackend):
    def __init__(self, config: BackendConfig | None = None) -> None:
        super().__init__(config or BackendConfig())

    def run_task(self, request: TaskRequest) -> AgentResult:
        del request
        raise NotImplementedError(
            "Claude Agent SDK execution is deferred to Step 2 pending Docker "
            "inspection of supported SDK options; no private SDK kwargs are assumed."
        )

    def close(self) -> None:
        """No SDK client is constructed by this Step 1 stub."""


ClaudeSdkBackend = ClaudeSDKBackend

__all__ = ["ClaudeSDKBackend", "ClaudeSdkBackend"]
