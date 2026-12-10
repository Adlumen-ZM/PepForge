"""Backend-neutral agent execution interfaces and Step 2 backend stubs."""

from .base import AgentBackend, AgentResult, AgentTrace, TaskRequest, TokenUsage, TraceRecord
from .claude_sdk_backend import ClaudeSDKBackend, ClaudeSdkBackend
from .codex_sdk_backend import CodexSDKBackend, CodexSdkBackend
from .pure_api_backend import PureAPIBackend, PureApiBackend

__all__ = [
    "AgentBackend",
    "AgentResult",
    "AgentTrace",
    "ClaudeSDKBackend",
    "ClaudeSdkBackend",
    "CodexSDKBackend",
    "CodexSdkBackend",
    "PureAPIBackend",
    "PureApiBackend",
    "TaskRequest",
    "TokenUsage",
    "TraceRecord",
]
