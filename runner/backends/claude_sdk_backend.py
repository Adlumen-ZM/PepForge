"""Isolated Claude Agent SDK backend with normalized usage and traces."""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from configs.schema import BackendConfig

from .base import (
    AgentBackend,
    AgentResult,
    TaskRequest,
    TraceRecord,
    _redact,
    _run_coroutine_sync,
)


_CLAUDE_ENV_KEYS = {
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_MODEL",
    "PATH",
    "HOME",
    "SSL_CERT_FILE",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
}
_FORWARDED_PREFIXES = ("PEPFORGE_", "NCBI_", "UNPAYWALL_")
_CLAUDE_FORBIDDEN_KEYS = {
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "CODEX_MODEL",
    "CODEX_HOME",
}
_CLAUDE_EFFORT = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
    "ultra": "max",
}


def _load_sdk() -> SimpleNamespace:
    """Import the container-only SDK lazily so host tests need no dependency."""

    try:
        from claude_agent_sdk import (
            AssistantMessage,
            ClaudeAgentOptions,
            ResultMessage,
            SystemMessage,
            TextBlock,
            ToolResultBlock,
            ToolUseBlock,
            UserMessage,
            query,
        )
    except ImportError as exc:  # pragma: no cover - exercised without SDK installation
        raise RuntimeError(
            "ClaudeSDKBackend requires the 'claude_agent_sdk' package available "
            "in the PepForge runner image"
        ) from exc
    return SimpleNamespace(
        AssistantMessage=AssistantMessage,
        ClaudeAgentOptions=ClaudeAgentOptions,
        ResultMessage=ResultMessage,
        SystemMessage=SystemMessage,
        TextBlock=TextBlock,
        ToolResultBlock=ToolResultBlock,
        ToolUseBlock=ToolUseBlock,
        UserMessage=UserMessage,
        query=query,
    )


class ClaudeSDKBackend(AgentBackend):
    def __init__(self, config: BackendConfig | None = None) -> None:
        super().__init__(config or BackendConfig(kind="claude_sdk"))

    def _build_env(self, request: TaskRequest, config_dir: Path) -> dict[str, str]:
        """Build a clean child environment without Codex/OpenAI credentials."""

        child = {
            key: str(value)
            for key, value in os.environ.items()
            if key in _CLAUDE_ENV_KEYS or key.startswith(_FORWARDED_PREFIXES)
        }
        for key, value in request.env.items():
            if key not in _CLAUDE_FORBIDDEN_KEYS:
                child[key] = str(value)
        for key in _CLAUDE_FORBIDDEN_KEYS:
            child.pop(key, None)
        child.update(
            {
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                "DISABLE_TELEMETRY": "1",
                "CLAUDE_CONFIG_DIR": str(config_dir),
            }
        )
        return child

    @staticmethod
    def _resolve_effort(value: str) -> str:
        try:
            return _CLAUDE_EFFORT[value]
        except KeyError as exc:
            raise ValueError(f"Unsupported Claude reasoning effort: {value!r}") from exc

    def _build_options(
        self,
        request: TaskRequest,
        sdk: SimpleNamespace,
        config_dir: Path,
        child_env: dict[str, str],
        stderr_callback: Any,
    ) -> Any:
        effort = request.reasoning_effort or self.config.reasoning_effort
        sanitized_mcp_servers: dict[str, Any] = {}
        for name, server in request.mcp_servers.items():
            if isinstance(server, Mapping):
                sanitized_mcp_servers[str(name)] = {
                    k: v for k, v in server.items() if k != "approved_tools"
                }
            else:
                sanitized_mcp_servers[str(name)] = server
        kwargs: dict[str, Any] = {
            "mcp_servers": sanitized_mcp_servers,
            "strict_mcp_config": True,
            "permission_mode": "bypassPermissions",
            "max_turns": (
                request.max_turns if request.max_turns is not None else self.config.max_turns
            ),
            "cwd": str(request.workspace),
            "add_dirs": [str(Path(path)) for path in request.add_dirs],
            "env": child_env,
            "setting_sources": (
                request.setting_sources if request.setting_sources is not None else []
            ),
            "effort": self._resolve_effort(effort),
            "stderr": stderr_callback,
        }
        optional = {
            "tools": request.tools,
            "allowed_tools": request.allowed_tools,
            "system_prompt": request.system_prompt,
            "model": request.model
            or self.config.model
            or child_env.get("CLAUDE_MODEL")
            or os.environ.get("CLAUDE_MODEL"),
        }
        kwargs.update({key: value for key, value in optional.items() if value is not None})
        # An explicit ``skills`` value (e.g. "all" or a list) opts into CLI skills.
        # Omitting the field makes Claude Code expose its built-in skills, which
        # live runs invoke instead of the curated pipeline, so empty means empty.
        kwargs["skills"] = request.skills if request.skills is not None else []
        disallowed = list(request.disallowed_tools)
        if request.skills is None and "Skill" not in disallowed:
            disallowed.append("Skill")
        if disallowed:
            kwargs["disallowed_tools"] = disallowed
        if request.json_schema is not None:
            kwargs["output_format"] = {
                "type": "json_schema",
                "schema": request.json_schema,
            }
        if str(config_dir):  # make the selected isolated home explicit to tests/callers
            child_env["CLAUDE_CONFIG_DIR"] = str(config_dir)
        return sdk.ClaudeAgentOptions(**kwargs)

    async def _consume_query(self, request: TaskRequest, options: Any, sdk: SimpleNamespace) -> AgentResult:
        events: list[dict[str, Any]] = []
        assistant_text: list[str] = []
        tool_calls = 0
        result_message: Any = None
        discovered_session_id: str | None = None

        async for message in sdk.query(prompt=request.task, options=options):
            message_type = type(message).__name__
            events.append({"type": message_type})
            if isinstance(message, sdk.SystemMessage):
                data = getattr(message, "data", None)
                if isinstance(data, dict) and data.get("session_id"):
                    discovered_session_id = str(data["session_id"])
            if isinstance(message, sdk.AssistantMessage):
                message_tool_calls = 0
                for block in getattr(message, "content", None) or []:
                    if isinstance(block, sdk.ToolUseBlock):
                        tool_calls += 1
                        message_tool_calls += 1
                    if isinstance(block, sdk.TextBlock):
                        text = str(getattr(block, "text", "") or "")
                        assistant_text.append(text)
                events[-1]["tool_calls"] = message_tool_calls
            if isinstance(message, sdk.ResultMessage):
                result_message = message

        if result_message is None:
            return AgentResult(
                success=False,
                output="".join(assistant_text),
                error="Claude Agent SDK completed without a ResultMessage",
                events=events,
                session_id=discovered_session_id,
                trace=TraceRecord(
                    tool_calls=tool_calls,
                    session_id=discovered_session_id,
                ),
            )

        usage = getattr(result_message, "usage", None) or {}
        if not isinstance(usage, dict):
            usage = dict(usage)
        output = "".join(assistant_text)
        if not output:
            output = str(getattr(result_message, "result", None) or "")
        session_id = (
            str(getattr(result_message, "session_id", "") or "")
            or discovered_session_id
            or None
        )
        trace = TraceRecord(
            turns=int(getattr(result_message, "num_turns", 0) or 0),
            tool_calls=tool_calls,
            uncached_input_tokens=int(usage.get("input_tokens") or 0),
            cached_input_tokens=int(usage.get("cache_read_input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            cost_usd=float(getattr(result_message, "total_cost_usd", None) or 0.0),
            reasoning_output_tokens=int(usage.get("reasoning_output_tokens") or 0),
            cache_creation_input_tokens=int(
                usage.get("cache_creation_input_tokens") or 0
            ),
            session_id=session_id,
        )
        is_error = bool(getattr(result_message, "is_error", False))
        error = None
        if is_error:
            error = output or str(getattr(result_message, "subtype", None) or "Claude task failed")
        structured_output = getattr(result_message, "structured_output", None)
        return AgentResult(
            success=not is_error,
            output=output,
            trace=trace,
            error=error,
            raw=result_message,
            structured_output=structured_output,
            session_id=session_id,
            events=events,
        )

    async def _execute(
        self,
        request: TaskRequest,
        sdk: SimpleNamespace,
        config_dir: Path,
        child_env: dict[str, str],
    ) -> AgentResult:
        stderr_events: list[dict[str, Any]] = []

        def stderr_callback(line: str) -> None:
            text = _redact(line, child_env.values())
            if text:
                stderr_events.append({"type": "stderr", "text": text})

        options = self._build_options(request, sdk, config_dir, child_env, stderr_callback)
        timeout_sec = (
            request.timeout_sec if request.timeout_sec is not None else self.config.timeout_sec
        )
        if timeout_sec <= 0:
            raise ValueError("Claude task timeout must be greater than zero")
        result = await asyncio.wait_for(
            self._consume_query(request, options, sdk),
            timeout=timeout_sec,
        )
        result.events.extend(stderr_events)
        return result

    def run_task(self, request: TaskRequest) -> AgentResult:
        started = time.monotonic()
        child_env: dict[str, str] = {}
        temporary_config: tempfile.TemporaryDirectory[str] | None = None
        try:
            sdk = _load_sdk()
            if request.claude_config_dir is None:
                temporary_config = tempfile.TemporaryDirectory(prefix="pepforge-claude-")
                config_dir = Path(temporary_config.name)
            else:
                config_dir = request.claude_config_dir
            child_env = self._build_env(request, config_dir)
            result = _run_coroutine_sync(
                lambda: self._execute(request, sdk, config_dir, child_env)
            )
            result.trace.duration_sec = time.monotonic() - started
            if result.error:
                result.error = _redact(result.error, child_env.values())
            return result
        except (TimeoutError, asyncio.TimeoutError):
            return AgentResult(
                success=False,
                error="Claude SDK task timed out",
                trace=TraceRecord(duration_sec=time.monotonic() - started),
            )
        except Exception as exc:
            return AgentResult(
                success=False,
                error=f"{type(exc).__name__}: {_redact(exc, child_env.values())}",
                trace=TraceRecord(duration_sec=time.monotonic() - started),
            )
        finally:
            if temporary_config is not None:
                temporary_config.cleanup()

    def close(self) -> None:
        """Claude ``query`` owns its transport and cleans up after each run."""


ClaudeSdkBackend = ClaudeSDKBackend

__all__ = ["ClaudeSDKBackend", "ClaudeSdkBackend"]
