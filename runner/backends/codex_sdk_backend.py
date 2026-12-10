"""Isolated OpenAI Codex SDK backend with ephemeral Codex configuration."""

from __future__ import annotations

import asyncio
import json
import os
import re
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


_CODEX_ENV_KEYS = {
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "CODEX_MODEL",
    "PATH",
    "HOME",
    "SSL_CERT_FILE",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
}
_FORWARDED_PREFIXES = ("PEPFORGE_", "NCBI_", "UNPAYWALL_")
_CODEX_FORBIDDEN_KEYS = {
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_MODEL",
    "CLAUDE_CONFIG_DIR",
}
_SENSITIVE_KEY_PARTS = (
    "API_KEY",
    "APIKEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "CREDENTIAL",
    "AUTHORIZATION",
)
_CODEX_EFFORT = {
    "none": "minimal",
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
    "ultra": "xhigh",
}


def _load_sdk() -> SimpleNamespace:
    """Import the container-only SDK lazily for host-side unit testing."""

    try:
        from openai_codex import ApprovalMode, AsyncCodex, CodexConfig, Sandbox
    except ImportError as exc:  # pragma: no cover - exercised without SDK installation
        raise RuntimeError(
            "CodexSDKBackend requires the 'openai_codex' package available in "
            "the PepForge runner image"
        ) from exc
    return SimpleNamespace(
        ApprovalMode=ApprovalMode,
        AsyncCodex=AsyncCodex,
        CodexConfig=CodexConfig,
        Sandbox=Sandbox,
    )


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def _toml_key(value: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]+", value):
        return value
    return json.dumps(value, ensure_ascii=False)


def _sensitive_key(key: str) -> bool:
    upper = key.upper()
    return any(part in upper for part in _SENSITIVE_KEY_PARTS)


def _contains_secret_assignment(value: Any) -> bool:
    text = str(value)
    if re.search(
        r"(?i)(?:api[_-]?key|access[_-]?token|auth(?:orization)?|password|secret|token)"
        r"\s*[=:]\s*[^\s&;,]+",
        text,
    ):
        return True
    return bool(re.search(r"://[^/\s:@]+:[^/@\s]+@", text))


def _args_contain_secret(args: Any) -> bool:
    if not isinstance(args, (list, tuple)):
        return False
    for index, raw in enumerate(args):
        arg = str(raw)
        if _contains_secret_assignment(arg):
            return True
        is_secret_flag = bool(
            re.search(
                r"(?i)(?:^|[-_/])(?:api[_-]?key|access[_-]?token|"
                r"auth(?:orization)?|password|secret|token)(?:$|[=:-])",
                arg,
            )
        )
        if not is_secret_flag:
            continue
        if "=" not in arg and index + 1 < len(args):
            return True
    return False


class CodexSDKBackend(AgentBackend):
    def __init__(self, config: BackendConfig | None = None) -> None:
        super().__init__(config or BackendConfig(kind="codex_sdk"))

    def _build_env(self, request: TaskRequest, codex_home: Path) -> dict[str, str]:
        """Build a child environment without Anthropic/Claude credentials."""

        child = {
            key: str(value)
            for key, value in os.environ.items()
            if key in _CODEX_ENV_KEYS or key.startswith(_FORWARDED_PREFIXES)
        }
        for key, value in request.env.items():
            if key not in _CODEX_FORBIDDEN_KEYS:
                child[key] = str(value)
        for key in _CODEX_FORBIDDEN_KEYS:
            child.pop(key, None)
        child["CODEX_HOME"] = str(codex_home)
        return child

    @staticmethod
    def _resolve_effort(value: str) -> str:
        try:
            return _CODEX_EFFORT[value]
        except KeyError as exc:
            raise ValueError(f"Unsupported Codex reasoning effort: {value!r}") from exc

    @staticmethod
    def _sandbox(sdk: SimpleNamespace, mode: str | None) -> Any:
        if mode is None:
            return None
        value = getattr(sdk.Sandbox, mode, None)
        if value is None:
            value = getattr(sdk.Sandbox, mode.upper(), None)
        if value is None:
            raise ValueError(f"Installed openai_codex SDK does not support sandbox {mode!r}")
        return value

    def _config_toml(
        self,
        model: str,
        base_url: str | None,
        mcp_servers: dict[str, dict[str, Any]],
        reserved_env: Mapping[str, str] | None = None,
    ) -> tuple[str, dict[str, str], str | None]:
        """Create clean TOML and return sensitive MCP values separately.

        Per-server secrets share Codex's process environment, so conflicting
        values are rejected rather than silently replacing provider credentials
        or another server's credentials.
        """

        reserved = reserved_env or {}
        child_only_env: dict[str, str] = {}
        provider = "custom_openai" if base_url and base_url.strip() else None
        if base_url and _contains_secret_assignment(base_url):
            raise ValueError("Credentials in OPENAI_BASE_URL are not permitted")
        lines = [f"model = {_toml_value(model)}"]
        if provider is not None:
            lines.extend(
                [
                    'model_provider = "custom_openai"',
                    "",
                    "[model_providers.custom_openai]",
                    'name = "Custom OpenAI"',
                    f"base_url = {_toml_value(base_url.strip())}",
                    'env_key = "OPENAI_API_KEY"',
                    'wire_api = "responses"',
                ]
            )
        lines.extend(
            [
                "",
                "[features]",
                "multi_agent = false",
                "use_legacy_landlock = true",
                "plugins = false",
                "remote_plugin = false",
                "apps = false",
                "code_mode = false",
                "",
                "[memories]",
                "no_memories_if_mcp_or_web_search = true",
            ]
        )
        for name, server in mcp_servers.items():
            if not isinstance(server, Mapping):
                raise ValueError(f"MCP server {name!r} must be a configuration mapping")
            lines.extend(["", f"[mcp_servers.{_toml_key(str(name))}]"])
            for key in ("command", "args", "cwd"):
                if key in server and server[key] is not None:
                    value = server[key]
                    if key == "args" and not isinstance(value, (list, tuple)):
                        raise ValueError(f"MCP server {name!r} args must be a list")
                    if key == "args" and _args_contain_secret(value) and len(value):
                        raise ValueError(
                            f"MCP server {name!r} contains a command-line credential; "
                            "use its env mapping instead"
                        )
                    if key != "args" and _contains_secret_assignment(value):
                        raise ValueError(
                            f"MCP server {name!r} {key} contains an inline credential"
                        )
                    lines.append(f"{key} = {_toml_value(value)}")
            env = server.get("env") or {}
            if not isinstance(env, Mapping):
                raise ValueError(f"MCP server {name!r} env must be a mapping")
            safe_env: list[str] = []
            for key, value in env.items():
                key = str(key)
                if key in _CODEX_FORBIDDEN_KEYS:
                    continue
                if _sensitive_key(key):
                    secret = str(value)
                    previous = child_only_env.get(key, reserved.get(key))
                    if previous is not None and previous != secret:
                        raise ValueError(
                            f"MCP credential {key!r} conflicts with an existing "
                            "provider or server environment value"
                        )
                    child_only_env[key] = secret
                else:
                    if _contains_secret_assignment(value):
                        raise ValueError(
                            f"MCP server {name!r} env value for {key!r} contains "
                            "an inline credential"
                        )
                    safe_env.append(f"{_toml_key(key)} = {_toml_value(str(value))}")
            if safe_env:
                lines.append(f"[mcp_servers.{_toml_key(str(name))}.env]")
                lines.extend(safe_env)
            approved_tools = server.get("approved_tools")
            if isinstance(approved_tools, (list, tuple, set)):
                for tool_name in approved_tools:
                    clean_tool = str(tool_name).strip()
                    if clean_tool:
                        lines.extend(
                            [
                                f"[mcp_servers.{_toml_key(str(name))}.tools.{_toml_key(clean_tool)}]",
                                'approval_mode = "approve"',
                            ]
                        )
        return "\n".join(lines) + "\n", child_only_env, provider

    def _write_config(
        self,
        codex_home: Path,
        model: str,
        base_url: str | None,
        mcp_servers: dict[str, dict[str, Any]],
        reserved_env: Mapping[str, str] | None = None,
    ) -> tuple[dict[str, str], str | None]:
        content, child_only_env, provider = self._config_toml(
            model, base_url, mcp_servers, reserved_env
        )
        known_secrets = [
            str(value)
            for key, value in (reserved_env or {}).items()
            if _sensitive_key(key) and value
        ]
        known_secrets.extend(child_only_env.values())
        if any(len(secret) >= 4 and secret in content for secret in known_secrets):
            raise ValueError("Refusing to write a known credential into Codex config.toml")
        codex_home.mkdir(parents=True, exist_ok=True)
        (codex_home / "config.toml").write_text(content, encoding="utf-8", newline="\n")
        return child_only_env, provider

    async def _execute(
        self,
        request: TaskRequest,
        sdk: SimpleNamespace,
        codex_home: Path,
        child_env: dict[str, str],
    ) -> AgentResult:
        model = request.model or self.config.model or child_env.get("CODEX_MODEL")
        if not model:
            raise ValueError(
                "Codex model is required via TaskRequest.model, backend.model, or CODEX_MODEL"
            )
        extra_env, provider = self._write_config(
            codex_home,
            model,
            child_env.get("OPENAI_BASE_URL"),
            request.mcp_servers,
            child_env,
        )
        child_env.update(extra_env)
        for key in _CODEX_FORBIDDEN_KEYS:
            child_env.pop(key, None)
        cfg = sdk.CodexConfig(cwd=str(request.workspace), env=child_env)
        async with sdk.AsyncCodex(cfg) as codex:
            thread = await codex.thread_start(
                model=model,
                model_provider=provider,
                cwd=str(request.workspace),
                base_instructions=request.system_prompt,
                sandbox=self._sandbox(sdk, request.sandbox_mode),
                approval_mode=sdk.ApprovalMode.deny_all,
                ephemeral=True,
            )
            timeout_sec = (
                request.timeout_sec if request.timeout_sec is not None else self.config.timeout_sec
            )
            if timeout_sec <= 0:
                raise ValueError("Codex task timeout must be greater than zero")
            effort = self._resolve_effort(
                request.reasoning_effort or self.config.reasoning_effort
            )
            turn = await asyncio.wait_for(
                thread.run(request.task, effort=effort, output_schema=request.json_schema),
                timeout=timeout_sec,
            )

        total = _field(_field(turn, "usage"), "total")
        cached = int(_field(total, "cached_input_tokens", 0) or 0)
        total_input = int(_field(total, "input_tokens", 0) or 0)
        uncached = max(0, total_input - cached)
        events: list[dict[str, Any]] = []
        tool_calls = 0
        for item in _field(turn, "items", []) or []:
            item_type = str(_field(item, "type", "") or type(item).__name__)
            normalized = re.sub(r"[^a-z0-9]+", "_", item_type.lower())
            if any(
                marker in normalized
                for marker in ("tool", "command_execution", "file_change", "web_search")
            ):
                tool_calls += 1
            event: dict[str, Any] = {"type": item_type}
            for attribute in ("id", "status", "command", "text", "error"):
                value = _field(item, attribute)
                if value is not None:
                    event[attribute] = _redact(value, child_env.values())
            events.append(event)

        duration_ms = float(_field(turn, "duration_ms", 0) or 0)
        turn_error = _field(turn, "error")
        raw_status = _field(turn, "status", "completed")
        status = str(getattr(raw_status, "value", raw_status)).lower()
        failed = bool(turn_error) or status in {
            "failed",
            "error",
            "cancelled",
            "canceled",
            "interrupted",
        }
        output = str(_field(turn, "final_response", "") or "")
        turn_id = _field(turn, "id")
        session_id = str(turn_id) if turn_id is not None else None
        structured_output = _field(turn, "structured_output")
        if structured_output is None and request.json_schema is not None and output:
            try:
                structured_output = json.loads(output)
            except (TypeError, ValueError):
                structured_output = None
        trace = TraceRecord(
            turns=1,
            tool_calls=tool_calls,
            uncached_input_tokens=uncached,
            cached_input_tokens=cached,
            output_tokens=int(_field(total, "output_tokens", 0) or 0),
            cost_usd=float(_field(_field(turn, "usage"), "cost_usd", 0) or 0.0),
            duration_sec=duration_ms / 1000.0,
            reasoning_output_tokens=int(_field(total, "reasoning_output_tokens", 0) or 0),
            cache_creation_input_tokens=int(
                _field(total, "cache_write_input_tokens", 0) or 0
            ),
            session_id=session_id,
        )
        return AgentResult(
            success=not failed,
            output=output,
            trace=trace,
            error=(
                _redact(turn_error, child_env.values())
                if turn_error
                else (f"Codex turn ended with status {status}" if failed else None)
            ),
            raw=turn,
            structured_output=structured_output,
            session_id=session_id,
            events=events,
        )

    def run_task(self, request: TaskRequest) -> AgentResult:
        started = time.monotonic()
        child_env: dict[str, str] = {}
        temporary_home: tempfile.TemporaryDirectory[str] | None = None
        try:
            sdk = _load_sdk()
            if request.codex_home is None:
                temporary_home = tempfile.TemporaryDirectory(prefix="pepforge-codex-")
                codex_home = Path(temporary_home.name)
            else:
                codex_home = request.codex_home
            child_env = self._build_env(request, codex_home)
            result = _run_coroutine_sync(
                lambda: self._execute(request, sdk, codex_home, child_env)
            )
            if result.trace.duration_sec <= 0:
                result.trace.duration_sec = time.monotonic() - started
            if result.error:
                result.error = _redact(result.error, child_env.values())
            return result
        except (TimeoutError, asyncio.TimeoutError):
            return AgentResult(
                success=False,
                error="Codex SDK task timed out",
                trace=TraceRecord(duration_sec=time.monotonic() - started),
            )
        except Exception as exc:
            return AgentResult(
                success=False,
                error=f"{type(exc).__name__}: {_redact(exc, child_env.values())}",
                trace=TraceRecord(duration_sec=time.monotonic() - started),
            )
        finally:
            if temporary_home is not None:
                temporary_home.cleanup()

    def close(self) -> None:
        """``AsyncCodex`` is an async context manager and closes after each run."""


CodexSdkBackend = CodexSDKBackend

__all__ = ["CodexSDKBackend", "CodexSdkBackend"]
