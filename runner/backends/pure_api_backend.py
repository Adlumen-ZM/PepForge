"""Stateless B0 provider API baseline without tools, skills, or MCP."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from typing import Any

from configs.schema import BackendConfig

from .base import AgentBackend, AgentResult, TaskRequest, TraceRecord, _redact


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _parse_structured_output(response: Any, output: str, schema_present: bool) -> Any:
    structured = _field(response, "structured_output")
    if structured is None:
        structured = _field(response, "output_parsed")
    if structured is None and schema_present and output:
        try:
            structured = json.loads(output)
        except (TypeError, ValueError):
            structured = None
    return structured


class PureAPIBackend(AgentBackend):
    def __init__(self, config: BackendConfig | None = None) -> None:
        super().__init__(config or BackendConfig(kind="pure_api"))
        self._client: Any = None

    @property
    def provider(self) -> str:
        provider = self.config.provider
        if provider not in {"anthropic", "openai"}:
            raise ValueError("PureAPIBackend requires backend.provider='anthropic' or 'openai'")
        return provider

    def _build_env(self, request: TaskRequest, provider: str | None = None) -> dict[str, str]:
        """Return provider-scoped environment values without mutating ``os.environ``."""

        selected = provider or self.provider
        removed_prefixes = ("OPENAI_",) if selected == "anthropic" else ("ANTHROPIC_", "CLAUDE_")
        removed_keys = {"CODEX_MODEL", "CODEX_HOME"} if selected == "anthropic" else set()
        child = {
            key: str(value)
            for key, value in os.environ.items()
            if not key.startswith(removed_prefixes) and key not in removed_keys
        }
        for key, value in request.env.items():
            if not key.startswith(removed_prefixes) and key not in removed_keys:
                child[key] = str(value)
        return child

    @staticmethod
    def _validate_pure_request(request: TaskRequest) -> None:
        unsupported: list[str] = []
        if request.mcp_servers:
            unsupported.append("mcp_servers")
        if request.setting_sources:
            unsupported.append("setting_sources")
        if request.tools or request.allowed_tools or request.disallowed_tools:
            unsupported.append("tools")
        if request.skills:
            unsupported.append("skills")
        if unsupported:
            raise ValueError(
                "PureAPIBackend is stateless and tool-free; unsupported request fields: "
                + ", ".join(unsupported)
            )

    def _client_options(self, provider: str, env: dict[str, str]) -> dict[str, Any]:
        if provider == "anthropic":
            options: dict[str, Any] = {"api_key": env.get("ANTHROPIC_API_KEY")}
            if env.get("ANTHROPIC_BASE_URL"):
                options["base_url"] = env["ANTHROPIC_BASE_URL"]
            return options
        options = {"api_key": env.get("OPENAI_API_KEY")}
        if env.get("OPENAI_BASE_URL"):
            options["base_url"] = env["OPENAI_BASE_URL"]
        return options

    @staticmethod
    def _load_client_class(provider: str) -> Any:
        if provider == "anthropic":
            try:
                from anthropic import Anthropic
            except ImportError as exc:  # pragma: no cover - host dependency specific
                raise RuntimeError(
                    "PureAPIBackend(provider='anthropic') requires the 'anthropic' package"
                ) from exc
            return Anthropic
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - host dependency specific
            raise RuntimeError(
                "PureAPIBackend(provider='openai') requires the 'openai' package"
            ) from exc
        return OpenAI

    def _model(self, request: TaskRequest, provider: str, env: dict[str, str]) -> str:
        env_name = "CLAUDE_MODEL" if provider == "anthropic" else "CODEX_MODEL"
        model = request.model or self.config.model or env.get(env_name)
        if not model:
            raise ValueError(
                f"Pure {provider} API model is required via TaskRequest.model, "
                f"backend.model, or {env_name}"
            )
        return model

    def _timeout(self, request: TaskRequest) -> int:
        timeout = request.timeout_sec if request.timeout_sec is not None else self.config.timeout_sec
        if timeout <= 0:
            raise ValueError("Pure API task timeout must be greater than zero")
        return timeout

    def _run_anthropic(self, client: Any, request: TaskRequest, env: dict[str, str]) -> AgentResult:
        kwargs: dict[str, Any] = {
            "model": self._model(request, "anthropic", env),
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": request.task}],
            "temperature": self.config.temperature,
            "timeout": self._timeout(request),
        }
        if request.system_prompt is not None:
            kwargs["system"] = request.system_prompt
        if request.json_schema is not None:
            kwargs["output_format"] = {
                "type": "json_schema",
                "schema": request.json_schema,
            }
        response = client.messages.create(**kwargs)
        text_parts: list[str] = []
        for block in _field(response, "content", []) or []:
            if isinstance(block, str):
                text_parts.append(block)
            else:
                block_type = _field(block, "type", "text")
                if block_type == "text":
                    text = _field(block, "text")
                    if text is not None:
                        text_parts.append(str(text))
        output = "".join(text_parts)
        usage = _field(response, "usage")
        response_id = _field(response, "id")
        session_id = str(response_id) if response_id is not None else None
        trace = TraceRecord(
            turns=1,
            tool_calls=0,
            uncached_input_tokens=int(_field(usage, "input_tokens", 0) or 0),
            cached_input_tokens=int(_field(usage, "cache_read_input_tokens", 0) or 0),
            output_tokens=int(_field(usage, "output_tokens", 0) or 0),
            cache_creation_input_tokens=int(
                _field(usage, "cache_creation_input_tokens", 0) or 0
            ),
            session_id=session_id,
        )
        return AgentResult(
            success=True,
            output=output,
            trace=trace,
            raw=response,
            structured_output=_parse_structured_output(
                response, output, request.json_schema is not None
            ),
            session_id=session_id,
        )

    def _run_openai(self, client: Any, request: TaskRequest, env: dict[str, str]) -> AgentResult:
        kwargs: dict[str, Any] = {
            "model": self._model(request, "openai", env),
            "input": request.task,
            "temperature": self.config.temperature,
            "timeout": self._timeout(request),
            "store": False,
        }
        instructions = request.system_prompt
        if request.json_schema is not None:
            kwargs["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "pepforge_output",
                    "schema": request.json_schema,
                    "strict": True,
                }
            }
        if instructions is not None:
            kwargs["instructions"] = instructions
        try:
            response = client.responses.create(**kwargs)
        except TypeError:
            if "text" not in kwargs:
                raise
            # Older Responses SDKs do not expose structured text formats. Retry
            # without that keyword and preserve an explicit JSON-only contract.
            kwargs.pop("text")
            schema_instruction = (
                "Return only a JSON object conforming to this JSON Schema: "
                + json.dumps(request.json_schema, ensure_ascii=False, sort_keys=True)
            )
            kwargs["instructions"] = (
                f"{instructions}\n{schema_instruction}" if instructions else schema_instruction
            )
            response = client.responses.create(**kwargs)

        output = str(_field(response, "output_text", "") or "")
        if not output:
            text_parts = []
            for item in _field(response, "output", []) or []:
                for block in _field(item, "content", []) or []:
                    text = _field(block, "text")
                    if text is not None:
                        text_parts.append(str(text))
            output = "".join(text_parts)
        usage = _field(response, "usage")
        total_input = int(
            _field(usage, "input_tokens", _field(usage, "prompt_tokens", 0)) or 0
        )
        input_details = _field(usage, "input_tokens_details")
        if input_details is None:
            input_details = _field(usage, "prompt_tokens_details")
        cached = int(_field(input_details, "cached_tokens", 0) or 0)
        output_details = _field(usage, "output_tokens_details")
        response_id = _field(response, "id")
        session_id = str(response_id) if response_id is not None else None
        raw_status = _field(response, "status", "completed")
        status = str(getattr(raw_status, "value", raw_status)).lower().rsplit(".", 1)[-1]
        response_error = _field(response, "error")
        incomplete_details = _field(response, "incomplete_details")
        failed = (
            response_error is not None
            or incomplete_details is not None
            or status not in {"completed", "success"}
        )
        if response_error is not None:
            error = _redact(response_error, env.values())
        elif incomplete_details is not None:
            error = _redact(incomplete_details, env.values())
        elif failed:
            error = f"OpenAI Responses API returned status {status}"
        else:
            error = None
        trace = TraceRecord(
            turns=1,
            tool_calls=0,
            uncached_input_tokens=max(0, total_input - cached),
            cached_input_tokens=cached,
            output_tokens=int(
                _field(usage, "output_tokens", _field(usage, "completion_tokens", 0)) or 0
            ),
            reasoning_output_tokens=int(_field(output_details, "reasoning_tokens", 0) or 0),
            session_id=session_id,
        )
        return AgentResult(
            success=not failed,
            output=output,
            trace=trace,
            error=error,
            raw=response,
            structured_output=_parse_structured_output(
                response, output, request.json_schema is not None
            ),
            session_id=session_id,
        )

    def run_task(self, request: TaskRequest) -> AgentResult:
        started = time.monotonic()
        env: dict[str, str] = {}
        client: Any = None
        provider = self.config.provider or "unknown"
        try:
            selected = self.provider
            provider = selected
            self._validate_pure_request(request)
            env = self._build_env(request, selected)
            client_class = self._load_client_class(selected)
            client = client_class(**self._client_options(selected, env))
            self._client = client
            if selected == "anthropic":
                result = self._run_anthropic(client, request, env)
            else:
                result = self._run_openai(client, request, env)
            result.trace.duration_sec = time.monotonic() - started
            return result
        except TimeoutError:
            return AgentResult(
                success=False,
                error=f"Pure {provider} API task timed out",
                trace=TraceRecord(duration_sec=time.monotonic() - started),
            )
        except Exception as exc:
            return AgentResult(
                success=False,
                error=f"{type(exc).__name__}: {_redact(exc, env.values())}",
                trace=TraceRecord(duration_sec=time.monotonic() - started),
            )
        finally:
            if client is not None:
                close = getattr(client, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
            self._client = None

    def close(self) -> None:
        """Each stateless request closes its client immediately after execution."""

        client, self._client = self._client, None
        close = getattr(client, "close", None)
        if callable(close):
            close()


PureApiBackend = PureAPIBackend

__all__ = ["PureAPIBackend", "PureApiBackend"]
