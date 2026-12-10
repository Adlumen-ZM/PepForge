"""Hermetic backend contract tests; no SDK installation, keys, or network needed."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEPENDENCIES_AVAILABLE = all(
    importlib.util.find_spec(name) is not None for name in ("pydantic", "yaml")
)
IMPORT_ERROR: ImportError | None = None
if DEPENDENCIES_AVAILABLE:
    try:
        from configs.schema import BackendConfig
        from runner.backends.base import AgentResult, TaskRequest, TokenUsage, TraceRecord
        from runner.backends.claude_sdk_backend import ClaudeSDKBackend
        from runner.backends.codex_sdk_backend import CodexSDKBackend
        from runner.backends.pure_api_backend import PureAPIBackend
    except ImportError as exc:  # pragma: no cover - depends on minimal host Python
        IMPORT_ERROR = exc
        DEPENDENCIES_AVAILABLE = False

requires_dependencies = unittest.skipUnless(
    DEPENDENCIES_AVAILABLE,
    f"requires Pydantic v2 and PyYAML on the host Python ({IMPORT_ERROR})",
)


class _ClaudeOptions:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)


class _TextBlock:
    def __init__(self, text):
        self.text = text


class _ToolUseBlock:
    def __init__(self, name="tool"):
        self.name = name


class _ToolResultBlock:
    pass


class _AssistantMessage:
    def __init__(self, content):
        self.content = content


class _SystemMessage:
    def __init__(self, data=None):
        self.data = data or {}


class _UserMessage:
    def __init__(self, content=None):
        self.content = content or []


class _ResultMessage:
    def __init__(
        self,
        *,
        result="",
        structured_output=None,
        session_id="claude-session",
        num_turns=3,
        usage=None,
        total_cost_usd=0.125,
        is_error=False,
        subtype="success",
    ):
        self.result = result
        self.structured_output = structured_output
        self.session_id = session_id
        self.num_turns = num_turns
        self.usage = usage or {}
        self.total_cost_usd = total_cost_usd
        self.is_error = is_error
        self.subtype = subtype


def _claude_module(*, messages=None, query_error=None):
    module = types.ModuleType("claude_agent_sdk")
    module.ClaudeAgentOptions = _ClaudeOptions
    module.AssistantMessage = _AssistantMessage
    module.ResultMessage = _ResultMessage
    module.SystemMessage = _SystemMessage
    module.UserMessage = _UserMessage
    module.TextBlock = _TextBlock
    module.ToolUseBlock = _ToolUseBlock
    module.ToolResultBlock = _ToolResultBlock
    records = {"prompt": None, "options": None}
    if messages is None:
        messages = [
            _SystemMessage({"session_id": "system-session"}),
            _AssistantMessage(
                [_TextBlock("Hello "), _ToolUseBlock("Search"), _ToolUseBlock("Fetch")]
            ),
            _AssistantMessage([_TextBlock("world")]),
            _ResultMessage(
                structured_output={"answer": 42},
                usage={
                    "input_tokens": 100,
                    "cache_read_input_tokens": 20,
                    "cache_creation_input_tokens": 7,
                    "output_tokens": 30,
                    "reasoning_output_tokens": 9,
                },
            ),
        ]

    def query(*, prompt, options):
        if query_error is not None:
            raise query_error
        records["prompt"] = prompt
        records["options"] = options

        async def stream():
            callback = options.kwargs.get("stderr")
            if callback is not None:
                callback("ANTHROPIC_API_KEY=claude-secret")
            for message in messages:
                yield message

        return stream()

    module.query = query
    return module, records


def _codex_turn():
    return types.SimpleNamespace(
        id="codex-session",
        status="completed",
        error=None,
        duration_ms=1500,
        final_response='{"answer": 42}',
        items=[
            types.SimpleNamespace(type="mcp_tool_call", id="tool-1", status="completed"),
            types.SimpleNamespace(type="command_execution", id="tool-2", command="printf ok"),
            types.SimpleNamespace(type="agent_message", text='{"answer": 42}'),
        ],
        usage=types.SimpleNamespace(
            total=types.SimpleNamespace(
                input_tokens=13099,
                cached_input_tokens=12288,
                cache_write_input_tokens=4,
                output_tokens=55,
                reasoning_output_tokens=21,
                total_tokens=13154,
            )
        ),
    )


def _codex_module(*, turn=None, run_error=None):
    module = types.ModuleType("openai_codex")
    records = {"config": None, "thread_start": None, "run": None, "closed": False}

    class CodexConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            for key, value in kwargs.items():
                setattr(self, key, value)

    class AsyncCodex:
        def __init__(self, config):
            self.config = config
            records["config"] = config

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            records["closed"] = True

        async def thread_start(self, **kwargs):
            records["thread_start"] = kwargs

            class Thread:
                async def run(self, task, *, effort, output_schema):
                    records["run"] = {
                        "task": task,
                        "effort": effort,
                        "output_schema": output_schema,
                    }
                    if run_error is not None:
                        raise run_error
                    return turn if turn is not None else _codex_turn()

            return Thread()

    module.CodexConfig = CodexConfig
    module.AsyncCodex = AsyncCodex
    module.ApprovalMode = types.SimpleNamespace(deny_all="deny_all")
    module.Sandbox = types.SimpleNamespace(
        read_only="read_only",
        workspace_write="workspace_write",
        full_access="full_access",
    )
    return module, records


class _FakeAnthropicClient:
    created = 0
    calls = None
    options = None
    closed = False
    error = None

    def __init__(self, **kwargs):
        type(self).created += 1
        type(self).options = kwargs
        self.messages = self

    def create(self, **kwargs):
        type(self).calls = kwargs
        if type(self).error is not None:
            raise type(self).error
        return types.SimpleNamespace(
            id="anthropic-response",
            content=[types.SimpleNamespace(type="text", text='{"answer": 42}')],
            usage=types.SimpleNamespace(
                input_tokens=80,
                cache_read_input_tokens=12,
                cache_creation_input_tokens=6,
                output_tokens=18,
            ),
        )

    def close(self):
        type(self).closed = True

    @classmethod
    def reset(cls):
        cls.created = 0
        cls.calls = None
        cls.options = None
        cls.closed = False
        cls.error = None


class _FakeOpenAIClient:
    created = 0
    calls = None
    options = None
    closed = False
    error = None
    reject_text_format = False
    response_status = "completed"
    response_error = None
    incomplete_details = None

    def __init__(self, **kwargs):
        type(self).created += 1
        type(self).options = kwargs
        type(self).calls = []
        self.responses = self

    def create(self, **kwargs):
        type(self).calls.append(kwargs)
        if type(self).error is not None:
            raise type(self).error
        if type(self).reject_text_format and "text" in kwargs:
            raise TypeError("unexpected keyword argument: text")
        return types.SimpleNamespace(
            id="openai-response",
            output_text='{"answer": 42}',
            status=type(self).response_status,
            error=type(self).response_error,
            incomplete_details=type(self).incomplete_details,
            usage=types.SimpleNamespace(
                input_tokens=100,
                input_tokens_details=types.SimpleNamespace(cached_tokens=25),
                output_tokens=20,
                output_tokens_details=types.SimpleNamespace(reasoning_tokens=8),
            ),
        )

    def close(self):
        type(self).closed = True

    @classmethod
    def reset(cls):
        cls.created = 0
        cls.calls = None
        cls.options = None
        cls.closed = False
        cls.error = None
        cls.reject_text_format = False
        cls.response_status = "completed"
        cls.response_error = None
        cls.incomplete_details = None


@requires_dependencies
class ConfigAndBaseContractTests(unittest.TestCase):
    def test_all_reasoning_effort_values_validate_and_unknown_keys_stay_forbidden(self):
        for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"):
            with self.subTest(effort=effort):
                self.assertEqual(effort, BackendConfig(reasoning_effort=effort).reasoning_effort)
        with self.assertRaises(ValueError):
            BackendConfig(reasoning_effort="infinite")
        with self.assertRaises(ValueError):
            BackendConfig(extra={})

    def test_extended_defaults_are_backward_compatible_and_independent(self):
        request = TaskRequest(task="task")
        self.assertEqual("task", request.prompt)
        self.assertIsNone(request.system_prompt)
        self.assertEqual({}, request.mcp_servers)
        self.assertEqual([], request.disallowed_tools)
        self.assertIsNone(request.setting_sources)
        request.disallowed_tools.append("one")
        self.assertEqual([], TaskRequest(task="other").disallowed_tools)
        usage = TokenUsage(uncached_input_tokens=811, cached_input_tokens=12288)
        self.assertEqual(13099, usage.input_tokens)
        trace = TraceRecord(
            reasoning_output_tokens=2,
            cache_creation_input_tokens=3,
            session_id="session",
        )
        self.assertEqual(
            (2, 3, "session"),
            (
                trace.reasoning_output_tokens,
                trace.cache_creation_input_tokens,
                trace.session_id,
            ),
        )
        first = AgentResult(structured_output={"ok": True}, session_id="session")
        second = AgentResult()
        first.events.append({"type": "event"})
        self.assertEqual([], second.events)


@requires_dependencies
class ClaudeBackendTests(unittest.TestCase):
    def test_options_secret_isolation_usage_tools_and_temporary_home(self):
        module, records = _claude_module()
        request = TaskRequest(
            task="solve",
            system_prompt="system",
            model="claude-test",
            mcp_servers={
                "search": {
                    "command": "search",
                    "approved_tools": ["ping"],
                }
            },
            tools=["Search"],
            allowed_tools=["Search"],
            disallowed_tools=["Write"],
            max_turns=7,
            timeout_sec=4,
            reasoning_effort="ultra",
            setting_sources=["project"],
            env={"OPENAI_API_KEY": "request-openai-secret", "CUSTOM": "yes"},
            json_schema={"type": "object"},
            skills="all",
            add_dirs=[Path("relative-dir")],
        )
        parent_env = {
            "ANTHROPIC_API_KEY": "claude-secret",
            "ANTHROPIC_BASE_URL": "https://anthropic.invalid",
            "OPENAI_API_KEY": "openai-secret",
            "OPENAI_BASE_URL": "https://openai.invalid",
            "CODEX_MODEL": "codex-secret-model",
            "CODEX_HOME": "/other/home",
            "PATH": "/usr/bin",
            "HOME": "/tmp/home",
            "PEPFORGE_RUN": "run",
            "NCBI_EMAIL": "nobody@example.invalid",
            "UNPAYWALL_EMAIL": "nobody@example.invalid",
        }
        with mock.patch.dict(sys.modules, {"claude_agent_sdk": module}), mock.patch.dict(
            os.environ, parent_env, clear=True
        ):
            result = ClaudeSDKBackend().run_task(request)
        self.assertTrue(result.success, result.error)
        self.assertEqual("Hello world", result.output)
        self.assertEqual({"answer": 42}, result.structured_output)
        self.assertEqual("claude-session", result.session_id)
        self.assertEqual(2, result.trace.tool_calls)
        self.assertEqual(3, result.trace.turns)
        self.assertEqual(100, result.trace.uncached_input_tokens)
        self.assertEqual(20, result.trace.cached_input_tokens)
        self.assertEqual(7, result.trace.cache_creation_input_tokens)
        self.assertEqual(9, result.trace.reasoning_output_tokens)
        self.assertEqual(30, result.trace.output_tokens)
        self.assertEqual(0.125, result.trace.cost_usd)
        options = records["options"].kwargs
        self.assertNotIn("approved_tools", options["mcp_servers"]["search"])
        self.assertTrue(options["strict_mcp_config"])
        self.assertEqual("bypassPermissions", options["permission_mode"])
        self.assertEqual(["project"], options["setting_sources"])
        self.assertEqual("max", options["effort"])
        self.assertEqual("json_schema", options["output_format"]["type"])
        self.assertEqual(7, options["max_turns"])
        child = options["env"]
        for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "CODEX_MODEL", "CODEX_HOME"):
            self.assertNotIn(key, child)
        for key in (
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_BASE_URL",
            "PEPFORGE_RUN",
            "NCBI_EMAIL",
            "UNPAYWALL_EMAIL",
        ):
            self.assertIn(key, child)
        self.assertEqual("1", child["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"])
        self.assertEqual("1", child["DISABLE_TELEMETRY"])
        self.assertFalse(Path(child["CLAUDE_CONFIG_DIR"]).exists())
        self.assertNotIn("claude-secret", repr(result.events))
        self.assertIn("[REDACTED]", repr(result.events))

    def test_default_setting_sources_are_empty_and_result_fallback_is_used(self):
        messages = [_ResultMessage(result="fallback", usage={})]
        module, records = _claude_module(messages=messages)
        with mock.patch.dict(sys.modules, {"claude_agent_sdk": module}):
            result = ClaudeSDKBackend().run_task(TaskRequest(task="solve"))
        self.assertTrue(result.success, result.error)
        self.assertEqual("fallback", result.output)
        self.assertEqual([], records["options"].kwargs["setting_sources"])

    def test_query_exception_is_redacted_failure(self):
        module, _ = _claude_module(query_error=RuntimeError("bad claude-secret"))
        with mock.patch.dict(sys.modules, {"claude_agent_sdk": module}), mock.patch.dict(
            os.environ, {"ANTHROPIC_API_KEY": "claude-secret"}, clear=True
        ):
            result = ClaudeSDKBackend().run_task(TaskRequest(task="solve"))
        self.assertFalse(result.success)
        self.assertIn("RuntimeError", result.error)
        self.assertNotIn("claude-secret", result.error)

    def test_timeout_becomes_failure(self):
        module, _ = _claude_module()

        async def timeout(awaitable, timeout):
            awaitable.close()
            raise TimeoutError()

        with mock.patch.dict(sys.modules, {"claude_agent_sdk": module}), mock.patch(
            "runner.backends.claude_sdk_backend.asyncio.wait_for", new=timeout
        ):
            result = ClaudeSDKBackend().run_task(TaskRequest(task="solve", timeout_sec=1))
        self.assertFalse(result.success)
        self.assertIn("timed out", result.error)

    def test_run_task_handles_an_already_running_event_loop(self):
        module, _ = _claude_module()

        async def invoke():
            with mock.patch.dict(sys.modules, {"claude_agent_sdk": module}):
                return ClaudeSDKBackend().run_task(TaskRequest(task="solve"))

        result = asyncio.run(invoke())
        self.assertTrue(result.success, result.error)
        self.assertEqual("Hello world", result.output)

    def test_missing_skills_blocks_builtin_cli_skills_and_copies_disallowed(self):
        module, records = _claude_module()
        request = TaskRequest(task="solve", disallowed_tools=["Write"])
        with mock.patch.dict(sys.modules, {"claude_agent_sdk": module}):
            result = ClaudeSDKBackend().run_task(request)
        self.assertTrue(result.success, result.error)
        options = records["options"].kwargs
        self.assertEqual([], options["skills"])
        self.assertEqual(["Write", "Skill"], options["disallowed_tools"])
        # The request object is never mutated while building the copy.
        self.assertEqual(["Write"], request.disallowed_tools)

    def test_explicit_skills_leave_skill_tool_allowed(self):
        module, records = _claude_module()
        request = TaskRequest(task="solve", skills="all")
        with mock.patch.dict(sys.modules, {"claude_agent_sdk": module}):
            result = ClaudeSDKBackend().run_task(request)
        self.assertTrue(result.success, result.error)
        options = records["options"].kwargs
        self.assertEqual("all", options["skills"])
        self.assertNotIn("Skill", options.get("disallowed_tools", []))


@requires_dependencies
class CodexBackendTests(unittest.TestCase):
    def test_options_toml_secret_isolation_and_inclusive_token_math(self):
        module, records = _codex_module()
        schema = {"type": "object"}
        with tempfile.TemporaryDirectory() as temporary_directory:
            codex_home = Path(temporary_directory) / "codex-home"
            request = TaskRequest(
                task="solve",
                system_prompt="system",
                model="codex-test",
                mcp_servers={
                    "search": {
                        "command": "search-server",
                        "args": ["--stdio", 2],
                        "cwd": "/workspace",
                        "env": {"SAFE": "visible", "MCP_API_KEY": "mcp-secret"},
                        "approved_tools": ["search_docs", "read_item"],
                    }
                },
                reasoning_effort="ultra",
                sandbox_mode="workspace_write",
                codex_home=codex_home,
                json_schema=schema,
                env={"ANTHROPIC_API_KEY": "request-claude-secret"},
            )
            parent_env = {
                "OPENAI_API_KEY": "openai-secret",
                "OPENAI_BASE_URL": "https://openai.invalid/v1",
                "ANTHROPIC_API_KEY": "claude-secret",
                "ANTHROPIC_BASE_URL": "https://anthropic.invalid",
                "CLAUDE_MODEL": "claude-secret-model",
                "CLAUDE_CONFIG_DIR": "/other/home",
                "PATH": "/usr/bin",
                "PEPFORGE_RUN": "run",
            }
            with mock.patch.dict(sys.modules, {"openai_codex": module}), mock.patch.dict(
                os.environ, parent_env, clear=True
            ):
                result = CodexSDKBackend().run_task(request)
            config_text = (codex_home / "config.toml").read_text(encoding="utf-8")

        self.assertTrue(result.success, result.error)
        self.assertEqual(811, result.trace.uncached_input_tokens)
        self.assertEqual(12288, result.trace.cached_input_tokens)
        self.assertEqual(
            13099,
            result.trace.uncached_input_tokens + result.trace.cached_input_tokens,
        )
        self.assertEqual(4, result.trace.cache_creation_input_tokens)
        self.assertEqual(21, result.trace.reasoning_output_tokens)
        self.assertEqual(55, result.trace.output_tokens)
        self.assertEqual(1.5, result.trace.duration_sec)
        self.assertEqual(2, result.trace.tool_calls)
        self.assertEqual("codex-session", result.session_id)
        self.assertEqual({"answer": 42}, result.structured_output)
        self.assertTrue(records["closed"])
        start = records["thread_start"]
        self.assertEqual("custom_openai", start["model_provider"])
        self.assertEqual("workspace_write", start["sandbox"])
        self.assertEqual("deny_all", start["approval_mode"])
        self.assertTrue(start["ephemeral"])
        self.assertEqual("xhigh", records["run"]["effort"])
        self.assertIs(schema, records["run"]["output_schema"])
        child = records["config"].env
        for key in (
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_BASE_URL",
            "CLAUDE_MODEL",
            "CLAUDE_CONFIG_DIR",
        ):
            self.assertNotIn(key, child)
        self.assertEqual(str(codex_home), child["CODEX_HOME"])
        self.assertEqual("mcp-secret", child["MCP_API_KEY"])
        self.assertIn('model = "codex-test"', config_text)
        self.assertIn("[model_providers.custom_openai]", config_text)
        self.assertIn('env_key = "OPENAI_API_KEY"', config_text)
        self.assertIn("[features]\nmulti_agent = false\nuse_legacy_landlock = true", config_text)
        self.assertIn("[memories]\nno_memories_if_mcp_or_web_search = true", config_text)
        self.assertIn("[mcp_servers.search]", config_text)
        self.assertIn('command = "search-server"', config_text)
        self.assertIn('args = ["--stdio", 2]', config_text)
        self.assertIn("[mcp_servers.search.env]\nSAFE = \"visible\"", config_text)
        self.assertIn('[mcp_servers.search.tools.search_docs]\napproval_mode = "approve"', config_text)
        self.assertIn('[mcp_servers.search.tools.read_item]\napproval_mode = "approve"', config_text)
        self.assertNotIn("mcp-secret", config_text)
        self.assertNotIn("openai-secret", config_text)
        self.assertNotIn("claude-secret", config_text)

    def test_temporary_codex_home_is_removed(self):
        module, records = _codex_module()
        with mock.patch.dict(sys.modules, {"openai_codex": module}):
            result = CodexSDKBackend(
                BackendConfig(kind="codex_sdk", model="codex-test")
            ).run_task(TaskRequest(task="solve"))
        self.assertTrue(result.success, result.error)
        self.assertFalse(Path(records["config"].env["CODEX_HOME"]).exists())
        self.assertIsNone(records["thread_start"]["model_provider"])

    def test_mcp_provider_credential_collision_fails_before_config_write(self):
        module, records = _codex_module()
        with tempfile.TemporaryDirectory() as temporary_directory:
            codex_home = Path(temporary_directory) / "codex-home"
            request = TaskRequest(
                task="solve",
                model="codex-test",
                codex_home=codex_home,
                mcp_servers={
                    "search": {"command": "search", "env": {"OPENAI_API_KEY": "mcp-secret"}}
                },
            )
            with mock.patch.dict(sys.modules, {"openai_codex": module}), mock.patch.dict(
                os.environ, {"OPENAI_API_KEY": "provider-secret"}, clear=True
            ):
                result = CodexSDKBackend().run_task(request)
            self.assertFalse(result.success)
            self.assertIn("conflicts", result.error)
            self.assertFalse((codex_home / "config.toml").exists())
            self.assertIsNone(records["config"])

    def test_inline_and_known_credentials_are_never_persisted(self):
        cases = (
            (
                {"command": "search", "args": ["--api-key", "inline-secret"]},
                {},
                "command-line credential",
            ),
            (
                {"command": "search", "env": {"ENDPOINT": "https://mcp.invalid/?token=abc123"}},
                {},
                "inline credential",
            ),
            (
                {"command": "search", "env": {"NOTE": "provider-secret"}},
                {"OPENAI_API_KEY": "provider-secret"},
                "known credential",
            ),
        )
        for index, (server, parent_env, message) in enumerate(cases):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as temporary_directory:
                module, records = _codex_module()
                codex_home = Path(temporary_directory) / "codex-home"
                request = TaskRequest(
                    task="solve",
                    model="codex-test",
                    codex_home=codex_home,
                    mcp_servers={"search": server},
                )
                with mock.patch.dict(sys.modules, {"openai_codex": module}), mock.patch.dict(
                    os.environ, parent_env, clear=True
                ):
                    result = CodexSDKBackend().run_task(request)
                self.assertFalse(result.success)
                self.assertIn(message, result.error)
                self.assertFalse((codex_home / "config.toml").exists())
                self.assertIsNone(records["config"])

    def test_conflicting_credentials_across_mcp_servers_are_rejected(self):
        backend = CodexSDKBackend(BackendConfig(kind="codex_sdk", model="codex-test"))
        with self.assertRaisesRegex(ValueError, "conflicts"):
            backend._config_toml(
                "codex-test",
                None,
                {
                    "one": {"command": "one", "env": {"MCP_TOKEN": "first-secret"}},
                    "two": {"command": "two", "env": {"MCP_TOKEN": "second-secret"}},
                },
            )

    def test_timeout_becomes_failure(self):
        module, _ = _codex_module()

        async def timeout(awaitable, timeout):
            awaitable.close()
            raise TimeoutError()

        with mock.patch.dict(sys.modules, {"openai_codex": module}), mock.patch(
            "runner.backends.codex_sdk_backend.asyncio.wait_for", new=timeout
        ):
            result = CodexSDKBackend(
                BackendConfig(kind="codex_sdk", model="codex-test")
            ).run_task(TaskRequest(task="solve", timeout_sec=1))
        self.assertFalse(result.success)
        self.assertIn("timed out", result.error)

    def test_sdk_exception_becomes_failure(self):
        module, _ = _codex_module(run_error=RuntimeError("codex failed"))
        with mock.patch.dict(sys.modules, {"openai_codex": module}):
            result = CodexSDKBackend(
                BackendConfig(kind="codex_sdk", model="codex-test")
            ).run_task(TaskRequest(task="solve"))
        self.assertFalse(result.success)
        self.assertIn("RuntimeError", result.error)
        self.assertIn("codex failed", result.error)


@requires_dependencies
class PureAPIBackendTests(unittest.TestCase):
    def setUp(self):
        _FakeAnthropicClient.reset()
        _FakeOpenAIClient.reset()

    def test_anthropic_path_usage_structured_output_and_env_isolation(self):
        module = types.ModuleType("anthropic")
        module.Anthropic = _FakeAnthropicClient
        backend = PureAPIBackend(
            BackendConfig(kind="pure_api", provider="anthropic", model="claude-test")
        )
        request = TaskRequest(
            task="solve",
            system_prompt="system",
            json_schema={"type": "object"},
        )
        parent_env = {
            "ANTHROPIC_API_KEY": "claude-secret",
            "ANTHROPIC_BASE_URL": "https://anthropic.invalid",
            "OPENAI_API_KEY": "openai-secret",
            "OPENAI_BASE_URL": "https://openai.invalid",
            "CODEX_MODEL": "wrong-model",
        }
        with mock.patch.dict(sys.modules, {"anthropic": module}), mock.patch.dict(
            os.environ, parent_env, clear=True
        ):
            result = backend.run_task(request)
            isolated = backend._build_env(request)
            self.assertEqual("openai-secret", os.environ["OPENAI_API_KEY"])
        self.assertTrue(result.success, result.error)
        self.assertEqual('{"answer": 42}', result.output)
        self.assertEqual({"answer": 42}, result.structured_output)
        self.assertEqual("anthropic-response", result.session_id)
        self.assertEqual(80, result.trace.uncached_input_tokens)
        self.assertEqual(12, result.trace.cached_input_tokens)
        self.assertEqual(6, result.trace.cache_creation_input_tokens)
        self.assertEqual("system", _FakeAnthropicClient.calls["system"])
        self.assertEqual("json_schema", _FakeAnthropicClient.calls["output_format"]["type"])
        self.assertEqual("claude-secret", _FakeAnthropicClient.options["api_key"])
        self.assertNotIn("OPENAI_API_KEY", isolated)
        self.assertNotIn("OPENAI_BASE_URL", isolated)
        self.assertNotIn("CODEX_MODEL", isolated)
        self.assertTrue(_FakeAnthropicClient.closed)

    def test_openai_responses_path_and_structured_format(self):
        module = types.ModuleType("openai")
        module.OpenAI = _FakeOpenAIClient
        backend = PureAPIBackend(
            BackendConfig(kind="pure_api", provider="openai", model="codex-test")
        )
        request = TaskRequest(task="solve", json_schema={"type": "object"})
        parent_env = {
            "OPENAI_API_KEY": "openai-secret",
            "OPENAI_BASE_URL": "https://openai.invalid/v1",
            "ANTHROPIC_API_KEY": "claude-secret",
            "CLAUDE_MODEL": "wrong-model",
        }
        with mock.patch.dict(sys.modules, {"openai": module}), mock.patch.dict(
            os.environ, parent_env, clear=True
        ):
            result = backend.run_task(request)
            isolated = backend._build_env(request)
        self.assertTrue(result.success, result.error)
        self.assertEqual({"answer": 42}, result.structured_output)
        self.assertEqual(75, result.trace.uncached_input_tokens)
        self.assertEqual(25, result.trace.cached_input_tokens)
        self.assertEqual(8, result.trace.reasoning_output_tokens)
        self.assertEqual("json_schema", _FakeOpenAIClient.calls[0]["text"]["format"]["type"])
        self.assertIs(False, _FakeOpenAIClient.calls[0]["store"])
        self.assertEqual("openai-secret", _FakeOpenAIClient.options["api_key"])
        self.assertNotIn("ANTHROPIC_API_KEY", isolated)
        self.assertNotIn("CLAUDE_MODEL", isolated)
        self.assertTrue(_FakeOpenAIClient.closed)

    def test_openai_structured_output_fallback(self):
        module = types.ModuleType("openai")
        module.OpenAI = _FakeOpenAIClient
        _FakeOpenAIClient.reject_text_format = True
        backend = PureAPIBackend(
            BackendConfig(kind="pure_api", provider="openai", model="codex-test")
        )
        with mock.patch.dict(sys.modules, {"openai": module}):
            result = backend.run_task(
                TaskRequest(task="solve", json_schema={"type": "object"})
            )
        self.assertTrue(result.success, result.error)
        self.assertEqual(2, len(_FakeOpenAIClient.calls))
        self.assertIn("text", _FakeOpenAIClient.calls[0])
        self.assertNotIn("text", _FakeOpenAIClient.calls[1])
        self.assertIn("Return only a JSON object", _FakeOpenAIClient.calls[1]["instructions"])

    def test_mcp_tools_and_setting_sources_are_rejected_without_client_creation(self):
        backend = PureAPIBackend(
            BackendConfig(kind="pure_api", provider="anthropic", model="claude-test")
        )
        requests = (
            TaskRequest(task="solve", mcp_servers={"search": {"command": "search"}}),
            TaskRequest(task="solve", setting_sources=["project"]),
            TaskRequest(task="solve", tools=["Search"]),
            TaskRequest(task="solve", skills="all"),
        )
        for request in requests:
            with self.subTest(request=request):
                result = backend.run_task(request)
                self.assertFalse(result.success)
                self.assertIn("ValueError", result.error)
        self.assertEqual(0, _FakeAnthropicClient.created)

    def test_failed_and_incomplete_openai_responses_are_failures(self):
        module = types.ModuleType("openai")
        module.OpenAI = _FakeOpenAIClient
        backend = PureAPIBackend(
            BackendConfig(kind="pure_api", provider="openai", model="codex-test")
        )
        cases = (
            ("failed", None, "status failed"),
            ("incomplete", {"reason": "max_output_tokens"}, "max_output_tokens"),
        )
        for status, incomplete_details, expected_error in cases:
            with self.subTest(status=status):
                _FakeOpenAIClient.response_status = status
                _FakeOpenAIClient.incomplete_details = incomplete_details
                with mock.patch.dict(sys.modules, {"openai": module}):
                    result = backend.run_task(TaskRequest(task="solve"))
                self.assertFalse(result.success)
                self.assertIn(expected_error, result.error)
                self.assertIs(False, _FakeOpenAIClient.calls[0]["store"])

    def test_provider_exception_becomes_failure(self):
        module = types.ModuleType("openai")
        module.OpenAI = _FakeOpenAIClient
        _FakeOpenAIClient.error = RuntimeError("provider failed with openai-secret")
        backend = PureAPIBackend(
            BackendConfig(kind="pure_api", provider="openai", model="codex-test")
        )
        with mock.patch.dict(sys.modules, {"openai": module}), mock.patch.dict(
            os.environ, {"OPENAI_API_KEY": "openai-secret"}, clear=True
        ):
            result = backend.run_task(TaskRequest(task="solve"))
        self.assertFalse(result.success)
        self.assertIn("RuntimeError", result.error)
        self.assertNotIn("openai-secret", result.error)


if __name__ == "__main__":
    unittest.main()
