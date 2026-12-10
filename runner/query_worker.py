"""Container-side entrypoint for one isolated Boolean-query generation trial.

The worker deliberately depends only on the runner package and the standard
library.  Host benchmarks choose a backend/mode/source triple and receive one
redacted ``result.json`` plus an optional MCP audit log.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from runner.backends.base import AgentBackend, AgentResult, TaskRequest, TraceRecord, _redact
from runner.sandbox import create_isolated_agent_homes

SCHEMA_VERSION = 1
DEFAULT_SKILL_ROOT = Path("/opt/pepforge/skills/pepforge")
SEARCH_SERVER_NAME = "pepforge-search"
QUERY_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "query": {"type": "string"},
        "rationale": {"type": "string"},
    },
    "required": ["query", "rationale"],
}

BackendFactory = Callable[[str], AgentBackend]


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _default_backend_factory(backend: str) -> AgentBackend:
    """Import SDK adapters lazily so mocked host tests need no SDK packages."""

    if backend == "claude_sdk":
        from runner.backends.claude_sdk_backend import ClaudeSDKBackend

        return ClaudeSDKBackend()
    if backend == "codex_sdk":
        from runner.backends.codex_sdk_backend import CodexSDKBackend

        return CodexSDKBackend()
    raise ValueError(f"Unsupported backend: {backend}")


def _base_system_prompt(source: str) -> str:
    database = "PubMed" if source == "pubmed" else "Europe PMC"
    return (
        f"Generate one valid Boolean search query for {database} that matches the "
        "research need in the user prompt. Use only syntax supported by that "
        "database. Return ONLY a JSON object with exactly two string fields, "
        '"query" and "rationale". Do not use Markdown fences or add commentary.'
    )


def _pepforge_system_prompt(source: str, skill_root: Path) -> str:
    """Inline both curated references, avoiding an extra agent file-read turn."""

    syntax_path = skill_root / "references" / "search_syntax.md"
    agent_path = skill_root / "references" / "agents" / "02_search_screen" / "default.md"
    syntax = syntax_path.read_text(encoding="utf-8")
    search_guidance = agent_path.read_text(encoding="utf-8")
    return (
        _base_system_prompt(source)
        + "\n\nBefore finalizing, call the MCP tool "
        + f"{SEARCH_SERVER_NAME}.validate_search_query with "
        + "validate_search_query(query=<draft>, source=<requested source>). "
        "It checks dialect, live API syntax and result count. Inspect every "
        "error, warning, zero-hit result and possible ambiguous-acronym "
        "explosion; refine the draft and validate again until those issues are "
        "resolved or the remaining limitation is explained in the rationale. "
        "Return ONLY the final JSON object (query, rationale).\n\n"
        "=== BEGIN search_syntax.md ===\n"
        + syntax
        + "\n=== END search_syntax.md ===\n\n"
        "=== BEGIN 02_search_screen/default.md ===\n"
        + search_guidance
        + "\n=== END 02_search_screen/default.md ==="
    )


def _fenced_json_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL):
        candidates.append(match.group(1).strip())
    return candidates


def _decode_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    candidates = [stripped, *_fenced_json_candidates(stripped)]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            decoded = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(decoded, Mapping):
            return dict(decoded)
    return None


def extract_query_rationale(result: AgentResult) -> tuple[str, str, bool]:
    """Extract structured output first, then direct or fenced JSON text."""

    structured = result.structured_output
    payload: dict[str, Any] | None = None
    if isinstance(structured, Mapping):
        payload = dict(structured)
    elif isinstance(structured, str):
        payload = _decode_json_object(structured)
    if payload is None:
        payload = _decode_json_object(str(result.output or ""))
    if payload is None:
        return "", "", False

    query_value = payload.get("query")
    rationale_value = payload.get("rationale")
    query = query_value.strip() if isinstance(query_value, str) else ""
    if rationale_value is None:
        rationale = ""
    elif isinstance(rationale_value, str):
        rationale = rationale_value
    else:
        rationale = str(rationale_value)
    return query, rationale, bool(query) and "rationale" in payload


def _read_audit_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return events
    for line in lines:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, Mapping):
            events.append(dict(event))
    return events


def _secret_values() -> list[str]:
    sensitive_parts = ("KEY", "TOKEN", "SECRET", "PASSWORD", "AUTH", "CREDENTIAL")
    return [
        str(value)
        for key, value in os.environ.items()
        if value and any(part in key.upper() for part in sensitive_parts)
    ]


def _redact_tree(value: Any, secrets: Sequence[str]) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _redact_tree(item, secrets) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_tree(item, secrets) for item in value]
    if isinstance(value, str):
        return _redact(value, secrets)
    return value


def _trace_payload(trace: TraceRecord, secrets: Sequence[str]) -> dict[str, Any]:
    if is_dataclass(trace):
        payload = asdict(trace)
    elif isinstance(trace, Mapping):
        payload = dict(trace)
    else:
        payload = {
            field: getattr(trace, field, default)
            for field, default in (
                ("turns", 0),
                ("tool_calls", 0),
                ("uncached_input_tokens", 0),
                ("cached_input_tokens", 0),
                ("output_tokens", 0),
                ("cost_usd", 0.0),
                ("duration_sec", 0.0),
                ("reasoning_output_tokens", 0),
                ("cache_creation_input_tokens", 0),
                ("session_id", None),
            )
        }
    uncached = int(payload.get("uncached_input_tokens") or 0)
    cached = int(payload.get("cached_input_tokens") or 0)
    output = int(payload.get("output_tokens") or 0)
    payload["total_tokens"] = uncached + cached + output
    return _redact_tree(payload, secrets)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def run_query_task(
    backend: str,
    mode: str,
    source: str,
    task_id: str,
    prompt: str,
    output_dir: str | Path = "/run",
    model: str = "",
    reasoning_effort: str = "low",
    timeout_sec: int = 300,
    max_turns: int = 8,
    skill_root: str | Path = DEFAULT_SKILL_ROOT,
    *,
    backend_factory: BackendFactory | None = None,
) -> dict[str, Any]:
    """Run one trial with an injectable backend and persist its clean result."""

    if backend not in {"claude_sdk", "codex_sdk"}:
        raise ValueError(f"Unsupported backend: {backend}")
    if mode not in {"blank", "pepforge"}:
        raise ValueError(f"Unsupported mode: {mode}")
    if source not in {"pubmed", "europepmc"}:
        raise ValueError(f"Unsupported source: {source}")
    if not str(task_id).strip():
        raise ValueError("task_id must not be empty")
    if not str(prompt).strip():
        raise ValueError("prompt must not be empty")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    result_path = destination / "result.json"
    audit_log_path = destination / "audit.jsonl"
    secrets = _secret_values()
    response = AgentResult()
    query = ""
    rationale = ""
    extracted = False
    failure: str | None = None

    try:
        with tempfile.TemporaryDirectory(prefix="pepforge-query-") as temporary:
            root = Path(temporary)
            profile = Path("/templates/profile")
            claude_home, codex_home = create_isolated_agent_homes(
                root,
                "trial",
                profile if profile.is_dir() else None,
            )
            work = root / "work"
            work.mkdir(parents=True, exist_ok=True)

            # In blank mode this path is intentionally never resolved, checked,
            # or read; no skill content or tools can enter the request.
            skill_path = Path(skill_root)
            if mode == "pepforge":
                system_prompt = _pepforge_system_prompt(source, skill_path)
                mcp_env = {
                    key: os.environ[key]
                    for key in (
                        "PEPFORGE_SEARCH_PROXY",
                        "NCBI_EMAIL",
                        "UNPAYWALL_EMAIL",
                        "PEPFORGE_USER_AGENT",
                    )
                    if os.environ.get(key)
                }
                search_server: dict[str, Any] = {
                    "command": sys.executable,
                    "args": [
                        str(skill_path / "mcp" / "pepforge_search_mcp.py"),
                        "--audit-log",
                        str(audit_log_path),
                    ],
                    "approved_tools": [
                        "validate_search_query",
                        "check_search_dialect",
                    ],
                }
                if mcp_env:
                    search_server["env"] = mcp_env
                mcp_servers = {SEARCH_SERVER_NAME: search_server}
            else:
                system_prompt = _base_system_prompt(source)
                mcp_servers = {}

            request = TaskRequest(
                task=prompt,
                paper_id=task_id,
                workspace=work,
                system_prompt=system_prompt,
                model=model or None,
                mcp_servers=mcp_servers,
                tools=(
                    ["Read"]
                    if mode == "pepforge" and backend == "claude_sdk"
                    else ([] if backend == "claude_sdk" else None)
                ),
                allowed_tools=(
                    [
                        "Read",
                        "mcp__pepforge-search__validate_search_query",
                        "mcp__pepforge-search__check_search_dialect",
                    ]
                    if mode == "pepforge" and backend == "claude_sdk"
                    else ([] if backend == "claude_sdk" else None)
                ),
                max_turns=max_turns,
                timeout_sec=timeout_sec,
                reasoning_effort=reasoning_effort,
                setting_sources=[] if backend == "claude_sdk" else None,
                claude_config_dir=claude_home if backend == "claude_sdk" else None,
                codex_home=codex_home if backend == "codex_sdk" else None,
                json_schema=QUERY_OUTPUT_SCHEMA,
                skills=[],
                add_dirs=(
                    [skill_path]
                    if mode == "pepforge" and backend == "claude_sdk"
                    else []
                ),
                sandbox_mode="read_only" if mode == "blank" else "workspace_write",
            )
            agent = (backend_factory or _default_backend_factory)(backend)
            try:
                response = agent.run_task(request)
            finally:
                agent.close()
            query, rationale, extracted = extract_query_rationale(response)
            if response.success and not extracted:
                failure = "Backend returned no complete JSON object with a non-empty query"
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"

    if response.error:
        failure = str(response.error)
    success = bool(response.success and extracted and not failure)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task_id": task_id,
        "backend": backend,
        "mode": mode,
        "source": source,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "success": success,
        "error": failure,
        "query": query,
        "rationale": rationale,
        "raw_output": str(response.output or ""),
        "trace": _trace_payload(response.trace, secrets),
        "audit_events": _read_audit_events(audit_log_path),
        "timestamp_utc": _utc_now(),
    }
    clean_payload = _redact_tree(payload, secrets)
    clean_payload["raw_output"] = str(clean_payload["raw_output"])[:2000]
    _write_json_atomic(result_path, clean_payload)
    return clean_payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=["claude_sdk", "codex_sdk"])
    parser.add_argument("--mode", required=True, choices=["blank", "pepforge"])
    parser.add_argument("--source", required=True, choices=["pubmed", "europepmc"])
    parser.add_argument("--task-id", required=True)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt")
    prompts.add_argument("--prompt-file", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("/run"))
    parser.add_argument("--model", default="")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--timeout-sec", type=int, default=300)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--skill-root", type=Path, default=DEFAULT_SKILL_ROOT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    prompt = (
        args.prompt_file.read_text(encoding="utf-8")
        if args.prompt_file is not None
        else args.prompt
    )
    payload = run_query_task(
        backend=args.backend,
        mode=args.mode,
        source=args.source,
        task_id=args.task_id,
        prompt=prompt,
        output_dir=args.output_dir,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        timeout_sec=args.timeout_sec,
        max_turns=args.max_turns,
        skill_root=args.skill_root,
    )
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0 if payload["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
