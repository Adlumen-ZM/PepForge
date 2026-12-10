#!/usr/bin/env python3
"""Verify a local FastMCP server over stdio, optionally executing smoke cases.

Adapted from Paper2Agent's ``verify_mcp_server.py``.  The verifier starts the
server with the same interpreter, checks the exposed tool inventory and input
schema requirements, then calls each declared case and asserts a subset of the
result or a specific error.  The report is written as JSON so a failed check is
inspectable.

Usage::

    python verify_mcp.py --server pepforge_db_mcp.py --expected tools.json \\
        --cases cases.json --report verification.json

Paths are arguments only; no host path is embedded and no dependency beyond the
standard library is required to import this module.  ``fastmcp`` is imported
lazily when verification starts.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


def require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def unique_names(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(name, str) and bool(name.strip()) for name in value)
        and len(value) == len(set(value))
    )


def validate_cases(cases: Any, expected: Sequence[str], require_all_tools: bool = False) -> None:
    require(isinstance(cases, list) and bool(cases), "Cases must be a nonempty JSON array")
    names: list[str] = []
    allowed = {
        "name", "tool", "arguments", "required_inputs", "expected_subset",
        "min_artifacts", "artifact_root", "unique_artifacts", "error_contains",
    }
    for case in cases:
        require(isinstance(case, dict), "Each case must be an object")
        require(not set(case) - allowed, "Unknown case fields")
        name = case.get("name")
        require(isinstance(name, str) and bool(name.strip()), "Each case needs a name")
        names.append(name)
        require(case.get("tool") in expected, "Case %s: tool absent from expected inventory" % name)
        require(isinstance(case.get("arguments"), dict), "Case %s: arguments must be an object" % name)
        if "required_inputs" in case:
            required = case["required_inputs"]
            require(required == [] or unique_names(required), "Case %s: invalid required_inputs" % name)
        if "min_artifacts" in case:
            count = case["min_artifacts"]
            require(type(count) is int and count >= 0, "Case %s: invalid min_artifacts" % name)
        if "artifact_root" in case:
            root = case["artifact_root"]
            require(
                isinstance(root, str) and Path(root).is_absolute(),
                "Case %s: artifact_root must be absolute" % name,
            )
        if "unique_artifacts" in case:
            require(type(case["unique_artifacts"]) is bool, "Case %s: invalid unique_artifacts" % name)
        if "error_contains" in case:
            message = case["error_contains"]
            require(
                isinstance(message, str) and bool(message.strip()),
                "Case %s: error_contains must be nonempty" % name,
            )
            require(
                not {"expected_subset", "min_artifacts", "artifact_root", "unique_artifacts"} & set(case),
                "Case %s: error cases cannot assert successful outputs" % name,
            )
    require(unique_names(names), "Case names must be unique")
    if require_all_tools:
        positive = [case for case in cases if "error_contains" not in case]
        missing = set(expected) - {case["tool"] for case in positive}
        require(not missing, "Tools lack positive acceptance cases: %s" % sorted(missing))
        for case in positive:
            has_result = "expected_subset" in case and case["expected_subset"] not in ({}, [])
            require(
                has_result or case.get("min_artifacts", 0) > 0,
                "Case %s: acceptance needs a result or artifact assertion" % case["name"],
            )


def check_subset(actual: Any, expected: Any, location: str = "result") -> None:
    if isinstance(expected, dict):
        require(isinstance(actual, dict), "%s: expected an object" % location)
        for key, value in expected.items():
            require(key in actual, "%s: missing field %s" % (location, key))
            check_subset(actual[key], value, "%s.%s" % (location, key))
    elif isinstance(expected, list):
        require(
            isinstance(actual, list) and len(actual) == len(expected),
            "%s: array length/type mismatch" % location,
        )
        for index, (value, reference) in enumerate(zip(actual, expected)):
            check_subset(value, reference, "%s[%d]" % (location, index))
    else:
        require(
            actual == expected
            and (
                not isinstance(actual, bool) and not isinstance(expected, bool)
                or type(actual) is type(expected)
            ),
            "%s: value mismatch" % location,
        )


def check_artifacts(data: Any, case: Mapping[str, Any], previous: set[str]) -> list[str]:
    artifacts = data.get("artifacts", []) if isinstance(data, dict) else []
    require(isinstance(artifacts, list), "Result artifacts must be an array")
    require(len(artifacts) >= case.get("min_artifacts", 0), "Too few returned artifacts")
    root = Path(case["artifact_root"]).resolve() if "artifact_root" in case else None
    paths: list[str] = []
    for artifact in artifacts:
        require(
            isinstance(artifact, dict) and isinstance(artifact.get("path"), str),
            "Artifact needs a path string",
        )
        path = Path(artifact["path"])
        require(path.is_absolute() and path.exists(), "Artifact path must be absolute and exist")
        path = path.resolve()
        if root is not None:
            require(path.is_relative_to(root), "Artifact resolves outside artifact_root")
        require(str(path) not in paths, "Duplicate artifact path in one result")
        if case.get("unique_artifacts"):
            require(str(path) not in previous, "Artifact path reused across calls")
        paths.append(str(path))
    return paths


def schema_field(tool: Any, kind: str) -> Any:
    # MCP SDK versions use snake_case or camelCase; prefer the current field.
    name = "%s_schema" % kind
    if hasattr(tool, name):
        return getattr(tool, name)
    return getattr(tool, "%sSchema" % kind, None)


async def verify(
    server: Path,
    expected: Sequence[str],
    cases: Sequence[Mapping[str, Any]],
    cwd: Path,
    timeout: float,
    call_timeout: float,
    report: dict[str, Any],
    environment: Mapping[str, str] | None = None,
) -> None:
    from fastmcp import Client

    server_env = dict(os.environ)
    if environment:
        server_env.update({str(key): str(value) for key, value in environment.items()})
    config = {
        "mcpServers": {
            "pepforge-check": {
                "command": sys.executable,
                "args": [str(server)],
                "cwd": str(cwd),
                "env": server_env,
            }
        }
    }
    client = Client(config)
    entered = False
    try:
        await asyncio.wait_for(client.__aenter__(), timeout)
        entered = True
        discovered = await asyncio.wait_for(client.list_tools(), timeout)
        actual = [tool.name for tool in discovered]
        report.update(
            {
                "expected": sorted(expected),
                "actual": sorted(actual),
                "missing": sorted(set(expected) - set(actual)),
                "unexpected": sorted(set(actual) - set(expected)),
                "schemas": {
                    tool.name: {
                        "input": schema_field(tool, "input"),
                        "output": schema_field(tool, "output"),
                    }
                    for tool in discovered
                },
                "cases": [],
            }
        )
        require(len(actual) == len(set(actual)), "Server exposed duplicate tool names")
        require(
            not report["missing"] and not report["unexpected"],
            "Tool inventory mismatch",
        )
        previous: set[str] = set()
        for case in cases:
            outcome: dict[str, Any] = {"name": case["name"], "tool": case["tool"], "success": False}
            report["cases"].append(outcome)
            try:
                if "required_inputs" in case:
                    actual_required = (report["schemas"][case["tool"]]["input"] or {}).get("required", [])
                    require(
                        set(actual_required) == set(case["required_inputs"]),
                        "Required input schema does not match contract",
                    )
                result = await asyncio.wait_for(
                    client.call_tool(case["tool"], case["arguments"], raise_on_error=False),
                    call_timeout,
                )
                if "error_contains" in case:
                    error_text = "\n".join(
                        getattr(block, "text", "") for block in result.content
                    )
                    require(
                        result.is_error and case["error_contains"] in error_text,
                        "Expected tool error response was not received",
                    )
                else:
                    require(not result.is_error, "Tool returned an unexpected error")
                    if "expected_subset" in case:
                        check_subset(result.data, case["expected_subset"])
                    paths = check_artifacts(result.data, case, previous)
                    previous.update(paths)
                    outcome["artifacts_checked"] = len(paths)
                outcome["success"] = True
            except Exception as error:  # noqa: BLE001 - recorded per case
                outcome["error"] = "%s: %s" % (type(error).__name__, error)
        report["success"] = all(case["success"] for case in report["cases"])
    finally:
        if entered:
            await asyncio.wait_for(client.__aexit__(None, None, None), timeout)


def parse_environment(values: Sequence[str]) -> dict[str, str]:
    environment: dict[str, str] = {}
    for item in values:
        key, separator, value = str(item).partition("=")
        require(separator and key.strip(), "environment entries must use KEY=VALUE")
        environment[key.strip()] = value
    return environment


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--expected", required=True, type=Path)
    parser.add_argument("--cases", type=Path, help="JSON smoke calls; omit for inventory-only")
    parser.add_argument("--require-all-tools", action="store_true",
                        help="Require positive cases with output assertions for every tool")
    parser.add_argument("--cwd", type=Path, default=Path.cwd())
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="Startup/list/close timeout in seconds")
    parser.add_argument("--call-timeout", type=float, default=300.0)
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                        help="Extra environment variable for the server process; repeatable")
    args = parser.parse_args(argv)
    inputs = [args.server.resolve(), args.expected.resolve()]
    if args.cases:
        inputs.append(args.cases.resolve())
    # Reject before the error-report writer can overwrite an input, including
    # symlinks/hardlinks.
    require(
        all(
            args.report.resolve() != path
            and not (
                args.report.exists() and path.exists() and args.report.samefile(path)
            )
            for path in inputs
        ),
        "Report path must differ from input paths",
    )
    report: dict[str, Any] = {
        "success": False,
        "mode": "calls" if args.cases else "inventory-only",
        "require_all_tools": args.require_all_tools,
        "server": str(args.server.resolve()),
        "cwd": str(args.cwd.resolve()),
        "python": sys.executable,
        "python_version": sys.version.split()[0],
    }
    try:
        require(args.timeout > 0 and args.call_timeout > 0, "Timeouts must be positive")
        require(args.server.is_file(), "Server file does not exist")
        require(args.cwd.is_dir(), "Working directory does not exist")
        expected = json.loads(args.expected.read_text(encoding="utf-8-sig"))
        require(unique_names(expected), "Expected tools must be a nonempty list of unique names")
        cases = json.loads(args.cases.read_text(encoding="utf-8-sig")) if args.cases else []
        require(
            not args.require_all_tools or args.cases is not None,
            "--require-all-tools requires --cases",
        )
        if args.cases:
            validate_cases(cases, expected, args.require_all_tools)
        environment = parse_environment(args.env)
        try:
            report["fastmcp"] = importlib.metadata.version("fastmcp")
        except importlib.metadata.PackageNotFoundError:
            report["fastmcp"] = None
        asyncio.run(
            verify(
                args.server.resolve(), expected, cases, args.cwd.resolve(),
                args.timeout, args.call_timeout, report, environment,
            )
        )
    except Exception as error:  # noqa: BLE001 - reported in the JSON artifact
        report["success"] = False
        report["error"] = "%s: %s" % (type(error).__name__, error)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "success": report["success"],
                "mode": report["mode"],
                "cases_checked": len(report.get("cases", [])),
                "report": str(args.report),
            }
        )
    )
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
