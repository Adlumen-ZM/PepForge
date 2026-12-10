"""T4 per-paper workspace creation and read-only input staging."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Any


class SandboxSession:
    """Own one paper workspace, or use the explicitly shared batch workspace.

    Construction creates the workspace under ``work_root`` (``/tmp/work`` in
    the runner). Input staging fixes file permissions to read-only after each
    write. The directory remains writable for paper-specific agent artifacts.
    """

    def __init__(
        self,
        paper_id: str,
        per_paper_sandbox: bool = True,
        work_root: str | Path = "/tmp/work",
        contract: Mapping[str, Any] | str | Path | None = None,
        parsed_markdown: str | Path | None = None,
    ) -> None:
        safe_id = self._safe_paper_id(paper_id)
        self.paper_id = safe_id
        self.per_paper_sandbox = per_paper_sandbox
        self.work_root = Path(work_root)
        directory = f"paper_{safe_id}" if per_paper_sandbox else "batch"
        self.workspace = self.work_root / directory
        self.contract_path = self.workspace / "contract.json"
        self.markdown_path = self.workspace / "parsed.md"
        self.create()
        self.stage_inputs(contract=contract, parsed_markdown=parsed_markdown)

    @staticmethod
    def _safe_paper_id(paper_id: str) -> str:
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError("paper_id must be a non-empty string")
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", paper_id.strip())
        safe_id = safe_id.strip("._-")
        if not safe_id:
            raise ValueError("paper_id must contain at least one letter, digit, or safe symbol")
        return safe_id

    @property
    def workdir(self) -> Path:
        """Compatibility alias for backend request construction."""

        return self.workspace

    def create(self) -> Path:
        self.workspace.mkdir(parents=True, exist_ok=True)
        if not self.workspace.is_dir():
            raise NotADirectoryError(f"Sandbox workspace is not a directory: {self.workspace}")
        return self.workspace

    @staticmethod
    def _stage_bytes(path: Path, content: bytes) -> Path:
        if path.exists():
            path.chmod(0o644)
        with path.open("wb") as handle:
            handle.write(content)
        path.chmod(0o444)
        return path

    def stage_contract(self, contract: Mapping[str, Any] | str | Path) -> Path:
        """Stage a mapping, JSON string, or source JSON file as read-only."""

        if isinstance(contract, Path):
            try:
                content = contract.read_bytes()
                decoded = json.loads(content.decode("utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Cannot stage contract JSON from {contract}: {exc}") from exc
        elif isinstance(contract, Mapping):
            content = (
                json.dumps(contract, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
            ).encode("utf-8")
            decoded = dict(contract)
        elif isinstance(contract, str):
            try:
                decoded = json.loads(contract)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Contract string is not valid JSON: {exc}") from exc
            content = (json.dumps(decoded, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        else:
            raise TypeError("contract must be a mapping, JSON string, or pathlib.Path")

        if not isinstance(decoded, Mapping):
            raise ValueError("contract.json must contain a top-level JSON object")
        return self._stage_bytes(self.contract_path, content)

    def stage_markdown(self, parsed_markdown: str | Path) -> Path:
        """Stage parsed Markdown text or a source file as ``parsed.md``."""

        if isinstance(parsed_markdown, Path):
            try:
                content = parsed_markdown.read_bytes()
            except OSError as exc:
                raise ValueError(f"Cannot stage parsed Markdown from {parsed_markdown}: {exc}") from exc
            try:
                content.decode("utf-8")
            except UnicodeError as exc:
                raise ValueError(f"Parsed Markdown must be UTF-8: {parsed_markdown}") from exc
        elif isinstance(parsed_markdown, str):
            content = parsed_markdown.encode("utf-8")
        else:
            raise TypeError("parsed_markdown must be a string or pathlib.Path")
        return self._stage_bytes(self.markdown_path, content)

    def stage_inputs(
        self,
        contract: Mapping[str, Any] | str | Path | None = None,
        parsed_markdown: str | Path | None = None,
    ) -> "SandboxSession":
        self.create()
        if contract is not None:
            self.stage_contract(contract)
        if parsed_markdown is not None:
            self.stage_markdown(parsed_markdown)
        return self

    def close(self) -> None:
        """Keep completed workspaces available for audit and host-side export."""

    def __enter__(self) -> "SandboxSession":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


__all__ = ["SandboxSession"]
