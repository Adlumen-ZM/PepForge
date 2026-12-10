"""T4 per-paper workspace creation and read-only input staging."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import sys
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Any

#: Only configuration-shaped template files may cross from a profile into an
#: isolated agent home.  Histories, credentials, caches and arbitrary files are
#: deliberately excluded so one paper/slot cannot observe another.
ALLOWED_AGENT_TEMPLATE_FILES: Mapping[str, tuple[str, ...]] = {
    ".claude": ("settings.json", "CLAUDE.md"),
    ".codex": ("config.toml", "AGENTS.md"),
}


def _remove_tree(path: Path) -> None:
    """Remove a workspace tree even when staged files are read-only."""

    def _make_writable(target: str) -> None:
        try:
            os.chmod(target, stat.S_IRWXU)
        except OSError:
            pass

    def _onerror(func: Any, target: str, exc_info: Any) -> None:
        _make_writable(target)
        try:
            func(target)
        except OSError:
            pass

    def _onexc(func: Any, target: str, exc: BaseException) -> None:
        _make_writable(target)
        try:
            func(target)
        except OSError:
            pass

    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink():
        path.unlink()
        return
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_onexc)
    else:  # pragma: no cover - exercised on Python 3.11 runner images
        shutil.rmtree(path, onerror=_onerror)


def _safe_relative_path(name: str) -> Path:
    """Validate one caller-supplied relative filename (no traversal)."""

    if not isinstance(name, str) or not name.strip():
        raise ValueError("extra_readonly_files keys must be non-empty relative filenames")
    text = name.strip()
    if "\x00" in text:
        raise ValueError("filename must not contain NUL bytes")
    # Reject traversal expressed with either separator, not just the host one.
    if ".." in text.replace("\\", "/").split("/"):
        raise ValueError(f"path traversal is not allowed in staged filename: {name!r}")
    candidate = Path(text)
    if candidate.is_absolute() or candidate.drive or candidate.root:
        raise ValueError(f"staged filename must be relative: {name!r}")
    parts = tuple(part for part in candidate.parts if part not in ("", "."))
    if not parts:
        raise ValueError(f"staged filename must not be empty: {name!r}")
    return Path(*parts)


def _json_bytes(value: Mapping[str, Any] | str | Path, label: str) -> bytes:
    """Normalize a mapping, JSON string or JSON file into deterministic bytes."""

    if isinstance(value, Path):
        try:
            raw = value.read_text(encoding="utf-8-sig")
        except OSError as exc:
            raise ValueError(f"Cannot read {label} JSON from {value}: {exc}") from exc
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label} file is not valid JSON: {exc}") from exc
        return (json.dumps(decoded, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        )
    if isinstance(value, Mapping):
        decoded = dict(value)
    elif isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as exc:
            candidate = Path(value)
            if candidate.is_file():
                return _json_bytes(candidate, label)
            raise ValueError(f"{label} string is not valid JSON: {exc}") from exc
    else:
        raise TypeError(f"{label} must be a mapping, JSON string, or pathlib.Path")
    if not isinstance(decoded, (Mapping, list)):
        raise ValueError(f"{label} must contain a JSON object or array")
    return (json.dumps(decoded, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def create_isolated_agent_homes(
    root: Path,
    slot_name: str,
    profile_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Create fresh, per-slot Claude/Codex homes with no cross-paper state.

    The slot directory is deleted and recreated on every call, so stale
    histories, caches or credentials from a previous paper cannot leak into the
    next run.  When ``profile_dir`` is supplied only the whitelisted template
    files in :data:`ALLOWED_AGENT_TEMPLATE_FILES` are copied.
    """

    root_path = Path(root)
    safe_slot = SandboxSession._safe_paper_id(slot_name)
    slot_root = root_path / safe_slot
    _remove_tree(slot_root)
    slot_root.mkdir(parents=True, exist_ok=True)

    claude_dir = slot_root / ".claude"
    codex_dir = slot_root / ".codex"
    claude_dir.mkdir(parents=True, exist_ok=True)
    codex_dir.mkdir(parents=True, exist_ok=True)

    if profile_dir is not None:
        profile = Path(profile_dir)
        if not profile.is_dir():
            raise ValueError(f"profile_dir must be an existing directory: {profile}")
        for subdir, filenames in ALLOWED_AGENT_TEMPLATE_FILES.items():
            source_dir = profile / subdir
            if not source_dir.is_dir():
                continue
            for filename in filenames:
                source = source_dir / filename
                if not source.is_file() or source.is_symlink():
                    continue
                destination = slot_root / subdir / filename
                shutil.copyfile(source, destination)
                os.chmod(destination, 0o644)
    return claude_dir, codex_dir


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
        risk_flags: Mapping[str, Any] | str | Path | None = None,
        extra_readonly_files: Mapping[str, Mapping[str, Any] | str | Path] | None = None,
        reset: bool = False,
    ) -> None:
        safe_id = self._safe_paper_id(paper_id)
        self.paper_id = safe_id
        self.per_paper_sandbox = per_paper_sandbox
        self.work_root = Path(work_root)
        directory = f"paper_{safe_id}" if per_paper_sandbox else "batch"
        self.workspace = self.work_root / directory
        self.contract_path = self.workspace / "contract.json"
        self.markdown_path = self.workspace / "parsed.md"
        self.risk_flags_path = self.workspace / "risk_flags.json"
        self.extra_readonly_paths: dict[str, Path] = {}
        if reset and per_paper_sandbox:
            self.reset_workspace()
        else:
            self.create()
        self.stage_inputs(
            contract=contract,
            parsed_markdown=parsed_markdown,
            risk_flags=risk_flags,
            extra_readonly_files=extra_readonly_files,
        )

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

    def reset_workspace(self) -> Path:
        """Delete all prior per-paper files and recreate a clean workspace.

        The shared batch workspace is never wiped, because other papers may be
        using it.
        """

        if self.per_paper_sandbox:
            _remove_tree(self.workspace)
            self.extra_readonly_paths.clear()
        return self.create()

    @staticmethod
    def _stage_bytes(path: Path, content: bytes) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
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

    def stage_risk_flags(self, risk_flags: Mapping[str, Any] | str | Path) -> Path:
        """Stage ``risk_flags.json`` read-only next to the paper inputs."""

        return self._stage_bytes(self.risk_flags_path, _json_bytes(risk_flags, "risk_flags"))

    def stage_extra_readonly_files(
        self,
        extra_readonly_files: Mapping[str, Mapping[str, Any] | str | Path] | None,
    ) -> "SandboxSession":
        """Stage caller-supplied relative files as read-only workspace inputs.

        Mapping values are serialized as JSON, ``Path`` values are copied
        verbatim, and string values are written as UTF-8 text.  Absolute paths
        and any ``..`` traversal are rejected before a write occurs.
        """

        if extra_readonly_files is None:
            return self
        if not isinstance(extra_readonly_files, Mapping):
            raise TypeError("extra_readonly_files must be a mapping of relative name to content")
        workspace_root = self.workspace.resolve()
        staged: dict[str, Path] = {}
        for name, value in extra_readonly_files.items():
            relative = _safe_relative_path(name)
            target = self.workspace.joinpath(relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            resolved_parent = target.parent.resolve()
            if resolved_parent != workspace_root and workspace_root not in resolved_parent.parents:
                raise ValueError(f"staged filename escapes the sandbox workspace: {name!r}")
            if target.exists() and target.is_dir():
                raise ValueError(f"staged filename collides with a directory: {name!r}")
            if isinstance(value, Mapping):
                content = _json_bytes(value, name)
            elif isinstance(value, Path):
                try:
                    content = value.read_bytes()
                except OSError as exc:
                    raise ValueError(f"Cannot stage read-only file {name!r} from {value}: {exc}") from exc
            elif isinstance(value, str):
                content = value.encode("utf-8")
            elif isinstance(value, (bytes, bytearray)):
                content = bytes(value)
            else:
                raise TypeError(f"extra_readonly_files[{name!r}] must be mapping, string, or path")
            self._stage_bytes(target, content)
            staged[relative.as_posix()] = target
        self.extra_readonly_paths.update(staged)
        return self

    def stage_inputs(
        self,
        contract: Mapping[str, Any] | str | Path | None = None,
        parsed_markdown: str | Path | None = None,
        risk_flags: Mapping[str, Any] | str | Path | None = None,
        extra_readonly_files: Mapping[str, Mapping[str, Any] | str | Path] | None = None,
    ) -> "SandboxSession":
        self.create()
        if contract is not None:
            self.stage_contract(contract)
        if parsed_markdown is not None:
            self.stage_markdown(parsed_markdown)
        if risk_flags is not None:
            self.stage_risk_flags(risk_flags)
        if extra_readonly_files is not None:
            self.stage_extra_readonly_files(extra_readonly_files)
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


__all__ = ["SandboxSession", "create_isolated_agent_homes", "ALLOWED_AGENT_TEMPLATE_FILES"]
