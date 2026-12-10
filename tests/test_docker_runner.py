"""Docker isolation, read-only lock, and runtime dependency smoke tests for pepforge-runner."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE = os.environ.get("PEPFORGE_IMAGE", "pepforge-runner:v0.1.0")


def run_in_container(
    cmd: str,
    *,
    mounts: list[tuple[Path, str, str]] | None = None,
    extra_args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    docker_cmd = [
        "docker",
        "run",
        "--rm",
        "--memory=2g",
        "--cpus=2",
        "--pids-limit=256",
    ]
    for host_path, container_path, mode in mounts or []:
        docker_cmd.extend(["-v", f"{host_path.as_posix()}:{container_path}:{mode}"])
    if extra_args:
        docker_cmd.extend(extra_args)
    docker_cmd.extend([IMAGE, "bash", "-lc", cmd])
    env = {
        k: v
        for k, v in os.environ.items()
        if k.lower() not in {"http_proxy", "https_proxy"}
    }
    return subprocess.run(
        docker_cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        env=env,
    )


class PepForgeDockerRunnerTests(unittest.TestCase):
    def test_entrypoint_has_lf_line_endings(self) -> None:
        raw = (REPO_ROOT / "docker" / "entrypoint.sh").read_bytes()
        self.assertNotIn(b"\r\n", raw, "docker/entrypoint.sh must use LF endings")

    def test_non_root_user_and_readonly_package_lock(self) -> None:
        script = """
set -e
test "$(id -u)" = "10001"
test "$HOME" = "/var/lib/pepforge/agent_home"
test "$CLAUDE_CONFIG_DIR" = "/var/lib/pepforge/agent_home/.claude"
test "$CODEX_HOME" = "/var/lib/pepforge/agent_home/.codex"
test "$PIP_NO_INDEX" = "1"
test "$UV_OFFLINE" = "1"
test "$(which python)" = "/opt/venv/bin/python"
! touch /opt/venv/_should_fail 2>/dev/null
echo "ISOLATION_LOCK_OK"
"""
        res = run_in_container(
            script,
            mounts=[(REPO_ROOT / "docker" / "profiles" / "blank", "/templates/profile", "ro")],
        )
        self.assertEqual(res.returncode, 0, res.stderr + "\n" + res.stdout)
        self.assertIn("ISOLATION_LOCK_OK", res.stdout)

        # Explicitly check runtime pip/uv install attempts fail
        for install_cmd in [
            "pip install six",
            "uv pip install six",
        ]:
            blocked = run_in_container(install_cmd)
            self.assertNotEqual(
                blocked.returncode,
                0,
                f"Expected runtime install to fail cleanly: {install_cmd}",
            )

    def test_profile_ro_copy_and_single_run_volume_rw(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
            run_dir = Path(tmp) / "run01"
            run_dir.mkdir(parents=True, exist_ok=True)
            other_dir = Path(tmp) / "run_secret_other"
            other_dir.mkdir(parents=True, exist_ok=True)
            (other_dir / "secret.txt").write_text("DO_NOT_SEE", encoding="utf-8")

            script = """
set -e
! touch /templates/profile/_ro_test 2>/dev/null
test -f /var/lib/pepforge/agent_home/.claude/settings.json
test -f /var/lib/pepforge/agent_home/.codex/config.toml
echo "ephemeral_ok" > /var/lib/pepforge/agent_home/session_tmp.txt
echo "run_ok" > /run/output_marker.txt
test ! -e /root/.claude
test ! -d /home/runner/.claude
test ! -e /run_secret_other
echo "PROFILE_AND_VOLUME_OK"
"""
            res = run_in_container(
                script,
                mounts=[
                    (REPO_ROOT / "docker" / "profiles" / "blank", "/templates/profile", "ro"),
                    (run_dir, "/run", "rw"),
                ],
            )
            self.assertEqual(res.returncode, 0, res.stderr + "\n" + res.stdout)
            self.assertIn("PROFILE_AND_VOLUME_OK", res.stdout)
            self.assertEqual(
                (run_dir / "output_marker.txt").read_text(encoding="utf-8").strip(),
                "run_ok",
            )

    def test_required_clis_and_python_packages_present_without_eval_bloat(self) -> None:
        script = """
set -e
! command -v node
! command -v npm
python --version
uv --version
test "$(which claude)" = "/usr/local/bin/claude"
test "$(which codex)" = "/usr/local/bin/codex"
codex --version
claude --version
rg --version | head -n 1
pdftotext -v 2>&1 | head -n 1
pdfinfo -v 2>&1 | head -n 1
pdftoppm -v 2>&1 | head -n 1
sqlite3 --version
jq --version
curl --version | head -n 1
python - <<'PY'
import importlib
import sys
assert sys.prefix == "/opt/venv", f"Unexpected sys.prefix={sys.prefix}"
from openai_codex import Codex, AsyncCodex, CodexConfig
from claude_agent_sdk import ClaudeAgentOptions, query, ClaudeSDKClient
for m in [
    "claude_agent_sdk", "openai_codex", "fastmcp", "mcp",
    "openai", "anthropic", "Bio", "httpx", "requests", "tenacity",
    "fitz", "pymupdf", "pymupdf4llm", "pdfplumber", "pypdf",
    "lxml", "bs4", "docx", "openpyxl", "pydantic", "jsonschema",
    "yaml", "rapidfuzz", "unidecode", "sqlite3",
]:
    importlib.import_module(m)
for absent in ["sqlglot", "lightgbm", "sklearn"]:
    try:
        importlib.import_module(absent)
    except ModuleNotFoundError:
        pass
    else:
        raise AssertionError(f"Eval-only package {absent} leaked into runner image")
print("RUNTIME_DEPS_OK")
PY
"""
        res = run_in_container(script)
        self.assertEqual(res.returncode, 0, res.stderr + "\n" + res.stdout)
        self.assertIn("RUNTIME_DEPS_OK", res.stdout)
        self.assertNotIn("Refusing to create helper binaries", res.stderr)


if __name__ == "__main__":
    unittest.main()
