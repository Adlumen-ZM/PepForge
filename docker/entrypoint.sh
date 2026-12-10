#!/usr/bin/env bash
set -euo pipefail

# Per-container ephemeral home outside /tmp (Codex CLI refuses helper binaries under /tmp)
# so :ro profile templates remain immutable and host ~/.claude, ~/.codex, ~/.agents never leak.
AGENT_HOME="${PEPFORGE_AGENT_HOME:-/var/lib/pepforge/agent_home}"
mkdir -p "${AGENT_HOME}"

if [ -d /templates/profile ]; then
  cp -rT --no-preserve=mode,ownership /templates/profile "${AGENT_HOME}" 2>/dev/null || \
    cp -r /templates/profile/. "${AGENT_HOME}/" 2>/dev/null || true
fi

mkdir -p "${AGENT_HOME}/.claude" "${AGENT_HOME}/.codex" "${AGENT_HOME}/.cache" /tmp/work

export HOME="${AGENT_HOME}"
export CLAUDE_CONFIG_DIR="${CLAUDE_CONFIG_DIR:-${AGENT_HOME}/.claude}"
export CODEX_HOME="${CODEX_HOME:-${AGENT_HOME}/.codex}"
export XDG_CACHE_HOME="${AGENT_HOME}/.cache"
export XDG_CONFIG_HOME="${AGENT_HOME}/.config"

# Enforce read-only / offline package policy at runtime
export VIRTUAL_ENV="/opt/venv"
export PATH="/opt/venv/bin:/usr/local/bin:${PATH}"
export PIP_NO_INDEX="${PIP_NO_INDEX:-1}"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export UV_OFFLINE="${UV_OFFLINE:-1}"
export UV_NO_CACHE="${UV_NO_CACHE:-1}"

if [ -d /opt/pepforge ]; then
  export PYTHONPATH="/opt/pepforge${PYTHONPATH:+:${PYTHONPATH}}"
fi

exec "$@"
