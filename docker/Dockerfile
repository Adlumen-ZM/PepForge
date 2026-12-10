# syntax=docker/dockerfile:1.7

FROM ghcr.io/astral-sh/uv:0.13.13 AS uv_bin

FROM python:3.11-slim-bookworm AS pepforge-runner

LABEL org.opencontainers.image.title="pepforge-runner" \
      org.opencontainers.image.version="0.1.0" \
      org.opencontainers.image.description="Slim isolated runtime image for PepForge multi-agent experiments (Python Claude SDK + Codex SDK + literature parsers)"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:/usr/local/bin:${PATH}"

# 1. System CLI tools verified from BioForge/Codex workflows
RUN apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
       ca-certificates \
       curl \
       git \
       jq \
       poppler-utils \
       ripgrep \
       sqlite3 \
       tini \
    && rm -rf /var/lib/apt/lists/*

# 2. uv binary (no Node.js layer needed: Python SDKs already bundle claude/codex native binaries)
COPY --from=uv_bin /uv /uvx /usr/local/bin/

# 3. Locked Python agent + pipeline dependencies into root-owned /opt/venv
WORKDIR /opt/pepforge_build
COPY pyproject.toml uv.lock ./
RUN UV_CACHE_DIR=/tmp/uv-cache uv sync \
      --frozen \
      --no-dev \
      --group agent \
      --group pipeline \
      --no-install-project \
    && rm -rf /tmp/uv-cache /opt/pepforge_build \
    && ln -sf /opt/venv/lib/python3.11/site-packages/claude_agent_sdk/_bundled/claude /usr/local/bin/claude \
    && ln -sf /opt/venv/lib/python3.11/site-packages/codex_cli_bin/bin/codex /usr/local/bin/codex

# 4. Build-time smoke check: verify critical imports & CLIs exist
RUN /opt/venv/bin/python - <<'PY'
import importlib
import importlib.metadata

for mod in [
    "claude_agent_sdk",
    "openai_codex",
    "fastmcp",
    "mcp",
    "openai",
    "anthropic",
    "Bio",
    "httpx",
    "requests",
    "tenacity",
    "fitz",
    "pymupdf",
    "pymupdf4llm",
    "pdfplumber",
    "pypdf",
    "lxml",
    "bs4",
    "docx",
    "openpyxl",
    "pydantic",
    "jsonschema",
    "yaml",
    "rapidfuzz",
    "unidecode",
    "sqlite3",
]:
    importlib.import_module(mod)

for dist in ["claude-agent-sdk", "openai-codex", "fastmcp", "pymupdf", "pymupdf4llm", "pdfplumber", "biopython", "httpx"]:
    print(f"dist {dist}=={importlib.metadata.version(dist)}")
PY

RUN uv --version && codex --version && claude --version \
    && rg --version && pdftotext -v && pdfinfo -v && pdftoppm -v \
    && sqlite3 --version && jq --version && curl --version

# 5. Non-privileged runtime user, login-shell venv PATH, & lock down runtime env
RUN groupadd -g 10001 runner \
    && useradd -m -u 10001 -g 10001 -d /home/runner -s /bin/bash runner \
    && mkdir -p /opt/pepforge /templates/profile /run /cache /tmp/work /var/lib/pepforge/agent_home \
    && chown -R runner:runner /run /tmp/work /var/lib/pepforge \
    && printf '%s\n' \
       'export VIRTUAL_ENV="/opt/venv"' \
       'export UV_PROJECT_ENVIRONMENT="/opt/venv"' \
       'export PATH="/opt/venv/bin:/usr/local/bin:${PATH}"' \
       > /etc/profile.d/99-pepforge.sh \
    && chmod 0644 /etc/profile.d/99-pepforge.sh

COPY --chmod=0755 docker/entrypoint.sh /usr/local/bin/pepforge-entrypoint.sh

# Default offline / no-index flags to block runtime pip/uv stealth installs
ENV PIP_NO_INDEX=1 \
    UV_OFFLINE=1 \
    UV_NO_CACHE=1

USER runner
WORKDIR /tmp/work

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/pepforge-entrypoint.sh"]
CMD ["python", "--version"]
