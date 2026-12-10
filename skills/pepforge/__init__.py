"""PepForge skill package: literature retrieval, parsing, compilation and MCP access.

The modules in this package are deliberately self-contained: every path is
supplied by a CLI flag or by a ``PEPFORGE_*`` environment variable, and nothing
here imports the host ``runner/`` package or contains an absolute host path.

Public entry points live in subpackages:

* ``pepforge.scripts.search_fetch`` -- deterministic Europe PMC / NCBI /
  OpenAlex / Crossref retrieval with a SHA-256 cache and identity locks.
* ``pepforge.scripts.parse_md`` -- JATS / PDF / Office extraction plus risk
  flag detection and optional page rendering for vision review.
* ``pepforge.scripts.db_compiler`` -- frozen-contract SQLite compiler and the
  deterministic ``$S_{rev}$`` record rubric.
* ``pepforge.scripts.package_knowledge`` -- verified-only knowledge bundle
  packager.
* ``pepforge.mcp`` -- FastMCP servers (curation gateway and read-only query
  template).
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__"]
