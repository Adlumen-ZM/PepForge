"""MCP servers shipped with the PepForge curation skill.

* :mod:`pepforge_db_mcp` -- read/write curation gateway (pending records, human
  verdicts with the quote gatekeeper, paper summaries).
* :mod:`knowledge_mcp_template` -- read-only query server bundled into a
  verified-only knowledge agent.
* :mod:`verify_mcp` -- stdio server verification harness.

Importing this package does not require ``fastmcp``; submodules import it
lazily only when a server is actually started.
"""

from __future__ import annotations

__all__ = ["pepforge_db_mcp", "knowledge_mcp_template", "verify_mcp"]
