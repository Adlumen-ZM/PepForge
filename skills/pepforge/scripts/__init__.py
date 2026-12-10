"""Command-line pipeline scripts for the PepForge curation skill.

Each module is importable without the optional heavy dependencies it guards
(``pymupdf``, ``fastmcp``, ``rapidfuzz``, ``tenacity``, ``openpyxl``, ...) so
unit tests and offline JATS work on a bare host Python.
"""

from __future__ import annotations

__all__ = ["search_fetch", "parse_md", "db_compiler", "package_knowledge"]
