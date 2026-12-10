#!/usr/bin/env python3
"""Deterministic JATS / PDF / Office parsing plus risk-flag detection.

Design constraints
------------------
* JATS ``<table-wrap>`` extraction and every risk detector use the standard
  library only, so they work on a host Python without PyMuPDF.
* PDF extraction uses guarded imports in this order: ``pymupdf4llm`` ->
  ``pymupdf``/``fitz`` -> ``pdfplumber``.  Page rendering uses ``pymupdf`` when
  available and otherwise the ``pdftoppm`` binary.
* Spreadsheet and Word supplements use ``openpyxl`` / ``python-docx`` when
  installed; CSV/TSV use the standard library.
* Vision rendering is controlled by ``--vision-mode {never,risk_flag,always}``.
  ``risk_flag`` renders only pages that carry a visual risk (low text, scanned,
  image-heavy, dense table or a table split across pages).

Everything is deterministic: stable ordering, no wall-clock timestamps in
documents, LF endings and atomic JSON writes.  No host absolute paths are
embedded; callers pass ``--input`` / ``--output-dir``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET
from html import unescape as html_unescape
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = 1
RISK_DETECTOR_VERSION = "pepforge-risk-v1"
VISION_MODES = ("never", "risk_flag", "always")

#: ASCII spellings that usually mean a Greek/special symbol was lost in
#: conversion (``uM`` -> microM, ``+/-`` -> "plus or minus", ``degC``).
SUSPECT_UNIT_TOKENS = (
    "umol/L", "umol/l", "ug/mL", "ug/ml", "ug/uL", "ug/ul",
    "uM", "uL", "ug", "ul", "degC", "deg C", "degrees C", "deg", "+/-", "+−",
)
VISUAL_FLAGS = frozenset(
    {
        "scanned_or_low_text_page",
        "image_heavy_page",
        "dense_table",
        "multi_page_table_break",
        "no_usable_text_layer",
    }
)
_CONTINUED_RE = re.compile(r"(?i)\b(?:cont(?:inued|'?d)|contd)\b")
_PAGE_MARKER_RE = re.compile(r"<!--\s*PDF page (\d+)\s*-->")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _optional(name: str) -> Any:
    """Import an optional dependency, returning ``None`` when unavailable."""
    try:
        return importlib.import_module(name)
    except Exception:  # ImportError plus broken installs
        return None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: str | os.PathLike[str], value: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, target)
    return target


def read_text(path: str | os.PathLike[str]) -> str:
    return Path(path).read_text(encoding="utf-8-sig")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _text(element: Any) -> str:
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def _first_child(element: Any, name: str) -> Any:
    if element is None:
        return None
    for child in element:
        if _local(child.tag) == name:
            return child
    return None


def _first_descendant(element: Any, name: str) -> Any:
    if element is None:
        return None
    for child in element.iter():
        if _local(child.tag) == name:
            return child
    return None


def _descendants(element: Any, name: str) -> list[Any]:
    if element is None:
        return []
    return [child for child in element.iter() if _local(child.tag) == name]


def _xlink_href(element: Any) -> str | None:
    for key, value in element.attrib.items():
        if key.rsplit("}", 1)[-1] in {"href", "HREF"}:
            return value
    return None


def _md_inline(value: Any) -> str:
    text = "" if value is None else str(value)
    text = re.sub(r"\s+", " ", text).strip()
    text = html_unescape(text)
    text = text.replace("\\", "\\\\").replace("|", "\\|")
    return text


def _md_cell(value: Any) -> str:
    text = _md_inline(value)
    return text if text else " "


def _read_source(source: Any) -> tuple[bytes, dict[str, Any]]:
    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
        return data, {"kind": "bytes", "sha256": sha256_bytes(data), "bytes": len(data)}
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if path.is_file():
            data = path.read_bytes()
            return data, {
                "kind": "file", "path": str(path.resolve()), "name": path.name,
                "sha256": sha256_bytes(data), "bytes": len(data), "suffix": path.suffix.lower(),
            }
        if isinstance(source, str) and source.lstrip().startswith("<"):
            data = source.encode("utf-8")
            return data, {"kind": "inline_xml", "sha256": sha256_bytes(data), "bytes": len(data)}
        raise FileNotFoundError(str(source))
    raise TypeError("source must be a path, bytes or XML string")


# ---------------------------------------------------------------------------
# JATS XML
# ---------------------------------------------------------------------------


def _jats_rows(table: Any) -> tuple[list[str], list[list[str]]]:
    """Return ``(header, body)`` rows with colspan holes padded."""
    header: list[str] = []
    body: list[list[str]] = []
    for row in table.iter():
        if _local(row.tag) != "tr":
            continue
        cells = [cell for cell in row if _local(cell.tag) in {"td", "th"}]
        if not cells:
            continue
        values: list[str] = []
        for cell in cells:
            try:
                colspan = max(1, int(cell.get("colspan", "1")))
            except (TypeError, ValueError):
                colspan = 1
            values.append(_text(cell))
            values.extend("" for _ in range(colspan - 1))
        is_header = all(_local(cell.tag) == "th" for cell in cells)
        if is_header and not header:
            header = values
        else:
            body.append(values)
    return header, body


def rows_to_markdown(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render a rectangular Markdown table (padded, pipe-escaped)."""
    normalized_rows = [list(row) for row in rows]
    width = max([len(header)] + [len(row) for row in normalized_rows] + [1])
    columns = list(header) + [""] * (width - len(header))
    if not any(column.strip() for column in columns):
        columns = ["Column %d" % (index + 1) for index in range(width)]
    lines = [
        "| " + " | ".join(_md_cell(column) for column in columns) + " |",
        "| " + " | ".join("---" for _ in range(width)) + " |",
    ]
    for row in normalized_rows:
        padded = list(row) + [""] * (width - len(row))
        lines.append("| " + " | ".join(_md_cell(cell) for cell in padded) + " |")
    return "\n".join(lines)


def parse_table_wrap(wrap: Any) -> dict[str, Any]:
    """Convert one JATS ``<table-wrap>`` into a structured, Markdown-ready table."""
    label = _text(_first_child(wrap, "label")) or _text(_first_descendant(wrap, "label"))
    caption = _text(_first_child(wrap, "caption")) or _text(_first_descendant(wrap, "caption"))
    footnotes = [
        _text(foot)
        for foot in _descendants(wrap, "table-wrap-foot")
        if _text(foot)
    ]
    table = _first_descendant(wrap, "table")
    header: list[str] = []
    rows: list[list[str]] = []
    if table is not None:
        header, rows = _jats_rows(table)
    columns = max([len(header)] + [len(row) for row in rows] + [0])
    warnings: list[str] = []
    if columns == 0:
        warnings.append("table-wrap contains no parsed rows")
    if any(_local(cell.tag) == "td" and cell.get("rowspan") not in (None, "1") for cell in wrap.iter()):
        warnings.append("rowspan values were flattened; verify merged cells against the source")
    markdown = rows_to_markdown(header, rows) if columns else ""
    return {
        "label": label,
        "caption": caption,
        "headers": header,
        "rows": rows,
        "row_count": len(rows),
        "column_count": columns,
        "footnotes": footnotes,
        "markdown": markdown,
        "warnings": warnings,
    }


def parse_jats(source: Any) -> dict[str, Any]:
    """Parse a JATS XML article into Markdown with table-aware structure."""
    raw, origin = _read_source(source)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as error:
        raise ValueError("input is not well-formed XML: %s" % error) from error
    if _local(root.tag) != "article":
        raise ValueError("input is not a JATS <article> document")
    front = _first_child(root, "front")
    front_or_root = front if front is not None else root
    metadata: dict[str, Any] = {
        "title": _text(_first_descendant(front_or_root, "article-title")),
        "journal": _text(_first_descendant(front_or_root, "journal-title")),
        "pmid": None,
        "doi": None,
        "pmcid": None,
        "publication_year": None,
        "authors": [],
    }
    for identifier in _descendants(front_or_root, "article-id"):
        kind = (identifier.get("pub-id-type") or "").lower()
        value = _text(identifier)
        if not value:
            continue
        if kind == "pmid":
            metadata["pmid"] = value
        elif kind == "doi":
            metadata["doi"] = value
        elif kind in {"pmcid", "pmc"}:
            metadata["pmcid"] = value
    for date in _descendants(front_or_root, "pub-date"):
        year = _text(_first_child(date, "year"))
        if year.isdigit():
            metadata["publication_year"] = int(year)
            break
    for contrib in _descendants(front_or_root, "contrib"):
        surname = _text(_first_child(contrib, "surname"))
        given = _text(_first_child(contrib, "given-names"))
        if surname:
            metadata["authors"].append(("%s %s" % (given, surname)).strip())

    blocks: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    figures: list[dict[str, Any]] = []
    notes: list[str] = []

    def walk(element: Any, depth: int) -> None:
        for child in list(element):
            tag = _local(child.tag)
            if tag == "sec":
                title = _text(_first_child(child, "title"))
                if title:
                    blocks.append({"kind": "heading", "level": depth + 1, "text": title})
                walk(child, depth + 1)
            elif tag in {"title", "label", "caption", "article-title"}:
                continue
            elif tag == "p":
                text = _text(child)
                if text:
                    blocks.append({"kind": "paragraph", "text": text})
            elif tag == "table-wrap":
                table = parse_table_wrap(child)
                index = len(tables)
                tables.append(table)
                blocks.append({"kind": "table", "index": index})
            elif tag == "fig":
                label = _text(_first_child(child, "label"))
                caption = _text(_first_child(child, "caption"))
                graphic = _first_descendant(child, "graphic")
                figure = {
                    "label": label,
                    "caption": caption,
                    "href": _xlink_href(graphic) if graphic is not None else None,
                }
                index = len(figures)
                figures.append(figure)
                blocks.append({"kind": "figure", "index": index})
            elif tag == "list":
                items = [_text(item) for item in _descendants(child, "list-item")]
                items = [item for item in items if item]
                if items:
                    ordered = (child.get("list-type") or "bullet") == "order"
                    blocks.append({"kind": "list", "ordered": ordered, "items": items})
            elif tag == "disp-formula":
                text = _text(child)
                if text:
                    blocks.append({"kind": "code", "text": text})
            elif tag in {"supplementary-material", "media"}:
                href = _xlink_href(child)
                label = _text(_first_child(child, "label")) or "Supplementary material"
                if href or label:
                    blocks.append({"kind": "supplementary", "label": label, "href": href})
            elif tag in {"ref-list", "ack", "fn-group", "glossary"}:
                continue
            else:
                walk(child, depth)

    abstract = _first_descendant(root, "abstract")
    abstract_blocks: list[dict[str, Any]] = []
    if abstract is not None:
        for paragraph in _descendants(abstract, "p"):
            text = _text(paragraph)
            if text:
                abstract_blocks.append({"kind": "paragraph", "text": text})
    body = _first_child(root, "body")
    body_blocks: list[dict[str, Any]] = []
    if body is not None:
        walk(body, 1)
        body_blocks = blocks

    references: list[dict[str, Any]] = []
    ref_list = _first_descendant(root, "ref-list")
    if ref_list is not None:
        for ref in _descendants(ref_list, "ref"):
            label = _text(_first_child(ref, "label"))
            citation = _text(_first_descendant(ref, "mixed-citation")) or _text(_first_descendant(ref, "element-citation"))
            if label or citation:
                references.append({"label": label, "citation": citation})
    back = _first_child(root, "back")
    if back is not None:
        for supplementary in _descendants(back, "supplementary-material"):
            href = _xlink_href(supplementary)
            label = _text(_first_child(supplementary, "label")) or "Supplementary material"
            blocks.append({"kind": "supplementary", "label": label, "href": href})

    parts: list[str] = []
    title = metadata["title"] or "Untitled JATS article"
    parts.append("# " + _md_inline(title))
    identity_bits: list[str] = []
    if metadata["journal"]:
        identity_bits.append("*%s*" % _md_inline(metadata["journal"]))
    if metadata["publication_year"]:
        identity_bits.append(str(metadata["publication_year"]))
    if metadata["pmid"]:
        identity_bits.append("PMID: %s" % metadata["pmid"])
    if metadata["doi"]:
        identity_bits.append("DOI: %s" % metadata["doi"])
    if metadata["pmcid"]:
        identity_bits.append("PMCID: %s" % metadata["pmcid"])
    if identity_bits:
        parts.append("; ".join(identity_bits))
    if abstract_blocks:
        parts.append("## Abstract")
        parts.extend(block["text"] for block in abstract_blocks)

    headings = 0
    paragraphs = len(abstract_blocks)
    for block in body_blocks:
        kind = block["kind"]
        if kind == "heading":
            headings += 1
            parts.append("#" * min(int(block["level"]) + 1, 6) + " " + _md_inline(block["text"]))
        elif kind == "paragraph":
            paragraphs += 1
            parts.append(_md_inline(block["text"]))
        elif kind == "list":
            marker = "1." if block.get("ordered") else "-"
            parts.append("\n".join(("%s %s" % (marker, _md_inline(item))) for item in block["items"]))
        elif kind == "code":
            parts.append("~~~text\n%s\n~~~" % block["text"])
        elif kind == "table":
            table = tables[block["index"]]
            caption = " ".join(part for part in (table["label"], table["caption"]) if part)
            table_parts = []
            if caption:
                table_parts.append("**%s**" % _md_inline(caption))
            if table["markdown"]:
                table_parts.append(table["markdown"])
            if table["footnotes"]:
                table_parts.extend("*%s*" % _md_inline(note) for note in table["footnotes"])
            parts.append("\n\n".join(table_parts))
        elif kind == "figure":
            figure = figures[block["index"]]
            caption = " ".join(part for part in (figure["label"], figure["caption"]) if part)
            figure_parts = ["*%s*" % _md_inline(caption)] if caption else []
            if figure.get("href"):
                figure_parts.append("Graphic: `%s`" % figure["href"])
            parts.append("\n\n".join(figure_parts))
        elif kind == "supplementary":
            label = _md_inline(block["label"])
            parts.append("Supplementary: %s%s" % (label, (" (`%s`)" % block["href"]) if block.get("href") else ""))
    if references:
        parts.append("## References")
        parts.append(
            "\n".join(
                ("%s %s" % (ref["label"], ref["citation"])).strip()
                for ref in references
            )
        )
    markdown = "\n\n".join(part for part in parts if part).strip() + "\n"
    if tables:
        notes.append("%d JATS table-wrap element(s) rendered as Markdown tables." % len(tables))
    if figures:
        notes.append("%d figure caption(s) captured; graphics are referenced, not embedded." % len(figures))

    counts = {
        "characters": len(markdown),
        "words": len(markdown.split()),
        "paragraphs": paragraphs,
        "headings": headings + 1,
        "tables": len(tables),
        "figures": len(figures),
        "references": len(references),
        "sections": headings,
    }
    document = {
        "schema_version": SCHEMA_VERSION,
        "source": origin,
        "metadata": metadata,
        "markdown": markdown,
        "blocks": body_blocks,
        "pages": [],
        "tables": tables,
        "figures": figures,
        "references": references,
        "counts": counts,
        "notes": notes,
        "conversion": {"kind": "jats", "table_aware": True, "pdf_backend": None,
                       "optional_modules": {}},
    }
    document["risk_flags"] = detect_risk_flags(document)
    return document


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------


def _pdf_module() -> Any:
    return _optional("pymupdf") or _optional("fitz")


def _pdf_page_record(page: Any, number: int) -> dict[str, Any]:
    try:
        text = page.get_text("text") or ""
    except Exception:
        text = ""
    width = float(getattr(page.rect, "width", 0.0) or 0.0)
    height = float(getattr(page.rect, "height", 0.0) or 0.0)
    area = width * height
    images: list[Any] = []
    try:
        images = list(page.get_image_info() or [])
    except Exception:
        images = []
    image_area = 0.0
    for image in images:
        bbox = image.get("bbox") if isinstance(image, Mapping) else None
        if not bbox or len(bbox) != 4:
            continue
        try:
            x0, y0, x1, y1 = (float(value) for value in bbox)
        except (TypeError, ValueError):
            continue
        clipped_w = max(0.0, min(x1, width) - max(x0, 0.0))
        clipped_h = max(0.0, min(y1, height) - max(y0, 0.0))
        image_area += clipped_w * clipped_h
    ratio = (image_area / area) if area else 0.0
    stripped = text.strip()
    return {
        "page": number,
        "text": text,
        "characters": len(stripped),
        "words": len(stripped.split()),
        "images": len(images),
        "image_area_ratio": round(min(1.0, ratio), 4),
        "scanned": len(stripped) < 40,
        "width": round(width, 2),
        "height": round(height, 2),
    }


def _pdf_markdown_with_pymupdf4llm(pdf_path: Path, page_count: int) -> tuple[list[str] | None, list[str]]:
    module = _optional("pymupdf4llm")
    if module is None:
        return None, ["pymupdf4llm is not installed; using plain page text"]
    try:
        chunks = module.to_markdown(str(pdf_path), page_chunks=True)
    except Exception as error:  # fall back to plain text
        return None, ["pymupdf4llm layout extraction failed (%s); using plain page text" % type(error).__name__]
    texts: list[str] = []
    for chunk in chunks:
        if isinstance(chunk, Mapping):
            texts.append(str(chunk.get("text") or ""))
        else:
            texts.append(str(chunk or ""))
    if len(texts) < page_count:
        texts.extend("" for _ in range(page_count - len(texts)))
    return texts[:page_count], []


def _pdf_text_with_pdfplumber(pdf_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    module = _optional("pdfplumber")
    if module is None:
        return [], [], ["pdfplumber is not installed; table extraction from PDF is unavailable"]
    pages: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    notes: list[str] = []
    try:
        with module.open(str(pdf_path)) as document:
            for index, page in enumerate(document.pages, 1):
                text = page.extract_text() or ""
                pages.append({"page": index, "text": text, "characters": len(text.strip())})
                try:
                    extracted = page.extract_tables() or []
                except Exception:
                    extracted = []
                for table_index, table in enumerate(extracted, 1):
                    rows = [[("" if cell is None else str(cell)).strip() for cell in row] for row in table]
                    rows = [row for row in rows if any(row)]
                    if len(rows) < 2:
                        continue
                    tables.append(
                        {
                            "label": "",
                            "caption": "pdfplumber table %d on page %d" % (table_index, index),
                            "headers": rows[0],
                            "rows": rows[1:],
                            "row_count": len(rows) - 1,
                            "column_count": max(len(row) for row in rows),
                            "footnotes": [],
                            "markdown": rows_to_markdown(rows[0], rows[1:]),
                            "warnings": ["derived from pdfplumber geometry; verify cells against the page image"],
                            "page": index,
                        }
                    )
    except Exception as error:
        notes.append("pdfplumber extraction failed (%s)" % type(error).__name__)
    if tables:
        notes.append("%d PDF table(s) extracted with pdfplumber geometry." % len(tables))
    return pages, tables, notes


def _render_pages(
    pdf_path: Path,
    page_numbers: Sequence[int],
    output_dir: Path,
    dpi: int,
    stem: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    rendered: list[dict[str, Any]] = []
    notes: list[str] = []
    if not page_numbers:
        return rendered, notes
    output_dir.mkdir(parents=True, exist_ok=True)
    backend = _pdf_module()
    if backend is not None:
        try:
            document = backend.open(str(pdf_path))
            try:
                for number in page_numbers:
                    target = output_dir / ("%s-p%04d.png" % (stem, number))
                    pixmap = document[number - 1].get_pixmap(dpi=dpi, alpha=False)
                    pixmap.save(str(target))
                    rendered.append({"page": number, "path": str(target), "dpi": dpi})
            finally:
                document.close()
            return rendered, notes
        except Exception as error:
            notes.append("pymupdf rendering failed (%s); trying pdftoppm" % type(error).__name__)
    executable = shutil.which("pdftoppm")
    if not executable:
        raise RuntimeError("page rendering requires pymupdf or the pdftoppm binary")
    for number in page_numbers:
        target = output_dir / ("%s-p%04d.png" % (stem, number))
        command = [
            executable, "-r", str(dpi), "-f", str(number), "-l", str(number),
            "-png", "-singlefile", str(pdf_path), str(target.with_suffix("")),
        ]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0 or not target.is_file():
            raise RuntimeError(
                "pdftoppm failed for page %d: %s"
                % (number, (completed.stderr or "").strip()[:200] or "no output")
            )
        rendered.append({"page": number, "path": str(target), "dpi": dpi})
    notes.append("pages rendered with pdftoppm")
    return rendered, notes


def parse_pdf(
    pdf_path: str | os.PathLike[str],
    *,
    vision_mode: str = "never",
    render_dir: str | os.PathLike[str] | None = None,
    dpi: int = 150,
    extract_tables: bool = True,
) -> dict[str, Any]:
    """Extract a PDF into Markdown plus page/risk metadata and optional PNGs."""
    if vision_mode not in VISION_MODES:
        raise ValueError("vision_mode must be one of %s" % (", ".join(VISION_MODES),))
    if not 40 <= int(dpi) <= 600:
        raise ValueError("dpi must be between 40 and 600")
    path = Path(pdf_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(str(path))
    raw = path.read_bytes()
    backend = _pdf_module()
    notes: list[str] = []
    pages: list[dict[str, Any]] = []
    page_markdown: list[str] = []
    tables: list[dict[str, Any]] = []
    document = None

    if backend is not None:
        document = backend.open(str(path))
        try:
            if getattr(document, "needs_pass", False):
                raise ValueError("encrypted PDF: decrypt it before parsing")
            page_count = len(document)
            pages = [_pdf_page_record(document[index], index + 1) for index in range(page_count)]
            layout, layout_notes = _pdf_markdown_with_pymupdf4llm(path, page_count)
            notes.extend(layout_notes)
            if layout is not None:
                page_markdown = layout
            else:
                page_markdown = [page["text"] for page in pages]
        finally:
            document.close()
    else:
        plumber_pages, plumber_tables, plumber_notes = _pdf_text_with_pdfplumber(path) if extract_tables else ([], [], [])
        notes.extend(plumber_notes)
        if not plumber_pages:
            raise RuntimeError(
                "PDF extraction requires pymupdf4llm, pymupdf/fitz or pdfplumber; "
                "none is importable on this host"
            )
        pages = [
            {
                "page": item["page"],
                "text": item["text"],
                "characters": item["characters"],
                "words": len(str(item["text"]).split()),
                "images": 0,
                "image_area_ratio": 0.0,
                "scanned": item["characters"] < 40,
                "width": 0.0,
                "height": 0.0,
            }
            for item in plumber_pages
        ]
        page_markdown = [item["text"] for item in plumber_pages]
        tables = plumber_tables

    for page, text in zip(pages, page_markdown):
        page["markdown"] = text
    if extract_tables and _optional("pdfplumber") is not None and backend is not None:
        _plumber_pages, tables, table_notes = _pdf_text_with_pdfplumber(path)
        notes.extend(table_notes)

    chunks: list[str] = []
    for index, text in enumerate(page_markdown, 1):
        chunks.append("<!-- PDF page %d -->\n\n%s" % (index, str(text).strip()))
    markdown = "\n\n".join(chunk for chunk in chunks if chunk).strip() + "\n"
    counts = {
        "characters": len(markdown),
        "words": len(markdown.split()),
        "pages": len(pages),
        "tables": len(tables),
        "figures": sum(1 for page in pages if page.get("images")),
        "low_text_pages": sum(1 for page in pages if page.get("characters", 0) < 40),
    }
    document = {
        "schema_version": SCHEMA_VERSION,
        "source": {
            "kind": "pdf",
            "path": str(path.resolve()),
            "name": path.name,
            "sha256": sha256_bytes(raw),
            "bytes": len(raw),
            "suffix": ".pdf",
        },
        "metadata": {"title": path.stem, "page_count": len(pages)},
        "markdown": markdown,
        "blocks": [],
        "pages": pages,
        "tables": tables,
        "figures": [],
        "references": [],
        "counts": counts,
        "notes": notes,
        "conversion": {
            "kind": "pdf",
            "table_aware": False,
            "pdf_backend": "pymupdf" if backend is not None else "pdfplumber",
            "has_text_layer": any(page.get("characters", 0) >= 40 for page in pages),
        },
    }
    flags = detect_risk_flags(document)
    document["risk_flags"] = flags
    render_pages: list[int] = []
    if vision_mode == "always":
        render_pages = [page["page"] for page in pages]
    elif vision_mode == "risk_flag":
        render_pages = [int(number) for number in flags["vision_pages"]]
    rendered: list[dict[str, Any]] = []
    if render_pages:
        target_dir = Path(render_dir) if render_dir else path.parent / "vision"
        rendered, render_notes = _render_pages(path, render_pages, target_dir, int(dpi), path.stem)
        notes.extend(render_notes)
    document["vision"] = {
        "mode": vision_mode,
        "dpi": int(dpi),
        "requested_pages": render_pages,
        "images": rendered,
    }
    return document


# ---------------------------------------------------------------------------
# Office / delimited supplements
# ---------------------------------------------------------------------------


def _cell_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def parse_spreadsheet(path: str | os.PathLike[str], *, max_rows: int = 5000, max_columns: int = 200) -> dict[str, Any]:
    """Convert every worksheet into a Markdown table using openpyxl."""
    module = _optional("openpyxl")
    if module is None:
        raise RuntimeError("spreadsheet parsing requires openpyxl (pipeline dependency group)")
    source_path = Path(path)
    workbook = module.load_workbook(str(source_path), read_only=True, data_only=True)
    tables: list[dict[str, Any]] = []
    notes: list[str] = []
    try:
        for sheet in workbook.worksheets:
            rows: list[list[str]] = []
            truncated = False
            columns_truncated = False
            for row_index, row in enumerate(sheet.iter_rows(values_only=True), 1):
                if row_index > max_rows:
                    truncated = True
                    break
                if len(row) > max_columns:
                    columns_truncated = True
                values = [_cell_text(value) for value in row[:max_columns]]
                while values and values[-1] == "":
                    values.pop()
                if any(values):
                    rows.append(values)
            if columns_truncated:
                notes.append("sheet %r columns truncated at %d" % (sheet.title, max_columns))
            if truncated:
                notes.append("sheet %r rows truncated at %d" % (sheet.title, max_rows))
            if not rows:
                tables.append(
                    {
                        "label": sheet.title, "caption": "worksheet %r (empty)" % sheet.title,
                        "headers": [], "rows": [], "row_count": 0, "column_count": 0,
                        "footnotes": [], "markdown": "", "warnings": ["worksheet is empty"],
                    }
                )
                continue
            tables.append(
                {
                    "label": sheet.title,
                    "caption": "worksheet %r" % sheet.title,
                    "headers": rows[0],
                    "rows": rows[1:],
                    "row_count": len(rows) - 1,
                    "column_count": max(len(row) for row in rows),
                    "footnotes": [],
                    "markdown": rows_to_markdown(rows[0], rows[1:]),
                    "warnings": [],
                }
            )
    finally:
        workbook.close()
    parts = ["# " + source_path.stem]
    for table in tables:
        parts.append("## " + _md_inline(table["label"] or "Sheet"))
        if table["markdown"]:
            parts.append(table["markdown"])
        else:
            parts.append("*Empty worksheet.*")
    markdown = "\n\n".join(parts).strip() + "\n"
    return _office_document(source_path, "xlsx", markdown, tables, [], notes)


def parse_docx(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Convert a Word document into Markdown, preserving paragraph/table order."""
    module = _optional("docx")
    if module is None:
        raise RuntimeError("docx parsing requires python-docx (pipeline dependency group)")
    try:
        paragraph_module = importlib.import_module("docx.text.paragraph")
        table_module = importlib.import_module("docx.table")
    except Exception as error:  # pragma: no cover - broken python-docx install
        raise RuntimeError("python-docx is installed but its text/table modules are unavailable") from error
    source_path = Path(path)
    document = module.Document(str(source_path))
    tables: list[dict[str, Any]] = []
    parts: list[str] = ["# " + source_path.stem]
    body = document.element.body
    for child in list(body):
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = paragraph_module.Paragraph(child, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style = (getattr(paragraph.style, "name", "") or "").lower()
            if style.startswith("heading"):
                level = 2
                match = re.search(r"(\d)", style)
                if match:
                    level = min(6, max(2, int(match.group(1)) + 1))
                parts.append("#" * level + " " + _md_inline(text))
            elif style.startswith("title"):
                parts.append("# " + _md_inline(text))
            else:
                parts.append(_md_inline(text))
        elif tag == "tbl":
            table = table_module.Table(child, document)
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            rows = [row for row in rows if any(cell.strip() for cell in row)]
            if not rows:
                continue
            tables.append(
                {
                    "label": "",
                    "caption": "docx table %d" % (len(tables) + 1),
                    "headers": rows[0],
                    "rows": rows[1:],
                    "row_count": len(rows) - 1,
                    "column_count": max(len(row) for row in rows),
                    "footnotes": [],
                    "markdown": rows_to_markdown(rows[0], rows[1:]),
                    "warnings": ["merged docx cells repeat their text; verify against the source"],
                }
            )
            parts.append(tables[-1]["markdown"])
    markdown = "\n\n".join(parts).strip() + "\n"
    return _office_document(source_path, "docx", markdown, tables, [], [])


def parse_delimited(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Convert a CSV/TSV supplement into a Markdown table with the stdlib."""
    source_path = Path(path)
    text = source_path.read_text(encoding="utf-8-sig")
    delimiter = "\t" if source_path.suffix.lower() == ".tsv" else ","
    rows = [list(row) for row in csv.reader(text.splitlines(), delimiter=delimiter)]
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    notes: list[str] = []
    if not rows:
        tables: list[dict[str, Any]] = []
        notes.append("delimited file is empty")
    else:
        tables = [
            {
                "label": source_path.stem,
                "caption": "csv table %r" % source_path.name,
                "headers": rows[0],
                "rows": rows[1:],
                "row_count": len(rows) - 1,
                "column_count": max(len(row) for row in rows),
                "footnotes": [],
                "markdown": rows_to_markdown(rows[0], rows[1:]),
                "warnings": [],
            }
        ]
    parts = ["# " + source_path.stem]
    parts.extend(table["markdown"] for table in tables if table["markdown"])
    markdown = "\n\n".join(parts).strip() + "\n"
    return _office_document(source_path, "csv", markdown, tables, [], notes)


def _office_document(
    source_path: Path,
    kind: str,
    markdown: str,
    tables: list[dict[str, Any]],
    figures: list[dict[str, Any]],
    notes: list[str],
) -> dict[str, Any]:
    raw = source_path.read_bytes()
    counts = {
        "characters": len(markdown),
        "words": len(markdown.split()),
        "paragraphs": markdown.count("\n\n"),
        "tables": len(tables),
        "figures": len(figures),
        "headings": sum(1 for line in markdown.splitlines() if line.startswith("#")),
    }
    document = {
        "schema_version": SCHEMA_VERSION,
        "source": {
            "kind": kind,
            "path": str(source_path.resolve()),
            "name": source_path.name,
            "sha256": sha256_bytes(raw),
            "bytes": len(raw),
            "suffix": source_path.suffix.lower(),
        },
        "metadata": {"title": source_path.stem},
        "markdown": markdown,
        "blocks": [],
        "pages": [],
        "tables": tables,
        "figures": figures,
        "references": [],
        "counts": counts,
        "notes": notes,
        "conversion": {"kind": kind, "table_aware": True, "pdf_backend": None,
                       "optional_modules": {}},
    }
    document["risk_flags"] = detect_risk_flags(document)
    return document


def parse_auto(
    path: str | os.PathLike[str],
    *,
    vision_mode: str = "never",
    render_dir: str | os.PathLike[str] | None = None,
    dpi: int = 150,
) -> dict[str, Any]:
    """Dispatch on the file suffix."""
    source_path = Path(path)
    suffix = source_path.suffix.lower()
    if suffix in {".xml", ".jats", ".nxml"}:
        return parse_jats(source_path)
    if suffix == ".pdf":
        return parse_pdf(source_path, vision_mode=vision_mode, render_dir=render_dir, dpi=dpi)
    if suffix in {".xlsx", ".xlsm"}:
        return parse_spreadsheet(source_path)
    if suffix == ".docx":
        return parse_docx(source_path)
    if suffix in {".csv", ".tsv"}:
        return parse_delimited(source_path)
    raise ValueError("unsupported supplement suffix: %s" % (suffix or "<none>"))


# ---------------------------------------------------------------------------
# Risk flags
# ---------------------------------------------------------------------------


def _snippet(text: str, start: int, end: int, width: int = 90) -> str:
    left = max(0, start - width)
    right = min(len(text), end + width)
    return re.sub(r"\s+", " ", text[left:right]).strip()


def _suspect_symbol_matches(text: str) -> dict[str, list[str]]:
    matches: dict[str, list[str]] = {}
    if not text:
        return matches
    ordered = sorted(SUSPECT_UNIT_TOKENS, key=len, reverse=True)
    for token in ordered:
        pattern = re.escape(token)
        for match in re.finditer(pattern, text):
            before = text[match.start() - 1] if match.start() > 0 else " "
            after = text[match.end()] if match.end() < len(text) else " "
            if before.isalnum() or after.isalnum() or after in {"/", "-"}:
                continue
            matches.setdefault(token, []).append(_snippet(text, match.start(), match.end()))
    return matches


def _last_content_line(text: str) -> str:
    for line in reversed((text or "").splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _first_content_line(text: str) -> str:
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def detect_risk_flags(
    document: Mapping[str, Any] | None = None,
    *,
    markdown: str | None = None,
    pages: Sequence[Mapping[str, Any]] | None = None,
    tables: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Detect conversion risks; pure stdlib, deterministic ordering."""
    document = document or {}
    page_list = list(pages if pages is not None else document.get("pages") or [])
    table_list = list(tables if tables is not None else document.get("tables") or [])
    text = markdown if markdown is not None else str(document.get("markdown") or "")
    flags: list[dict[str, Any]] = []

    low_text_pages = [
        int(page.get("page", index + 1))
        for index, page in enumerate(page_list)
        if int(page.get("characters", 0) or 0) < 40 and int(page.get("images", 0) or 0) > 0
    ]
    if low_text_pages and len(low_text_pages) == len(page_list) and page_list:
        flags.append(
            {
                "code": "no_usable_text_layer",
                "severity": "high",
                "pages": low_text_pages,
                "message": "No page has a usable text layer; the PDF appears to be scanned. "
                           "Run OCR or review page images before extraction.",
            }
        )
    elif low_text_pages:
        flags.append(
            {
                "code": "scanned_or_low_text_page",
                "severity": "high",
                "pages": low_text_pages,
                "message": "Pages with little or no extractable text and embedded images may be "
                           "scanned; verify tables and values against page images.",
            }
        )

    image_heavy_pages = [
        int(page.get("page", index + 1))
        for index, page in enumerate(page_list)
        if int(page.get("images", 0) or 0) >= 3
        or float(page.get("image_area_ratio", 0.0) or 0.0) >= 0.5
    ]
    if image_heavy_pages:
        flags.append(
            {
                "code": "image_heavy_page",
                "severity": "medium",
                "pages": image_heavy_pages,
                "message": "Image-heavy pages can hide figure-only data; inspect rendered pages "
                           "when a value or condition is missing.",
            }
        )

    dense: list[dict[str, Any]] = []
    for index, table in enumerate(table_list):
        columns = int(table.get("column_count", 0) or 0)
        rows = int(table.get("row_count", 0) or 0)
        if columns >= 10 or rows * columns >= 150:
            dense.append(
                {
                    "table": index,
                    "label": table.get("label") or "",
                    "caption": table.get("caption") or "",
                    "rows": rows,
                    "columns": columns,
                    "page": table.get("page"),
                }
            )
    if dense:
        flags.append(
            {
                "code": "dense_table",
                "severity": "medium",
                "tables": dense,
                "message": "Dense tables lose alignment when flattened; cross-check headers and "
                           "units against the page image or spreadsheet.",
            }
        )

    break_evidence: list[dict[str, Any]] = []
    for index, table in enumerate(table_list):
        caption = "%s %s" % (table.get("label") or "", table.get("caption") or "")
        if _CONTINUED_RE.search(caption):
            break_evidence.append(
                {"kind": "caption", "table": index, "caption": caption.strip() or "continued table"}
            )
    for index in range(len(page_list) - 1):
        current = _last_content_line(str(page_list[index].get("markdown") or page_list[index].get("text") or ""))
        following = _first_content_line(str(page_list[index + 1].get("markdown") or page_list[index + 1].get("text") or ""))
        if current.startswith("|") and following.startswith("|"):
            break_evidence.append(
                {
                    "kind": "page_boundary",
                    "page": int(page_list[index].get("page", index + 1)),
                    "next_page": int(page_list[index + 1].get("page", index + 2)),
                    "message": "table rows continue across a PDF page boundary",
                }
            )
    if break_evidence:
        flags.append(
            {
                "code": "multi_page_table_break",
                "severity": "medium",
                "evidence": break_evidence,
                "message": "A table appears to continue across pages; verify that no rows or "
                           "units were dropped at the break.",
            }
        )

    suspects = _suspect_symbol_matches(text)
    if suspects:
        total = sum(len(values) for values in suspects.values())
        flags.append(
            {
                "code": "suspected_missing_greek_unit_symbol",
                "severity": "medium",
                "symbols": {token: len(values) for token, values in sorted(suspects.items())},
                "count": total,
                "evidence": [
                    {"symbol": token, "snippet": snippet}
                    for token, values in sorted(suspects.items())
                    for snippet in values[:3]
                ],
                "message": "ASCII spellings such as uM, ug/mL, degC or +/- were found; the source "
                           "may have lost Greek or special symbols. Confirm units against the paper.",
            }
        )

    replacement_count = text.count("\ufffd")
    if replacement_count:
        flags.append(
            {
                "code": "unicode_replacement_character",
                "severity": "low",
                "count": replacement_count,
                "message": "U+FFFD replacement characters indicate undecodable glyphs; verify "
                           "affected text against the source PDF.",
            }
        )

    flags.sort(key=lambda item: item["code"])
    vision_pages: list[int] = []
    for flag in flags:
        if flag["code"] in VISUAL_FLAGS:
            for number in flag.get("pages") or []:
                if int(number) not in vision_pages:
                    vision_pages.append(int(number))
            if flag["code"] == "dense_table":
                for table in flag.get("tables") or []:
                    if isinstance(table.get("page"), int) and table["page"] not in vision_pages:
                        vision_pages.append(table["page"])
            if flag["code"] == "multi_page_table_break":
                for item in flag.get("evidence") or []:
                    for key in ("page", "next_page"):
                        value = item.get(key)
                        if isinstance(value, int) and value not in vision_pages:
                            vision_pages.append(value)
    vision_pages.sort()
    by_severity: dict[str, int] = {}
    for flag in flags:
        by_severity[flag["severity"]] = by_severity.get(flag["severity"], 0) + 1
    source = document.get("source") or {}
    return {
        "schema_version": SCHEMA_VERSION,
        "detector": RISK_DETECTOR_VERSION,
        "source": {"kind": source.get("kind"), "sha256": source.get("sha256")},
        "flags": flags,
        "flag_codes": [flag["code"] for flag in flags],
        "counts": {
            "flags": len(flags),
            "by_severity": dict(sorted(by_severity.items())),
            "pages": len(page_list),
            "tables": len(table_list),
        },
        "requires_vision": bool(vision_pages),
        "vision_pages": vision_pages,
    }


# ---------------------------------------------------------------------------
# Output writing / CLI
# ---------------------------------------------------------------------------


def write_outputs(
    document: Mapping[str, Any],
    output_dir: str | os.PathLike[str],
    *,
    write_pages: bool = True,
) -> dict[str, Any]:
    """Write ``paper.md``, ``document.json``, ``risk_flags.json`` and page JSON."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    paper = target / "paper.md"
    paper.write_text(str(document.get("markdown") or ""), encoding="utf-8", newline="\n")
    (target / "document.json").write_text(
        json.dumps(document, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    flags = document.get("risk_flags") or detect_risk_flags(document)
    write_json(target / "risk_flags.json", flags)
    written = {"paper_markdown": str(paper), "document": str(target / "document.json"),
               "risk_flags": str(target / "risk_flags.json"), "pages": []}
    if write_pages and document.get("pages"):
        pages_dir = target / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        for index, page in enumerate(document["pages"], 1):
            path = pages_dir / ("page-%04d.json" % int(page.get("page", index)))
            write_json(path, page)
            written["pages"].append(str(path))
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("jats", "parse a JATS XML article (pure stdlib)"),
        ("pdf", "parse a PDF (pymupdf4llm / pymupdf / pdfplumber)"),
        ("office", "parse an xlsx/docx/csv supplement"),
        ("auto", "dispatch on the input suffix"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--input", required=True)
        command.add_argument("--output-dir", required=True)
        if name in {"pdf", "auto"}:
            command.add_argument("--vision-mode", choices=VISION_MODES, default="never")
            command.add_argument("--vision-dir")
            command.add_argument("--dpi", type=int, default=150)
    risk = sub.add_parser("risk", help="detect risk flags in an existing Markdown/JSON document")
    risk.add_argument("--markdown", required=True)
    risk.add_argument("--document")
    risk.add_argument("--output-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "risk":
            text = read_text(args.markdown)
            document = json.loads(read_text(args.document)) if args.document else {"markdown": text}
            document.setdefault("markdown", text)
            flags = detect_risk_flags(document, markdown=text)
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
            write_json(Path(args.output_dir) / "risk_flags.json", flags)
            print(json.dumps({"flags": len(flags["flags"]), "codes": flags["flag_codes"],
                              "vision_pages": flags["vision_pages"]}, sort_keys=True))
            return 0
        if args.command == "jats":
            document = parse_jats(args.input)
        elif args.command == "pdf":
            document = parse_pdf(
                args.input, vision_mode=args.vision_mode, render_dir=args.vision_dir, dpi=args.dpi
            )
        elif args.command == "office":
            document = parse_auto(args.input)
        else:
            document = parse_auto(
                args.input, vision_mode=args.vision_mode, render_dir=args.vision_dir, dpi=args.dpi
            )
        written = write_outputs(document, args.output_dir)
        print(
            json.dumps(
                {
                    "kind": document["source"]["kind"],
                    "markdown_chars": len(document["markdown"]),
                    "tables": len(document["tables"]),
                    "flags": document["risk_flags"]["flag_codes"],
                    "outputs": written,
                },
                sort_keys=True,
            )
        )
        return 0
    except (ValueError, OSError, RuntimeError, ET.ParseError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
