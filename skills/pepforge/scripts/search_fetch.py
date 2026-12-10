#!/usr/bin/env python3
"""Deterministic literature retrieval for PepForge.

Sources
-------
* **Europe PMC** search uses a ``cursorMark`` cursor loop.  A saved snapshot
  locks the query, the source, the candidate limit and the pagination trace, so
  a re-run never silently changes the candidate set.
* **NCBI E-utilities** (esearch/esummary) provide a second metadata index, and
  the PMC BioC JSON REST service provides machine-readable full text.
* **OpenAlex** and **Crossref** provide DOI metadata and open-access PDF links.

Every HTTP call uses a timeout of at least 45 seconds and retries with
``tenacity`` when installed, otherwise with an equivalent graceful backoff loop.
Responses are cached content-addressed under ``<cache>/papers/<sha256>`` with an
index that records the request key, URL, content type and digest, so a repeated
request is byte-identical and offline.

Identity locks
--------------
``search`` verifies the snapshot query/source/limit before reuse and ``fetch``
raises :class:`IdentityMismatch` when the resolved record does not carry the
requested PMID/DOI/PMCID, including the identifier embedded in downloaded
full-text XML or BioC JSON.

Paths come from CLI flags or ``PEPFORGE_CACHE_DIR``; no host absolute paths are
embedded and ``runner/`` is never imported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

try:  # optional HTTP client, first choice
    import requests as _requests
except Exception:  # pragma: no cover - depends on the host image
    _requests = None

try:  # optional HTTP client, second choice
    import httpx as _httpx
except Exception:  # pragma: no cover
    _httpx = None

try:  # optional retry backend
    from tenacity import retry as _retry_decorator
    from tenacity import retry_if_exception as _retry_if_exception
    from tenacity import stop_after_attempt as _stop_after_attempt
    from tenacity import wait_exponential as _wait_exponential
except Exception:  # pragma: no cover - bare host Python
    _retry_decorator = None
    _retry_if_exception = None
    _stop_after_attempt = None
    _wait_exponential = None

SCHEMA_VERSION = 1
DEFAULT_TIMEOUT = 45.0
MIN_TIMEOUT = 45.0
DEFAULT_PAGE_SIZE = 100
DEFAULT_MAX_PAGES = 50

EUROPEPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EUROPEPMC_FULLTEXT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
NCBI_EUTILS_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
NCBI_BIOC_URL = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{pmcid}/unicode"
OPENALEX_WORK_URL = "https://api.openalex.org/works/{identifier}"
CROSSREF_WORK_URL = "https://api.crossref.org/works/{doi}"

SOURCE_ALIASES = {
    "europepmc": "europepmc",
    "europe-pmc": "europepmc",
    "epmc": "europepmc",
    "ncbi": "ncbi",
    "pubmed": "ncbi",
    "openalex": "openalex",
    "crossref": "crossref",
}
SEARCH_SOURCES = ("europepmc", "ncbi", "openalex", "crossref")
RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
_TAG_RE = re.compile(r"<[^>]{1,300}>")


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


class FetchError(RuntimeError):
    """An HTTP or parsing failure with retry metadata."""

    def __init__(self, message: str, *, url: str | None = None, status: int | None = None,
                 retryable: bool = False) -> None:
        super().__init__(message)
        self.url = url
        self.status = status
        self.retryable = retryable


class IdentityMismatch(FetchError):
    """The fetched record or full text does not match the requested identity."""


class SnapshotLockError(ValueError):
    """A saved search snapshot cannot be reused for the requested query."""


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def write_json(path: str | os.PathLike[str], value: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, target)
    return target


def read_json(path: str | os.PathLike[str]) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def normalize_doi(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    text = re.sub(r"(?i)^(?:https?://)?(?:dx\.)?doi\.org/", "", text)
    text = re.sub(r"(?i)^doi:\s*", "", text)
    text = text.strip().strip(".,;").lower()
    return text or None


def normalize_pmid(value: Any) -> str | None:
    if value in (None, ""):
        return None
    text = re.sub(r"(?i)^pmid:\s*", "", str(value).strip())
    match = re.fullmatch(r"(\d{1,12})", text)
    return match.group(1) if match else None


def normalize_pmcid(value: Any) -> str | None:
    if value in (None, ""):
        return None
    text = str(value).strip().upper()
    if not text.startswith("PMC"):
        text = "PMC" + text
    return text if re.fullmatch(r"PMC\d+", text) else None


def clean_text(value: Any) -> str | None:
    if value is None:
        return None
    text = _TAG_RE.sub(" ", str(value))
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def requested_identity(pmid: Any = None, doi: Any = None, pmcid: Any = None) -> dict[str, str | None]:
    return {
        "pmid": normalize_pmid(pmid),
        "doi": normalize_doi(doi),
        "pmcid": normalize_pmcid(pmcid),
    }


# ---------------------------------------------------------------------------
# Content-addressed cache
# ---------------------------------------------------------------------------


def request_cache_key(
    url: str,
    params: Mapping[str, Any] | None = None,
    accept: str | None = None,
) -> str:
    """Stable cache key over URL, sorted query parameters and accepted media type."""
    query = ""
    if params:
        query = "?" + urllib.parse.urlencode(sorted((str(key), str(value)) for key, value in params.items()))
    media = ("|" + str(accept)) if accept else ""
    return sha256_bytes((url + query + media).encode("utf-8"))


class CacheStore:
    """Content-addressed response cache at ``<root>/papers/<sha256>``."""

    INDEX_SCHEMA = 1

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root).expanduser()
        self.papers = self.root / "papers"
        self.index_path = self.root / "index.json"
        self._entries: dict[str, dict[str, Any]] | None = None
        self.hits = 0
        self.misses = 0

    # -- index -----------------------------------------------------------
    def _load(self) -> dict[str, dict[str, Any]]:
        if self._entries is None:
            entries: dict[str, dict[str, Any]] = {}
            if self.index_path.is_file():
                try:
                    payload = read_json(self.index_path)
                except (ValueError, OSError):
                    payload = {}
                raw = payload.get("entries") if isinstance(payload, Mapping) else None
                if isinstance(raw, Mapping):
                    for key, value in raw.items():
                        if isinstance(value, Mapping):
                            entries[str(key)] = dict(value)
            self._entries = entries
        return self._entries

    def _save(self) -> None:
        entries = dict(sorted(self._load().items()))
        write_json(
            self.index_path,
            {"schema_version": self.INDEX_SCHEMA, "entries": entries},
        )

    # -- payload ---------------------------------------------------------
    def payload_path(self, digest: str) -> Path:
        return self.papers / digest

    def entry(self, key: str) -> dict[str, Any] | None:
        """Return the index entry for a request key, if any."""
        value = self._load().get(key)
        return dict(value) if isinstance(value, Mapping) else None

    def get(self, key: str) -> bytes | None:
        entry = self._load().get(key)
        if not isinstance(entry, Mapping):
            self.misses += 1
            return None
        digest = str(entry.get("sha256") or "")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            self._load().pop(key, None)
            self._save()
            self.misses += 1
            return None
        path = self.payload_path(digest)
        if not path.is_file():
            self._load().pop(key, None)
            self._save()
            self.misses += 1
            return None
        data = path.read_bytes()
        if sha256_bytes(data) != digest:
            self._load().pop(key, None)
            self._save()
            self.misses += 1
            return None
        self.hits += 1
        return data

    def put(
        self,
        key: str,
        *,
        url: str,
        data: bytes,
        content_type: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        digest = sha256_bytes(data)
        self.papers.mkdir(parents=True, exist_ok=True)
        path = self.payload_path(digest)
        if not path.is_file():
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_bytes(data)
            os.replace(temporary, path)
        entry = {
            "sha256": digest,
            "url": url,
            "bytes": len(data),
            "content_type": content_type,
            "stored_at": utc_now(),
        }
        if extra:
            entry.update({str(k): v for k, v in extra.items()})
        self._load()[key] = entry
        self._save()
        return entry

    def summary(self) -> dict[str, Any]:
        entries = self._load()
        payloads = 0
        total_bytes = 0
        if self.papers.is_dir():
            for path in self.papers.iterdir():
                if path.is_file() and re.fullmatch(r"[0-9a-f]{64}", path.name):
                    payloads += 1
                    total_bytes += path.stat().st_size
        return {
            "root": str(self.root),
            "request_keys": len(entries),
            "payloads": payloads,
            "bytes": total_bytes,
            "hits": self.hits,
            "misses": self.misses,
        }


# ---------------------------------------------------------------------------
# HTTP fetcher
# ---------------------------------------------------------------------------


class Fetcher:
    """HTTP client with >=45s timeouts, retries, caching and identifier headers."""

    def __init__(
        self,
        cache_dir: str | os.PathLike[str] | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = 3,
        user_agent: str | None = None,
        email: str | None = None,
        api_key: str | None = None,
        cache: CacheStore | None = None,
    ) -> None:
        self.timeout = max(MIN_TIMEOUT, float(timeout or DEFAULT_TIMEOUT))
        self.max_retries = max(1, int(max_retries))
        self.email = email or os.environ.get("NCBI_EMAIL") or os.environ.get("UNPAYWALL_EMAIL")
        self.api_key = api_key or os.environ.get("NCBI_API_KEY")
        contact = self.email or "unspecified"
        self.user_agent = (
            user_agent
            or os.environ.get("PEPFORGE_USER_AGENT")
            or "PepForge/0.1 (peptide literature curation; mailto:%s)" % contact
        )
        if cache is not None:
            self.cache = cache
        elif cache_dir:
            self.cache = CacheStore(cache_dir)
        else:
            configured = os.environ.get("PEPFORGE_CACHE_DIR")
            self.cache = CacheStore(configured) if configured else None
        self.session = None
        if _requests is not None:
            self.session = _requests.Session()
            self.session.headers.update({"User-Agent": self.user_agent})

    # -- retries ---------------------------------------------------------
    def _run(self, operation: Callable[[], Any]) -> Any:
        if _retry_decorator is not None:
            decorated = _retry_decorator(
                reraise=True,
                stop=_stop_after_attempt(self.max_retries),
                wait=_wait_exponential(multiplier=1, min=1, max=8),
                retry=_retry_if_exception(
                    lambda error: isinstance(error, FetchError) and error.retryable
                ),
            )(operation)
            return decorated()
        last_error: FetchError | None = None
        for attempt in range(self.max_retries):
            try:
                return operation()
            except FetchError as error:
                if not error.retryable or attempt == self.max_retries - 1:
                    raise
                last_error = error
                time.sleep(min(8.0, 1.0 * (2 ** attempt)))
        if last_error is not None:  # pragma: no cover - defensive
            raise last_error
        raise FetchError("request failed without an error", retryable=False)

    # -- transport -------------------------------------------------------
    def _http_get(
        self,
        url: str,
        params: Mapping[str, Any] | None,
        headers: Mapping[str, str] | None,
    ) -> tuple[bytes, str | None]:
        request_headers = {"User-Agent": self.user_agent, "Accept": "*/*"}
        if headers:
            request_headers.update(headers)
        if _requests is not None:
            response = self.session.get(
                url, params=dict(params or {}), headers=request_headers, timeout=self.timeout
            )
            if response.status_code >= 400:
                raise FetchError(
                    "HTTP %s for %s" % (response.status_code, url),
                    url=str(response.url), status=response.status_code,
                    retryable=response.status_code in RETRYABLE_STATUSES,
                )
            return response.content, response.headers.get("Content-Type")
        if _httpx is not None:
            response = _httpx.get(
                url, params=dict(params or {}), headers=request_headers, timeout=self.timeout
            )
            if response.status_code >= 400:
                raise FetchError(
                    "HTTP %s for %s" % (response.status_code, url),
                    url=str(response.url), status=response.status_code,
                    retryable=response.status_code in RETRYABLE_STATUSES,
                )
            return response.content, response.headers.get("Content-Type")
        full_url = url
        if params:
            separator = "&" if "?" in url else "?"
            full_url = url + separator + urllib.parse.urlencode(dict(params))
        request = urllib.request.Request(full_url, headers=request_headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.read(), response.headers.get("Content-Type")
        except urllib.error.HTTPError as error:
            raise FetchError(
                "HTTP %s for %s" % (error.code, url), url=url, status=error.code,
                retryable=error.code in RETRYABLE_STATUSES,
            ) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise FetchError("network failure for %s: %s" % (url, error), url=url, retryable=True) from error

    # -- public API ------------------------------------------------------
    def request(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        accept: str = "application/json",
        use_cache: bool = True,
    ) -> dict[str, Any]:
        merged_headers = {"Accept": accept}
        if headers:
            merged_headers.update(headers)
        key = request_cache_key(url, params, accept)
        if use_cache and self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                entry = self.cache.entry(key) or {}
                return {
                    "data": cached, "url": url, "sha256": sha256_bytes(cached),
                    "content_type": entry.get("content_type"), "cache_hit": True,
                }
        data, content_type = self._run(lambda: self._http_get(url, params, merged_headers))
        if self.cache is not None:
            self.cache.put(key, url=url, data=data, content_type=content_type)
        return {
            "data": data, "url": url, "sha256": sha256_bytes(data),
            "content_type": content_type, "cache_hit": False,
        }

    def fetch_json(self, url: str, *, params: Mapping[str, Any] | None = None,
                   use_cache: bool = True) -> Any:
        response = self.request(url, params=params, accept="application/json", use_cache=use_cache)
        try:
            return json.loads(response["data"].decode("utf-8-sig"))
        except (UnicodeDecodeError, ValueError) as error:
            raise FetchError("response is not valid JSON: %s" % url, url=url) from error

    def fetch_bytes(self, url: str, *, params: Mapping[str, Any] | None = None,
                    accept: str = "*/*", use_cache: bool = True) -> dict[str, Any]:
        return self.request(url, params=params, accept=accept, use_cache=use_cache)


# ---------------------------------------------------------------------------
# Source adapters
# ---------------------------------------------------------------------------


def europepmc_row_to_record(row: Mapping[str, Any]) -> dict[str, Any]:
    """Map one Europe PMC ``resultType=core`` row into the PepForge record shape."""
    source = str(row.get("source") or "")
    pmid = normalize_pmid(row.get("pmid"))
    if not pmid and source.upper() in {"MED", "PUBMED"}:
        pmid = normalize_pmid(row.get("id"))
    pmcid = normalize_pmcid(row.get("pmcid"))
    if not pmcid:
        full_text_ids = row.get("fullTextIdList") or {}
        identifiers = full_text_ids.get("fullTextId") if isinstance(full_text_ids, Mapping) else None
        if isinstance(identifiers, list):
            for identifier in identifiers:
                pmcid = normalize_pmcid(identifier)
                if pmcid:
                    break
        elif identifiers:
            pmcid = normalize_pmcid(identifiers)
    journal_info = row.get("journalInfo") if isinstance(row.get("journalInfo"), Mapping) else {}
    journal = journal_info.get("journal") if isinstance(journal_info.get("journal"), Mapping) else {}
    authors: list[str] = []
    author_list = row.get("authorList") if isinstance(row.get("authorList"), Mapping) else {}
    for author in author_list.get("author") or []:
        if not isinstance(author, Mapping):
            continue
        name = author.get("fullName") or " ".join(
            part for part in (author.get("firstName"), author.get("lastName")) if part
        )
        name = clean_text(name)
        if name:
            authors.append(name)
    year = row.get("pubYear")
    record = {
        "pmid": pmid,
        "doi": normalize_doi(row.get("doi")),
        "pmcid": pmcid,
        "title": clean_text(row.get("title")) or "",
        "journal": clean_text(journal.get("title")) or clean_text(row.get("journalTitle")),
        "year": int(year) if str(year or "").isdigit() else None,
        "authors": authors,
        "abstract": clean_text(row.get("abstractText")),
        "is_open_access": str(row.get("isOpenAccess") or "").upper() == "Y",
        "license": row.get("license"),
        "source": "europepmc",
        "source_id": str(row.get("id") or ""),
        "landing_url": (
            "https://europepmc.org/article/%s/%s" % (source or "MED", row.get("id"))
            if row.get("id") else None
        ),
        "fulltext": {
            "available": bool(pmcid),
            "kind": "jats" if pmcid else None,
            "url": EUROPEPMC_FULLTEXT_URL.format(pmcid=pmcid) if pmcid else None,
        },
    }
    return record


def _dedupe_key(record: Mapping[str, Any]) -> str:
    pmid = record.get("pmid")
    doi = record.get("doi")
    if pmid:
        return "pmid:%s" % pmid
    if doi:
        return "doi:%s" % doi
    return "title:%s" % (clean_text(record.get("title")) or "").casefold()


def _append_unique(papers: list[dict[str, Any]], seen: set[str], record: Mapping[str, Any]) -> None:
    key = _dedupe_key(record)
    if key in seen:
        return
    seen.add(key)
    papers.append(dict(record))


def search_europepmc(
    fetcher: Fetcher,
    query: str,
    *,
    candidate_limit: int | None,
    page_size: int,
    max_pages: int,
) -> dict[str, Any]:
    papers: list[dict[str, Any]] = []
    seen: set[str] = set()
    cursor = "*"
    cursor_trace: list[str] = []
    page_sizes: list[int] = []
    search_query = "SRC:MED AND (%s)" % query
    truncated = False
    next_cursor: str | None = None
    while True:
        payload = fetcher.fetch_json(
            EUROPEPMC_SEARCH_URL,
            params={
                "query": search_query,
                "format": "json",
                "resultType": "core",
                "pageSize": int(page_size),
                "cursorMark": cursor,
            },
        )
        if not isinstance(payload, Mapping):
            raise FetchError("Europe PMC returned a non-object search page")
        result_list = payload.get("resultList") if isinstance(payload.get("resultList"), Mapping) else {}
        rows = result_list.get("result") or []
        page_sizes.append(len(rows))
        if cursor_trace:
            cursor_trace.append(cursor)
        for row in rows:
            if isinstance(row, Mapping):
                _append_unique(papers, seen, europepmc_row_to_record(row))
        next_cursor = payload.get("nextCursorMark")
        if (
            not rows
            or not next_cursor
            or next_cursor == cursor
            or len(cursor_trace) + 1 >= max_pages
            or (candidate_limit is not None and len(papers) >= candidate_limit)
        ):
            truncated = bool(next_cursor and next_cursor != cursor and candidate_limit is not None
                             and len(papers) >= candidate_limit)
            break
        cursor = str(next_cursor)
    if candidate_limit is not None:
        papers = papers[:candidate_limit]
    return {
        "papers": papers,
        "pagination": {
            "strategy": "cursorMark",
            "page_size": int(page_size),
            "pages": len(page_sizes),
            "rows_per_page": page_sizes,
            "cursor_marks": cursor_trace,
            "next_cursor_mark": next_cursor,
            "truncated": truncated,
            "search_query": search_query,
        },
    }


def _ncbi_common(fetcher: Fetcher) -> dict[str, str]:
    params = {"tool": "pepforge"}
    if fetcher.email:
        params["email"] = fetcher.email
    if fetcher.api_key:
        params["api_key"] = fetcher.api_key
    return params


def search_ncbi(
    fetcher: Fetcher,
    query: str,
    *,
    candidate_limit: int | None,
    page_size: int,
    max_pages: int,
) -> dict[str, Any]:
    papers: list[dict[str, Any]] = []
    seen: set[str] = set()
    retstart = 0
    pages = 0
    total_count = None
    while pages < max_pages:
        params = {
            "db": "pubmed", "term": query, "retmode": "json",
            "retmax": int(page_size), "retstart": retstart,
        }
        params.update(_ncbi_common(fetcher))
        search_payload = fetcher.fetch_json(NCBI_EUTILS_URL + "/esearch.fcgi", params=params)
        result = search_payload.get("esearchresult") if isinstance(search_payload, Mapping) else {}
        identifiers = [str(value) for value in (result.get("idlist") or []) if str(value).isdigit()]
        total_count = int(result.get("count") or 0)
        pages += 1
        if not identifiers:
            break
        summary_params = {"db": "pubmed", "id": ",".join(identifiers), "retmode": "json"}
        summary_params.update(_ncbi_common(fetcher))
        summary_payload = fetcher.fetch_json(NCBI_EUTILS_URL + "/esummary.fcgi", params=summary_params)
        summary = summary_payload.get("result") if isinstance(summary_payload, Mapping) else {}
        for identifier in identifiers:
            item = summary.get(identifier) if isinstance(summary, Mapping) else None
            if not isinstance(item, Mapping):
                continue
            doi = None
            for article_id in item.get("articleids") or []:
                if isinstance(article_id, Mapping) and str(article_id.get("idtype")) == "doi":
                    doi = normalize_doi(article_id.get("value"))
                    break
            authors = [
                (author.get("name") or "").strip()
                for author in item.get("authors") or []
                if isinstance(author, Mapping) and author.get("name")
            ]
            record = {
                "pmid": normalize_pmid(identifier),
                "doi": doi,
                "pmcid": None,
                "title": clean_text(item.get("title")) or "",
                "journal": clean_text(item.get("fulljournalname")) or clean_text(item.get("source")),
                "year": int(str(item.get("pubdate") or "")[:4]) if str(item.get("pubdate") or "")[:4].isdigit() else None,
                "authors": authors,
                "abstract": None,
                "is_open_access": False,
                "license": None,
                "source": "ncbi",
                "source_id": identifier,
                "landing_url": "https://pubmed.ncbi.nlm.nih.gov/%s/" % identifier,
                "fulltext": {"available": False, "kind": None, "url": None},
            }
            _append_unique(papers, seen, record)
            if candidate_limit is not None and len(papers) >= candidate_limit:
                break
        retstart += len(identifiers)
        if (candidate_limit is not None and len(papers) >= candidate_limit) or retstart >= total_count:
            break
    if candidate_limit is not None:
        papers = papers[:candidate_limit]
    return {
        "papers": papers,
        "pagination": {
            "strategy": "retstart",
            "page_size": int(page_size),
            "pages": pages,
            "total_count": total_count,
            "next_retstart": retstart,
            "truncated": bool(total_count and retstart < total_count and candidate_limit is not None
                              and len(papers) >= candidate_limit),
            "search_query": query,
        },
    }


def _openalex_record(work: Mapping[str, Any]) -> dict[str, Any]:
    identifiers = work.get("ids") if isinstance(work.get("ids"), Mapping) else {}
    pmid = normalize_pmid(identifiers.get("pmid"))
    doi = normalize_doi(identifiers.get("doi") or work.get("doi"))
    location = work.get("primary_location") if isinstance(work.get("primary_location"), Mapping) else {}
    source = location.get("source") if isinstance(location.get("source"), Mapping) else {}
    open_access = work.get("open_access") if isinstance(work.get("open_access"), Mapping) else {}
    best_location = work.get("best_oa_location") if isinstance(work.get("best_oa_location"), Mapping) else {}
    return {
        "pmid": pmid,
        "doi": doi,
        "pmcid": None,
        "title": clean_text(work.get("title")) or clean_text(work.get("display_name")) or "",
        "journal": clean_text(source.get("display_name")),
        "year": work.get("publication_year") if isinstance(work.get("publication_year"), int) else None,
        "authors": [],
        "abstract": None,
        "is_open_access": bool(open_access.get("is_oa")),
        "license": open_access.get("oa_status"),
        "source": "openalex",
        "source_id": str(work.get("id") or ""),
        "landing_url": _openalex_landing(work),
        "fulltext": {
            "available": bool(best_location.get("pdf_url") or open_access.get("oa_url")),
            "kind": "pdf" if best_location.get("pdf_url") else None,
            "url": best_location.get("pdf_url") or open_access.get("oa_url"),
        },
    }


def _openalex_landing(work: Mapping[str, Any]) -> str | None:
    value = work.get("id")
    if isinstance(value, str) and value.startswith("https://openalex.org/"):
        return value
    return None


def search_openalex(
    fetcher: Fetcher,
    query: str,
    *,
    candidate_limit: int | None,
    page_size: int,
    max_pages: int,
) -> dict[str, Any]:
    papers: list[dict[str, Any]] = []
    seen: set[str] = set()
    per_page = min(int(page_size), 200)
    pages = 0
    for page in range(1, max_pages + 1):
        params: dict[str, Any] = {"search": query, "per-page": per_page, "page": page}
        if fetcher.email:
            params["mailto"] = fetcher.email
        payload = fetcher.fetch_json(OPENALEX_WORK_URL.format(identifier=""), params=params)
        results = payload.get("results") if isinstance(payload, Mapping) else []
        pages += 1
        if not results:
            break
        for work in results:
            if isinstance(work, Mapping):
                _append_unique(papers, seen, _openalex_record(work))
        if candidate_limit is not None and len(papers) >= candidate_limit:
            break
        if len(results) < per_page:
            break
    if candidate_limit is not None:
        papers = papers[:candidate_limit]
    return {
        "papers": papers,
        "pagination": {"strategy": "page", "page_size": per_page, "pages": pages,
                       "search_query": query, "truncated": False},
    }


def search_crossref(
    fetcher: Fetcher,
    query: str,
    *,
    candidate_limit: int | None,
    page_size: int,
    max_pages: int,
) -> dict[str, Any]:
    papers: list[dict[str, Any]] = []
    seen: set[str] = set()
    rows = min(int(page_size), 100)
    pages = 0
    for page in range(max_pages):
        params: dict[str, Any] = {"query": query, "rows": rows, "offset": page * rows}
        if fetcher.email:
            params["mailto"] = fetcher.email
        payload = fetcher.fetch_json(CROSSREF_WORK_URL.format(doi=""), params=params)
        message = payload.get("message") if isinstance(payload, Mapping) else {}
        items = message.get("items") if isinstance(message, Mapping) else []
        pages += 1
        if not items:
            break
        for item in items:
            if not isinstance(item, Mapping):
                continue
            title_values = item.get("title") or []
            title = clean_text(title_values[0]) if title_values else ""
            containers = item.get("container-title") or []
            issued = item.get("issued") if isinstance(item.get("issued"), Mapping) else {}
            date_parts = issued.get("date-parts") or [[]]
            year = date_parts[0][0] if date_parts and date_parts[0] else None
            record = {
                "pmid": None,
                "doi": normalize_doi(item.get("DOI")),
                "pmcid": None,
                "title": title or "",
                "journal": clean_text(containers[0]) if containers else None,
                "year": year if isinstance(year, int) else None,
                "authors": [],
                "abstract": clean_text(item.get("abstract")),
                "is_open_access": False,
                "license": None,
                "source": "crossref",
                "source_id": str(item.get("DOI") or ""),
                "landing_url": item.get("URL"),
                "fulltext": {"available": False, "kind": None, "url": None},
            }
            _append_unique(papers, seen, record)
        if candidate_limit is not None and len(papers) >= candidate_limit:
            break
        if len(items) < rows:
            break
    if candidate_limit is not None:
        papers = papers[:candidate_limit]
    return {
        "papers": papers,
        "pagination": {"strategy": "offset", "page_size": rows, "pages": pages,
                       "search_query": query, "truncated": False},
    }


# ---------------------------------------------------------------------------
# Search with snapshot lock
# ---------------------------------------------------------------------------


def _validate_snapshot(
    snapshot: Mapping[str, Any],
    *,
    query: str,
    source: str,
    candidate_limit: int | None,
) -> None:
    if snapshot.get("schema_version") != SCHEMA_VERSION:
        raise SnapshotLockError("search snapshot uses an unsupported schema version")
    if str(snapshot.get("query") or "") != query:
        raise SnapshotLockError("search snapshot query does not match --query")
    if str(snapshot.get("source") or "") != source:
        raise SnapshotLockError("search snapshot source does not match --source")
    stored_limit = snapshot.get("candidate_limit")
    if candidate_limit is not None:
        if stored_limit is None or int(stored_limit) < candidate_limit:
            raise SnapshotLockError(
                "search snapshot does not cover the requested candidate limit (%s < %s)"
                % (stored_limit, candidate_limit)
            )
    papers = snapshot.get("papers")
    if not isinstance(papers, list) or not all(isinstance(item, Mapping) for item in papers):
        raise SnapshotLockError("search snapshot papers array is malformed")
    digest = snapshot.get("sha256")
    if digest and digest != sha256_json(papers):
        raise SnapshotLockError("search snapshot records do not match their recorded SHA-256")


def search(
    query: str,
    *,
    source: str = "europepmc",
    candidate_limit: int | None = None,
    snapshot: str | os.PathLike[str] | None = None,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_pages: int = DEFAULT_MAX_PAGES,
    fetcher: Fetcher | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Search a literature index, reusing a query-locked snapshot when present."""
    if not str(query or "").strip():
        raise ValueError("query must be a non-empty string")
    canonical_source = SOURCE_ALIASES.get(str(source or "").strip().lower())
    if canonical_source is None:
        raise ValueError("unsupported source: %r" % (source,))
    if candidate_limit is not None and int(candidate_limit) < 1:
        raise ValueError("candidate_limit must be positive")
    if int(page_size) < 1 or int(max_pages) < 1:
        raise ValueError("page_size and max_pages must be positive")
    snapshot_path = Path(snapshot).expanduser() if snapshot else None
    if snapshot_path is not None and snapshot_path.is_file():
        payload = read_json(snapshot_path)
        if not isinstance(payload, Mapping):
            raise SnapshotLockError("search snapshot must be an object")
        _validate_snapshot(
            payload, query=query, source=canonical_source, candidate_limit=candidate_limit
        )
        papers = [dict(item) for item in payload["papers"]]
        if candidate_limit is not None:
            papers = papers[:candidate_limit]
        return {
            "schema_version": SCHEMA_VERSION,
            "query": query,
            "source": canonical_source,
            "candidate_limit": candidate_limit,
            "locked": True,
            "snapshot": str(snapshot_path.resolve()),
            "papers": papers,
            "pagination": payload.get("pagination"),
            "sha256": sha256_json(papers),
            "retrieved_at": payload.get("retrieved_at"),
        }
    client = fetcher or Fetcher(cache_dir=cache_dir, timeout=timeout, max_retries=max_retries)
    if canonical_source == "europepmc":
        result = search_europepmc(
            client, query, candidate_limit=candidate_limit, page_size=page_size, max_pages=max_pages
        )
    elif canonical_source == "ncbi":
        result = search_ncbi(
            client, query, candidate_limit=candidate_limit, page_size=page_size, max_pages=max_pages
        )
    elif canonical_source == "openalex":
        result = search_openalex(
            client, query, candidate_limit=candidate_limit, page_size=page_size, max_pages=max_pages
        )
    else:
        result = search_crossref(
            client, query, candidate_limit=candidate_limit, page_size=page_size, max_pages=max_pages
        )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "query": query,
        "source": canonical_source,
        "candidate_limit": candidate_limit,
        "locked": False,
        "snapshot": None,
        "retrieved_at": utc_now(),
        "papers": result["papers"],
        "pagination": result["pagination"],
        "sha256": sha256_json(result["papers"]),
        "cache": client.cache.summary() if client.cache is not None else None,
    }
    if snapshot_path is not None:
        write_json(snapshot_path, payload)
        payload["snapshot"] = str(snapshot_path.resolve())
    return payload


# ---------------------------------------------------------------------------
# Identity locks and full-text retrieval
# ---------------------------------------------------------------------------


def verify_identity(
    *,
    record: Mapping[str, Any],
    pmid: Any = None,
    doi: Any = None,
    pmcid: Any = None,
) -> dict[str, Any]:
    """Verify that a resolved record matches every requested identifier."""
    requested = requested_identity(pmid, doi, pmcid)
    if not any(requested.values()):
        raise ValueError("at least one of pmid/doi/pmcid is required")
    resolved = {
        "pmid": normalize_pmid(record.get("pmid")),
        "doi": normalize_doi(record.get("doi")),
        "pmcid": normalize_pmcid(record.get("pmcid")),
    }
    checks: dict[str, Any] = {}
    mismatches: list[str] = []
    for key in ("pmid", "doi", "pmcid"):
        expected = requested[key]
        if expected is None:
            continue
        actual = resolved[key]
        same = actual is not None and str(actual).casefold() == str(expected).casefold()
        checks[key] = {"requested": expected, "resolved": actual, "match": same}
        if not same:
            mismatches.append("%s requested=%s resolved=%s" % (key, expected, actual))
    if mismatches:
        raise IdentityMismatch(
            "identifier verification failed: " + "; ".join(mismatches),
            retryable=False,
        )
    return {"requested": requested, "resolved": resolved, "checks": checks, "locked": True}


def xml_identity(data: bytes) -> dict[str, Any]:
    """Extract PMID/DOI/PMCID from a JATS/PMC XML payload."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError as error:
        raise IdentityMismatch("full text is not well-formed XML: %s" % error) from error
    identity: dict[str, Any] = {"pmid": None, "doi": None, "pmcid": None}
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] != "article-id":
            continue
        kind = (element.get("pub-id-type") or "").lower()
        value = "".join(element.itertext()).strip()
        if not value:
            continue
        if kind == "pmid":
            identity["pmid"] = normalize_pmid(value)
        elif kind == "doi":
            identity["doi"] = normalize_doi(value)
        elif kind in {"pmcid", "pmc"}:
            identity["pmcid"] = normalize_pmcid(value)
    return identity


def bioc_identity(data: bytes) -> dict[str, Any]:
    """Extract PMID/DOI/PMCID from a PMC BioC JSON payload."""
    try:
        payload = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as error:
        raise IdentityMismatch("BioC payload is not valid JSON: %s" % error) from error
    documents = payload if isinstance(payload, list) else payload.get("documents") if isinstance(payload, Mapping) else []
    infons: Mapping[str, Any] = {}
    if documents and isinstance(documents[0], Mapping):
        candidate = documents[0].get("infons")
        if isinstance(candidate, Mapping):
            infons = candidate
    return {
        "pmid": normalize_pmid(infons.get("article-id_pmid")),
        "doi": normalize_doi(infons.get("article-id_doi")),
        "pmcid": normalize_pmcid(infons.get("article-id_pmc") or infons.get("article-id_pmcid")),
    }


def _europepmc_search_one(fetcher: Fetcher, query: str) -> dict[str, Any] | None:
    payload = fetcher.fetch_json(
        EUROPEPMC_SEARCH_URL,
        params={"query": query, "format": "json", "resultType": "core", "pageSize": 5},
    )
    if not isinstance(payload, Mapping):
        return None
    result_list = payload.get("resultList") if isinstance(payload.get("resultList"), Mapping) else {}
    rows = result_list.get("result") or []
    for row in rows:
        if isinstance(row, Mapping):
            return europepmc_row_to_record(row)
    return None


def _ncbi_summary(fetcher: Fetcher, pmid: str) -> dict[str, Any] | None:
    params = {"db": "pubmed", "id": pmid, "retmode": "json"}
    params.update(_ncbi_common(fetcher))
    payload = fetcher.fetch_json(NCBI_EUTILS_URL + "/esummary.fcgi", params=params)
    summary = payload.get("result") if isinstance(payload, Mapping) else {}
    item = summary.get(pmid) if isinstance(summary, Mapping) else None
    if not isinstance(item, Mapping):
        return None
    doi = None
    for article_id in item.get("articleids") or []:
        if isinstance(article_id, Mapping) and str(article_id.get("idtype")) == "doi":
            doi = normalize_doi(article_id.get("value"))
            break
    return {
        "pmid": normalize_pmid(pmid),
        "doi": doi,
        "pmcid": None,
        "title": clean_text(item.get("title")) or "",
        "journal": clean_text(item.get("fulljournalname")) or clean_text(item.get("source")),
        "year": int(str(item.get("pubdate") or "")[:4]) if str(item.get("pubdate") or "")[:4].isdigit() else None,
        "authors": [
            (author.get("name") or "").strip()
            for author in item.get("authors") or []
            if isinstance(author, Mapping) and author.get("name")
        ],
        "abstract": None,
        "is_open_access": False,
        "license": None,
        "source": "ncbi",
        "source_id": pmid,
        "landing_url": "https://pubmed.ncbi.nlm.nih.gov/%s/" % pmid,
        "fulltext": {"available": False, "kind": None, "url": None},
    }


def _crossref_metadata(fetcher: Fetcher, doi: str) -> dict[str, Any] | None:
    payload = fetcher.fetch_json(CROSSREF_WORK_URL.format(doi=urllib.parse.quote(doi, safe="/")))
    message = payload.get("message") if isinstance(payload, Mapping) else None
    if not isinstance(message, Mapping):
        return None
    title_values = message.get("title") or []
    containers = message.get("container-title") or []
    issued = message.get("issued") if isinstance(message.get("issued"), Mapping) else {}
    date_parts = issued.get("date-parts") or [[]]
    year = date_parts[0][0] if date_parts and date_parts[0] else None
    return {
        "pmid": None,
        "doi": normalize_doi(message.get("DOI") or doi),
        "pmcid": None,
        "title": clean_text(title_values[0]) if title_values else "",
        "journal": clean_text(containers[0]) if containers else None,
        "year": year if isinstance(year, int) else None,
        "authors": [],
        "abstract": clean_text(message.get("abstract")),
        "is_open_access": False,
        "license": None,
        "source": "crossref",
        "source_id": str(message.get("DOI") or doi),
        "landing_url": message.get("URL"),
        "fulltext": {"available": False, "kind": None, "url": None},
    }


def _openalex_work(fetcher: Fetcher, identifier: str) -> dict[str, Any] | None:
    payload = fetcher.fetch_json(OPENALEX_WORK_URL.format(identifier=urllib.parse.quote(identifier, safe=":/")))
    if not isinstance(payload, Mapping):
        return None
    return _openalex_record(payload)


def _merge_records(primary: dict[str, Any], secondary: Mapping[str, Any] | None) -> dict[str, Any]:
    if not secondary:
        return primary
    merged = dict(primary)
    for key, value in secondary.items():
        if key == "fulltext":
            continue
        if merged.get(key) in (None, "", [], {}) and value not in (None, "", [], {}):
            merged[key] = value
    return merged


def _download_fulltext(
    fetcher: Fetcher,
    record: Mapping[str, Any],
    *,
    include_fulltext: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    fulltext: dict[str, Any] = {"available": False, "kind": None, "sha256": None, "url": None}
    if not include_fulltext:
        return artifacts, fulltext
    pmcid = normalize_pmcid(record.get("pmcid"))
    identity_checks: dict[str, Any] = {}
    if pmcid:
        response = fetcher.fetch_bytes(
            EUROPEPMC_FULLTEXT_URL.format(pmcid=pmcid),
            accept="application/xml, text/xml",
        )
        embedded = xml_identity(response["data"])
        identity_checks["europepmc_xml"] = embedded
        artifacts.append(
            {
                "kind": "jats_xml",
                "url": response["url"],
                "sha256": response["sha256"],
                "cache_path": "papers/%s" % response["sha256"],
                "bytes": len(response["data"]),
                "content_type": response.get("content_type"),
                "cache_hit": response.get("cache_hit", False),
                "embedded_identity": embedded,
            }
        )
        if embedded.get("pmid") and record.get("pmid") and embedded["pmid"] != record["pmid"]:
            raise IdentityMismatch(
                "Europe PMC XML PMID %s does not match resolved PMID %s"
                % (embedded["pmid"], record["pmid"])
            )
        if embedded.get("doi") and record.get("doi") and embedded["doi"] != record["doi"]:
            raise IdentityMismatch(
                "Europe PMC XML DOI %s does not match resolved DOI %s"
                % (embedded["doi"], record["doi"])
            )
        fulltext = {
            "available": True,
            "kind": "jats_xml",
            "sha256": response["sha256"],
            "url": response["url"],
            "embedded_identity": embedded,
            "embedded_identity_checks": identity_checks,
        }
        try:
            bioc_response = fetcher.fetch_bytes(
                NCBI_BIOC_URL.format(pmcid=pmcid), accept="application/json"
            )
        except FetchError:
            return artifacts, fulltext
        embedded_bioc = bioc_identity(bioc_response["data"])
        identity_checks["ncbi_bioc"] = embedded_bioc
        artifacts.append(
            {
                "kind": "bioc_json",
                "url": bioc_response["url"],
                "sha256": bioc_response["sha256"],
                "cache_path": "papers/%s" % bioc_response["sha256"],
                "bytes": len(bioc_response["data"]),
                "content_type": bioc_response.get("content_type"),
                "cache_hit": bioc_response.get("cache_hit", False),
                "embedded_identity": embedded_bioc,
            }
        )
        return artifacts, fulltext

    candidates: list[tuple[str, str]] = []
    doi = normalize_doi(record.get("doi"))
    if doi:
        work = _openalex_work(fetcher, "doi:" + doi)
        if work:
            url = (work.get("fulltext") or {}).get("url")
            if url:
                candidates.append(("openalex_pdf", str(url)))
        crossref = _crossref_metadata(fetcher, doi)
        if crossref and crossref.get("landing_url"):
            candidates.append(("crossref_landing", str(crossref["landing_url"])))
    for kind, url in candidates:
        try:
            response = fetcher.fetch_bytes(url, accept="application/pdf, */*")
        except FetchError:
            continue
        artifacts.append(
            {
                "kind": kind,
                "url": response["url"],
                "sha256": response["sha256"],
                "cache_path": "papers/%s" % response["sha256"],
                "bytes": len(response["data"]),
                "content_type": response.get("content_type"),
                "cache_hit": response.get("cache_hit", False),
                "embedded_identity": None,
            }
        )
        fulltext = {
            "available": True,
            "kind": kind,
            "sha256": response["sha256"],
            "url": response["url"],
            "embedded_identity": None,
        }
        break
    return artifacts, fulltext


def fetch(
    *,
    pmid: Any = None,
    doi: Any = None,
    pmcid: Any = None,
    fetcher: Fetcher | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_retries: int = 3,
    include_fulltext: bool = True,
) -> dict[str, Any]:
    """Resolve metadata and full text for a PMID/DOI/PMCID, with identity locks."""
    requested = requested_identity(pmid, doi, pmcid)
    if not any(requested.values()):
        raise ValueError("at least one of pmid/doi/pmcid is required")
    client = fetcher or Fetcher(cache_dir=cache_dir, timeout=timeout, max_retries=max_retries)
    record: dict[str, Any] | None = None
    lookup: dict[str, Any] = {}
    if requested["pmid"]:
        record = _europepmc_search_one(client, "EXT_ID:%s AND SRC:MED" % requested["pmid"])
        lookup["europepmc"] = bool(record)
        if record is None:
            record = _ncbi_summary(client, requested["pmid"])
            lookup["ncbi"] = bool(record)
    elif requested["doi"]:
        record = _europepmc_search_one(client, 'DOI:"%s"' % requested["doi"])
        lookup["europepmc"] = bool(record)
        if record is None:
            record = _crossref_metadata(client, requested["doi"])
            lookup["crossref"] = bool(record)
    else:
        record = _europepmc_search_one(client, "PMCID:%s" % requested["pmcid"])
        lookup["europepmc"] = bool(record)
    if record is None:
        raise FetchError(
            "no metadata record found for the requested identifier", retryable=False
        )
    if requested["doi"] and not record.get("doi"):
        crossref = _crossref_metadata(client, requested["doi"])
        record = _merge_records(record, crossref)
        lookup["crossref"] = bool(crossref)
    if (requested["pmid"] or requested["pmcid"]) and not record.get("pmcid"):
        work = _openalex_work(client, "pmid:" + requested["pmid"]) if requested["pmid"] else None
        if work and work.get("fulltext", {}).get("url"):
            record["fulltext"] = dict(work["fulltext"])
    verification = verify_identity(record=record, pmid=pmid, doi=doi, pmcid=pmcid)
    artifacts, fulltext = _download_fulltext(client, record, include_fulltext=include_fulltext)
    embedded = [
        artifact.get("embedded_identity")
        for artifact in artifacts
        if artifact.get("embedded_identity")
    ]
    if embedded:
        for identity in embedded:
            for key in ("pmid", "doi"):
                expected = verification["requested"].get(key)
                actual = identity.get(key)
                if expected and actual and str(expected).casefold() != str(actual).casefold():
                    raise IdentityMismatch(
                        "downloaded full text %s %s does not match requested %s"
                        % (key, actual, expected)
                    )
    return {
        "schema_version": SCHEMA_VERSION,
        "requested": requested,
        "identity": verification,
        "lookup": lookup,
        "metadata": record,
        "fulltext": fulltext,
        "artifacts": artifacts,
        "retrieved_at": utc_now(),
        "cache": client.cache.summary() if client.cache is not None else None,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _resolve_cache_dir(value: str | None) -> str | None:
    return value or os.environ.get("PEPFORGE_CACHE_DIR")


def _cmd_search(args: argparse.Namespace) -> int:
    payload = search(
        args.query,
        source=args.source,
        candidate_limit=args.candidate_limit,
        snapshot=args.snapshot,
        page_size=args.page_size,
        max_pages=args.max_pages,
        cache_dir=_resolve_cache_dir(args.cache_dir),
        timeout=args.timeout,
        max_retries=args.max_retries,
    )
    if args.output:
        write_json(args.output, payload)
    print(
        json.dumps(
            {
                "source": payload["source"],
                "query": payload["query"],
                "papers": len(payload["papers"]),
                "locked": payload["locked"],
                "snapshot": payload["snapshot"],
                "sha256": payload["sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    payload = fetch(
        pmid=args.pmid,
        doi=args.doi,
        pmcid=args.pmcid,
        cache_dir=_resolve_cache_dir(args.cache_dir),
        timeout=args.timeout,
        max_retries=args.max_retries,
        include_fulltext=not args.no_fulltext,
    )
    if args.output:
        write_json(args.output, payload)
    print(
        json.dumps(
            {
                "requested": payload["requested"],
                "pmid": payload["metadata"].get("pmid"),
                "doi": payload["metadata"].get("doi"),
                "pmcid": payload["metadata"].get("pmcid"),
                "fulltext": payload["fulltext"].get("kind"),
                "artifacts": len(payload["artifacts"]),
            },
            sort_keys=True,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    search_parser = sub.add_parser("search", help="search a literature index")
    search_parser.add_argument("--query", required=True)
    search_parser.add_argument("--source", choices=SEARCH_SOURCES, default="europepmc")
    search_parser.add_argument("--candidate-limit", type=int)
    search_parser.add_argument("--snapshot", help="query-locked snapshot JSON (read then write)")
    search_parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    search_parser.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES)
    search_parser.add_argument("--cache-dir")
    search_parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    search_parser.add_argument("--max-retries", type=int, default=3)
    search_parser.add_argument("--output")
    search_parser.set_defaults(func=_cmd_search)

    fetch_parser = sub.add_parser("fetch", help="resolve metadata and full text")
    identifiers = fetch_parser.add_mutually_exclusive_group(required=True)
    identifiers.add_argument("--pmid")
    identifiers.add_argument("--doi")
    identifiers.add_argument("--pmcid")
    fetch_parser.add_argument("--cache-dir")
    fetch_parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    fetch_parser.add_argument("--max-retries", type=int, default=3)
    fetch_parser.add_argument("--no-fulltext", action="store_true")
    fetch_parser.add_argument("--output")
    fetch_parser.set_defaults(func=_cmd_fetch)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.timeout < MIN_TIMEOUT:
        parser.error("--timeout must be >= %g seconds" % MIN_TIMEOUT)
    if getattr(args, "page_size", 1) < 1 or getattr(args, "max_pages", 1) < 1:
        parser.error("--page-size and --max-pages must be positive")
    if getattr(args, "max_retries", 1) < 1:
        parser.error("--max-retries must be positive")
    try:
        return int(args.func(args) or 0)
    except (ValueError, FetchError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
