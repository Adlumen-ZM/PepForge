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
VALIDATE_QUERY_SOURCES = ("pubmed", "ncbi", "europepmc", "epmc")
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
        self.search_proxy = (os.environ.get("PEPFORGE_SEARCH_PROXY") or "").strip() or None
        self.session = None
        if _requests is not None:
            self.session = _requests.Session()
            self.session.headers.update({"User-Agent": self.user_agent})
            if self.search_proxy:
                self.session.proxies = {"http": self.search_proxy, "https": self.search_proxy}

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
            try:
                response = self.session.get(
                    url, params=dict(params or {}), headers=request_headers, timeout=self.timeout
                )
            except Exception as error:
                if isinstance(error, FetchError):
                    raise
                raise FetchError(
                    "network failure for %s: %s" % (url, error), url=url, retryable=True
                ) from error
            if response.status_code >= 400:
                raise FetchError(
                    "HTTP %s for %s" % (response.status_code, url),
                    url=str(response.url), status=response.status_code,
                    retryable=response.status_code in RETRYABLE_STATUSES,
                )
            return response.content, response.headers.get("Content-Type")
        if _httpx is not None:
            try:
                httpx_kwargs: dict[str, Any] = {
                    "params": dict(params or {}),
                    "headers": request_headers,
                    "timeout": self.timeout,
                }
                if self.search_proxy:
                    httpx_kwargs["proxy"] = self.search_proxy
                response = _httpx.get(url, **httpx_kwargs)
            except Exception as error:
                if isinstance(error, FetchError):
                    raise
                raise FetchError(
                    "network failure for %s: %s" % (url, error), url=url, retryable=True
                ) from error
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
            opener = (
                urllib.request.build_opener(
                    urllib.request.ProxyHandler({"http": self.search_proxy, "https": self.search_proxy})
                )
                if self.search_proxy
                else None
            )
            ctx = opener.open(request, timeout=self.timeout) if opener else urllib.request.urlopen(request, timeout=self.timeout)
            with ctx as response:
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
    email = getattr(fetcher, "email", None)
    api_key = getattr(fetcher, "api_key", None)
    if isinstance(email, str) and email:
        params["email"] = email
    if isinstance(api_key, str) and api_key:
        params["api_key"] = api_key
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
# Query dialect and API validation
# ---------------------------------------------------------------------------


PUBMED_VALID_FIELD_TAGS = frozenset(
    {
        "tiab",
        "ti",
        "ab",
        "tw",
        "mh",
        "mesh",
        "mesh terms",
        "mesh:noexp",
        "mh:noexp",
        "majr",
        "sh",
        "pt",
        "publication type",
        "dp",
        "pdat",
        "edat",
        "crdt",
        "la",
        "au",
        "fau",
        "ta",
        "all",
        "all fields",
        "filter",
        "sb",
        "uid",
        "pmid",
        "pmc",
        "text",
        "nm",
        "si",
        "ad",
        "affil",
        "doi",
        "aid",
        "ot",
        "title/abstract",
    }
)
EPMC_FIELD_PREFIXES = (
    "TITLE",
    "ABSTRACT",
    "AUTH",
    "JOURNAL",
    "PUB_YEAR",
    "FIRST_PDATE",
    "PUB_TYPE",
    "SRC",
    "OPEN_ACCESS",
    "HAS_FT",
    "EXT_ID",
    "DOI",
    "LANG",
    "KW",
    "FULL_TEXT",
)
PUBMED_PROXIMITY_TAG_RE = re.compile(r"^tiab\s*:\s*~\s*\d+$")
EPMC_DATE_RANGE_RE = re.compile(
    r"^\s*\d{4}(?:[-/]\d{1,2}[-/]\d{1,2})?\s+TO\s+\d{4}(?:[-/]\d{1,2}[-/]\d{1,2})?\s*$"
)
LOWERCASE_BOOLEAN_RE = re.compile(r"\b(and|or|not|to)\b")
EPMC_PREFIX_RE = re.compile(
    r"\b(%s)\s*:" % "|".join(re.escape(prefix) for prefix in EPMC_FIELD_PREFIXES),
    re.IGNORECASE,
)
PUBMED_SYNTAX_MESSAGE_RE = re.compile(
    r"(?i)(?:\b(?:syntax|parse|query|search)\s+error\b"
    r"|\binvalid\b|\bunrecognized\b|\bunknown\s+(?:field|tag)\b"
    r"|\bnot\s+a\s+valid\b|\bmalformed\b)"
)
STRUCTURAL_DIALECT_ERRORS = frozenset({"empty", "unbalanced_quotes", "unbalanced_parens"})


def _mask_quoted_text(query: str) -> tuple[str, bool]:
    """Replace quoted spans with spaces and report whether quotes are balanced.

    Escaped quotes (``\\\"``) are treated as literal characters, not delimiters.
    The returned string keeps all original character offsets.
    """
    characters = list(query)
    in_quote = False
    index = 0
    while index < len(query):
        character = query[index]
        if character == "\\" and index + 1 < len(query) and query[index + 1] == '"':
            characters[index] = " "
            characters[index + 1] = " "
            index += 2
            continue
        if character == '"':
            characters[index] = " "
            in_quote = not in_quote
        elif in_quote:
            characters[index] = " "
        index += 1
    return "".join(characters), not in_quote


def _parenthesis_error(masked_query: str) -> str | None:
    depth = 0
    for index, character in enumerate(masked_query):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth < 0:
                return "Unbalanced parentheses: unexpected ')' at position %d" % (index + 1)
    if depth:
        return "Unbalanced parentheses: %d unclosed '('" % depth
    return None


def _is_valid_pubmed_tag(content: str) -> bool:
    tag = re.sub(r"\s+", " ", content.strip()).lower()
    return tag in PUBMED_VALID_FIELD_TAGS or bool(PUBMED_PROXIMITY_TAG_RE.fullmatch(tag))


def check_query_dialect(query: str, source: str) -> dict[str, Any]:
    """Check source-specific dialect structure without sending an HTTP request."""
    raw_source = str(source or "").strip().lower()
    canonical_source = SOURCE_ALIASES.get(raw_source, raw_source)
    query_text = query if isinstance(query, str) else ""
    errors: list[str] = []
    warnings: list[str] = []
    error_codes: list[str] = []
    structural_errors: list[str] = []

    def add_error(code: str, message: str, *, structural: bool = False) -> None:
        error_codes.append(code)
        errors.append(message)
        if structural and code not in structural_errors:
            structural_errors.append(code)

    empty = not isinstance(query, str) or not query.strip()
    if empty:
        add_error("empty", "Query must be a non-empty string", structural=True)

    masked_query, quotes_balanced = _mask_quoted_text(query_text)
    if not quotes_balanced:
        add_error(
            "unbalanced_quotes",
            "Unbalanced double quotes: an opening quote has no closing quote",
            structural=True,
        )

    parenthesis_error = _parenthesis_error(masked_query)
    if parenthesis_error:
        add_error("unbalanced_parens", parenthesis_error, structural=True)

    if masked_query.count("[") != masked_query.count("]"):
        add_error("unbalanced_brackets", "Unbalanced square brackets in query")

    lowercase_operators: list[dict[str, Any]] = []
    for match in LOWERCASE_BOOLEAN_RE.finditer(masked_query):
        operator = match.group(1)
        lowercase_operators.append({"operator": operator, "position": match.start() + 1})
        add_error(
            "lowercase_boolean",
            "Lowercase Boolean operator '%s' at position %d: use uppercase '%s'"
            % (operator, match.start() + 1, operator.upper()),
        )

    if canonical_source not in {"ncbi", "europepmc"}:
        add_error(
            "unsupported_source",
            "Unsupported source '%s': expected pubmed/ncbi or europepmc/epmc" % (source,),
        )
    elif canonical_source == "ncbi":
        for match in EPMC_PREFIX_RE.finditer(masked_query):
            add_error(
                "cross_dialect_prefix",
                "Europe PMC field prefix '%s:' is not valid in PubMed queries"
                % match.group(1).upper(),
            )
        for match in re.finditer(r"\[([^\[\]]*)\]", masked_query):
            content = match.group(1).strip()
            if EPMC_DATE_RANGE_RE.fullmatch(content):
                add_error(
                    "cross_dialect_date_range",
                    "Europe PMC date-range bracket '[%s]' is not valid in PubMed queries; "
                    "use YYYY:YYYY[dp]" % content,
                )
            elif not _is_valid_pubmed_tag(content):
                add_error("invalid_pubmed_tag", "Invalid PubMed field tag [%s]" % content)
    else:
        for match in re.finditer(r"\[([^\[\]]*)\]", masked_query):
            content = match.group(1).strip()
            if EPMC_DATE_RANGE_RE.fullmatch(content):
                continue
            quoted_match = re.search(r'"[^"]*"\s*$', query_text[: match.start()])
            if quoted_match:
                add_error(
                    "cross_dialect_quoted_tag",
                    "PubMed quoted field syntax %s[%s] is not valid in Europe PMC queries"
                    % (quoted_match.group(0).strip(), content),
                )
            else:
                add_error(
                    "cross_dialect_tag",
                    "PubMed field tag [%s] is not valid in Europe PMC queries" % content,
                )

    return {
        "query": query,
        "source": canonical_source,
        "dialect_valid": not errors,
        "dialect_errors": errors,
        "dialect_warnings": warnings,
        "error_codes": error_codes,
        "structural_errors": structural_errors,
        "checks": {
            "empty": empty,
            "unbalanced_quotes": not quotes_balanced,
            "unbalanced_parens": bool(parenthesis_error),
            "unbalanced_brackets": masked_query.count("[") != masked_query.count("]"),
            "lowercase_boolean_operators": lowercase_operators,
        },
    }


def _coerce_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        flattened: list[str] = []
        for key in sorted(value):
            flattened.extend(_coerce_string_list(value[key]))
        return flattened
    if isinstance(value, (list, tuple, set)):
        flattened = []
        for item in value:
            flattened.extend(_coerce_string_list(item))
        return flattened
    return [str(value)]


def _output_message_parts(item: Any) -> tuple[str, str]:
    if isinstance(item, Mapping):
        message = item.get("msg")
        if message is None:
            message = item.get("message")
        if message is None:
            message = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
        kind = item.get("type") or item.get("severity") or ""
        return str(kind), str(message)
    return "", str(item)


def _is_syntax_output_message(kind: str, message: str) -> bool:
    if kind.strip().lower() in {"error", "fatal"}:
        return True
    return bool(PUBMED_SYNTAX_MESSAGE_RE.search(message))


def _evaluate_ncbi_search(payload: Any) -> dict[str, Any]:
    outcome: dict[str, Any] = {
        "hit_count": None,
        "query_translation": None,
        "error_text": None,
        "error_list": {},
        "warning_list": [],
        "api_errors": [],
        "api_warnings": [],
        "syntax_valid": False,
    }
    if not isinstance(payload, Mapping):
        outcome["api_errors"].append("NCBI esearch returned a non-object JSON payload")
        return outcome
    result = payload.get("esearchresult")
    if not isinstance(result, Mapping):
        outcome["api_errors"].append("NCBI esearch response is missing esearchresult")
        return outcome

    outcome["query_translation"] = (
        result.get("querytranslation") or result.get("query_translation")
    )
    count_raw = result.get("count")
    if count_raw is None:
        outcome["api_errors"].append("NCBI esearch response is missing count")
    else:
        try:
            outcome["hit_count"] = int(count_raw)
        except (TypeError, ValueError):
            outcome["api_errors"].append(
                "NCBI esearch returned a non-integer count: %r" % (count_raw,)
            )

    error_text_raw = result.get("ERROR")
    if error_text_raw not in (None, "", [], {}):
        error_text = "; ".join(_coerce_string_list(error_text_raw))
        outcome["error_text"] = error_text
        outcome["api_errors"].append("esearch ERROR: %s" % error_text)

    raw_error_list = result.get("errorlist")
    if not isinstance(raw_error_list, Mapping):
        raw_error_list = {}
    outcome["error_list"] = {
        str(key): _coerce_string_list(value) for key, value in raw_error_list.items()
    }
    raw_warning_list = result.get("warninglist")
    if not isinstance(raw_warning_list, Mapping):
        raw_warning_list = {}

    for key in ("phrasesnotfound", "quotedphrasesnotfound", "phrasesignored"):
        values = _coerce_string_list(raw_error_list.get(key))
        values.extend(_coerce_string_list(raw_warning_list.get(key)))
        for value in values:
            message = "%s: %s" % (key, value)
            outcome["warning_list"].append(message)
            outcome["api_warnings"].append(message)

    fields_not_found = _coerce_string_list(raw_error_list.get("fieldsnotfound"))
    fields_not_found.extend(_coerce_string_list(raw_warning_list.get("fieldsnotfound")))
    for field in fields_not_found:
        message = "fieldsnotfound: %s" % field
        outcome["warning_list"].append(message)
        outcome["api_errors"].append("Unknown field: %s" % field)

    output_messages = result.get("outputmessages")
    if isinstance(output_messages, Mapping):
        output_messages = [output_messages]
    elif not isinstance(output_messages, (list, tuple)):
        output_messages = [] if output_messages is None else [output_messages]
    for item in output_messages:
        kind, message = _output_message_parts(item)
        label = "outputmessages[%s]: %s" % (kind, message) if kind else "outputmessages: %s" % message
        outcome["warning_list"].append(label)
        outcome["api_warnings"].append(label)
        if _is_syntax_output_message(kind, message):
            outcome["api_errors"].append("Syntax error in %s" % label)

    outcome["syntax_valid"] = not outcome["api_errors"]
    return outcome


def _evaluate_europepmc_search(payload: Any) -> dict[str, Any]:
    outcome: dict[str, Any] = {
        "hit_count": None,
        "query_translation": None,
        "error_text": None,
        "error_list": {},
        "warning_list": [],
        "api_errors": [],
        "api_warnings": [],
        "syntax_valid": False,
    }
    if not isinstance(payload, Mapping):
        outcome["api_errors"].append("Europe PMC returned a non-object JSON payload")
        return outcome

    error_code = payload.get("errCode")
    error_message = payload.get("errMsg")
    if error_code not in (None, "", [], {}):
        outcome["error_list"]["errCode"] = _coerce_string_list(error_code)
    if error_message not in (None, "", [], {}):
        outcome["error_list"]["errMsg"] = _coerce_string_list(error_message)
        outcome["error_text"] = "; ".join(_coerce_string_list(error_message))
    if error_code not in (None, "", [], {}):
        outcome["api_errors"].append("Europe PMC errCode: %s" % error_code)
    if error_message not in (None, "", [], {}):
        outcome["api_errors"].append("Europe PMC errMsg: %s" % error_message)

    hit_count_raw = payload.get("hitCount")
    if isinstance(hit_count_raw, int) and not isinstance(hit_count_raw, bool):
        outcome["hit_count"] = hit_count_raw
    else:
        outcome["api_errors"].append(
            "Europe PMC response is missing an integer hitCount: %r" % (hit_count_raw,)
        )

    outcome["syntax_valid"] = not outcome["api_errors"]
    return outcome


def _normalize_pmid_sequence(values: Sequence[str] | None) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        candidates: Sequence[Any] = [values]
    else:
        candidates = values
    normalized: list[str] = []
    for value in candidates:
        parts = re.split(r"[\s,;]+", value.strip()) if isinstance(value, str) else [value]
        for part in parts:
            pmid = normalize_pmid(part)
            if pmid and pmid not in normalized:
                normalized.append(pmid)
    return normalized


def _intersection_hit_count(
    client: Fetcher,
    query: str,
    pmids: Sequence[str],
    canonical_source: str,
) -> int:
    wanted = set(pmids)
    if canonical_source == "ncbi":
        clause = " OR ".join("%s[uid]" % pmid for pmid in pmids)
        intersection = "(%s) AND (%s)" % (query, clause)
        params = {
            "db": "pubmed",
            "term": intersection,
            "retmode": "json",
            "retmax": max(1, len(pmids)),
        }
        params.update(_ncbi_common(client))
        payload = client.fetch_json(NCBI_EUTILS_URL + "/esearch.fcgi", params=params)
        result = payload.get("esearchresult") if isinstance(payload, Mapping) else None
        if not isinstance(result, Mapping):
            raise FetchError("NCBI intersection response is missing esearchresult")
        if result.get("ERROR") not in (None, "", [], {}):
            raise FetchError("NCBI intersection ERROR: %s" % result.get("ERROR"))
        identifiers = {
            identifier
            for identifier in (normalize_pmid(value) for value in result.get("idlist") or [])
            if identifier
        }
        total = int(result.get("count") or 0)
        return len(identifiers & wanted) if identifiers else min(total, len(wanted))

    clause = " OR ".join("EXT_ID:%s" % pmid for pmid in pmids)
    intersection = "(%s) AND ((%s) AND SRC:MED)" % (query, clause)
    payload = client.fetch_json(
        EUROPEPMC_SEARCH_URL,
        params={
            "query": intersection,
            "format": "json",
            "resultType": "lite",
            "pageSize": max(25, len(pmids)),
        },
    )
    if not isinstance(payload, Mapping):
        raise FetchError("Europe PMC intersection returned a non-object payload")
    if payload.get("errCode") not in (None, "", [], {}) or payload.get("errMsg") not in (
        None,
        "",
        [],
        {},
    ):
        raise FetchError(
            "Europe PMC intersection error: %s"
            % (payload.get("errMsg") or payload.get("errCode"))
        )
    result_list = payload.get("resultList")
    rows = result_list.get("result") if isinstance(result_list, Mapping) else []
    identifiers = set()
    for row in rows or []:
        if not isinstance(row, Mapping):
            continue
        identifier = normalize_pmid(row.get("pmid") or row.get("id"))
        if identifier:
            identifiers.add(identifier)
    hit_count_raw = payload.get("hitCount")
    total = hit_count_raw if isinstance(hit_count_raw, int) else 0
    return len(identifiers & wanted) if identifiers else min(total, len(wanted))


def validate_query(
    query: str,
    *,
    source: str = "europepmc",
    wrap_src_med: bool = False,
    seed_pmids: Sequence[str] | None = None,
    trap_pmids: Sequence[str] | None = None,
    force_api: bool = False,
    fetcher: Fetcher | None = None,
    cache_dir: str | Path | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Validate a query's dialect and live source syntax without raising on rejection."""
    dialect = check_query_dialect(query, source)
    canonical_source = str(dialect.get("source") or "")
    result: dict[str, Any] = {
        "query": query if isinstance(query, str) else str(query),
        "source": canonical_source,
        "valid": False,
        "dialect_valid": bool(dialect.get("dialect_valid")),
        "dialect_errors": list(dialect.get("dialect_errors") or []),
        "dialect_warnings": list(dialect.get("dialect_warnings") or []),
        "api_requested": False,
        "api_syntax_valid": False,
        "api_errors": [],
        "api_warnings": [],
        "hit_count": None,
        "query_translation": None,
        "error_text": None,
        "error_list": {},
        "warning_list": [],
    }

    if canonical_source not in {"ncbi", "europepmc"}:
        result["api_errors"].append("No API check performed: unsupported source")
        result["valid"] = False
        return result

    blocked_structural = sorted(
        set(dialect.get("structural_errors") or []) & STRUCTURAL_DIALECT_ERRORS
    )
    if blocked_structural and not force_api:
        result["api_errors"].append(
            "No API request sent: structural dialect errors (%s); use --force-api to override"
            % ", ".join(blocked_structural)
        )
        result["valid"] = False
        return result

    client = fetcher or Fetcher(cache_dir=cache_dir, timeout=timeout, max_retries=max_retries)
    result["api_requested"] = True
    if canonical_source == "ncbi":
        params = {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "retmax": 5,
        }
        params.update(_ncbi_common(client))
        try:
            payload = client.fetch_json(NCBI_EUTILS_URL + "/esearch.fcgi", params=params)
        except Exception as error:  # network, timeout, HTTP, or JSON failure
            result["api_errors"].append("NCBI esearch request failed: %s" % error)
        else:
            outcome = _evaluate_ncbi_search(payload)
            for key in (
                "hit_count",
                "query_translation",
                "error_text",
                "error_list",
                "warning_list",
                "api_errors",
                "api_warnings",
            ):
                result[key] = outcome[key]
            result["api_syntax_valid"] = bool(outcome["syntax_valid"])
    else:
        params = {
            "query": ("SRC:MED AND (%s)" % query) if wrap_src_med else query,
            "format": "json",
            "resultType": "lite",
            "pageSize": 5,
        }
        try:
            payload = client.fetch_json(EUROPEPMC_SEARCH_URL, params=params)
        except Exception as error:  # HTTP 4xx/timeout/JSON failure stays diagnosable
            result["api_errors"].append("Europe PMC search request failed: %s" % error)
        else:
            outcome = _evaluate_europepmc_search(payload)
            for key in (
                "hit_count",
                "query_translation",
                "error_text",
                "error_list",
                "warning_list",
                "api_errors",
                "api_warnings",
            ):
                result[key] = outcome[key]
            result["api_syntax_valid"] = bool(outcome["syntax_valid"])

    result["valid"] = bool(result["dialect_valid"] and result["api_syntax_valid"])

    seed_ids = _normalize_pmid_sequence(seed_pmids)
    trap_ids = _normalize_pmid_sequence(trap_pmids)
    if seed_pmids is not None or trap_pmids is not None:
        result["seed_total"] = len(seed_ids)
        result["seed_hits"] = None
        result["seed_recall"] = None
        result["trap_total"] = len(trap_ids)
        result["trap_hits"] = None
        result["trap_exclusion_rate"] = None

    if result["api_syntax_valid"]:
        if seed_ids:
            try:
                seed_hits = _intersection_hit_count(
                    client, query, seed_ids, canonical_source
                )
            except Exception as error:
                result["api_warnings"].append("Seed intersection check failed: %s" % error)
            else:
                result["seed_hits"] = seed_hits
                result["seed_recall"] = seed_hits / len(seed_ids)
        elif seed_pmids is not None:
            result["seed_hits"] = 0

        if trap_ids:
            try:
                trap_hits = _intersection_hit_count(
                    client, query, trap_ids, canonical_source
                )
            except Exception as error:
                result["api_warnings"].append("Trap intersection check failed: %s" % error)
            else:
                result["trap_hits"] = trap_hits
                result["trap_exclusion_rate"] = 1.0 - (trap_hits / len(trap_ids))
        elif trap_pmids is not None:
            result["trap_hits"] = 0
            result["trap_exclusion_rate"] = None

    return result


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


def _split_pmids(value: str | Sequence[str] | None) -> list[str] | None:
    if value is None:
        return None
    candidates = [value] if isinstance(value, str) else value
    items: list[str] = []
    for candidate in candidates:
        items.extend(
            item for item in re.split(r"[\s,;]+", str(candidate).strip()) if item
        )
    return items


def _cmd_validate_query(args: argparse.Namespace) -> int:
    payload = validate_query(
        args.query,
        source=args.source,
        wrap_src_med=args.wrap_src_med,
        seed_pmids=_split_pmids(args.seed_pmids),
        trap_pmids=_split_pmids(args.trap_pmids),
        force_api=args.force_api,
        cache_dir=_resolve_cache_dir(args.cache_dir),
        timeout=args.timeout,
        max_retries=args.max_retries,
    )
    if args.output:
        write_json(args.output, payload)
    print(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    return 0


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

    validate_parser = sub.add_parser(
        "validate-query", help="check query dialect and live source syntax"
    )
    validate_parser.add_argument("--query", required=True)
    validate_parser.add_argument(
        "--source", choices=VALIDATE_QUERY_SOURCES, default="europepmc"
    )
    validate_parser.add_argument("--wrap-src-med", action="store_true")
    validate_parser.add_argument("--seed-pmids", nargs="+")
    validate_parser.add_argument("--trap-pmids", nargs="+")
    validate_parser.add_argument("--force-api", action="store_true")
    validate_parser.add_argument("--cache-dir")
    validate_parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    validate_parser.add_argument("--max-retries", type=int, default=3)
    validate_parser.add_argument("--output")
    validate_parser.set_defaults(func=_cmd_validate_query)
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
