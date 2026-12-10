# Search Syntax Guide

Authoritative, source-specific query construction for PepForge discovery. Each draft query is written for exactly one dialect and is checked by `scripts/search_fetch.py` before retrieval. The validator is the final authority when a rule below is ambiguous.

## 1. One dialect per query

PubMed/NCBI E-utilities and Europe PMC accept different field syntax. A query that mixes them usually returns zero hits or silently changes meaning.

| Concept | PubMed (`ncbi` / `pubmed`) | Europe PMC (`europepmc` / `epmc`) |
|---|---|---|
| Title/abstract free text | `term[tiab]` | `TITLE:term`, `ABSTRACT:term`, or `(TITLE:term OR ABSTRACT:term)` |
| Title only | `term[ti]` | `TITLE:term` |
| Controlled vocabulary | `term[mh]`, `term[MeSH Terms]`, `term[MeSH:NoExp]` | Use explicit synonyms in `TITLE`/`ABSTRACT` |
| Publication type | `"Review"[pt]` | `PUB_TYPE:"Review"` |
| Publication year | `2020:2025[dp]` | `PUB_YEAR:2024` or `PUB_YEAR:[2020 TO 2025]` |
| Exact date range | `2020/01/01:2025/12/31[dp]` | `FIRST_PDATE:[2020-01-01 TO 2025-12-31]` |
| Language | `English[la]` | `LANG:eng` or `(LANG:eng OR LANG:en)` (never bare `LANG:en` — MEDLINE uses `eng`) |
| Author / journal | `Smith J[au]`, `"Journal Name"[ta]` | `AUTH:"Smith J"`, `JOURNAL:"Journal Name"` |
| Open access / full text | `"pubmed pmc"[sb]` or `"free full text"[filter]` (never `"pmc open access"[filter]`) | `OPEN_ACCESS:y`, `HAS_FT:y` |
| Has abstract | `hasabstract[text]` | Not a standard field; omit |
| Record identity | `12345678[uid]`, `12345678[pmid]` | `EXT_ID:12345678 AND SRC:MED` |

Never use Europe PMC prefixes (`TITLE:`, `ABSTRACT:`, `PUB_YEAR:`, `FIRST_PDATE:`, `SRC:MED`, `OPEN_ACCESS:y`, `HAS_FT:y`) inside a PubMed query. Never use PubMed bracket tags (`[tiab]`, `[ti]`, `[mh]`, `[pt]`, `[dp]`, `[tw]`, `[la]`, `[filter]`, `[all]`, and similar) inside a Europe PMC query. Europe PMC date-range brackets `[YYYY TO YYYY]` are valid only in Europe PMC.

## 2. PubMed E-utilities Boolean dialect

Use uppercase `AND`, `OR`, and `NOT`. Put a field tag immediately after the term or quoted phrase it qualifies.

Supported tags include:

- `[tiab]` title/abstract, `[ti]` title, `[ab]` abstract, `[tw]` text words, `[all]` / `[all fields]` all fields.
- `[mh]`, `[MeSH Terms]`, `[MeSH:NoExp]`, `[majr]`, `[sh]` controlled vocabulary.
- `[pt]` / `[publication type]`, `[dp]` / `[pdat]`, `[edat]`, `[crdt]`, `[la]`, `[au]`, `[fau]`, `[ta]`.
- `[filter]`, `[sb]`, `[uid]`, `[pmid]`, `[pmc]`, `[text]`, `[nm]`, `[si]`, `[ad]`, `[affil]`, `[doi]`, `[aid]`, `[ot]`.
- `[tiab:~N]` proximity, for example `"membrane permeabilization"[tiab:~5]`.
- `[title/abstract]` as an alias for `[tiab]`.

Publication types are quoted phrases inside the tag:

```text
"Review"[pt]
"Meta-Analysis"[pt]
"Clinical Trial"[pt]
```

Date and language limits:

```text
2020:2025[dp]
2020/01/01:2025/12/31[dp]
English[la]
```

Open-access and abstract filters:

```text
"pubmed pmc"[sb]
"free full text"[filter]
hasabstract[text]
```

A complete PubMed draft:

```text
("LL-37"[tiab] OR "cathelicidin"[tiab] OR "antimicrobial peptide"[tiab])
AND ("biofilm"[tiab] OR "membrane permeabilization"[tiab])
AND 2020:2025[dp]
AND English[la]
```

Tags are case-insensitive, but Boolean operators are not. An unknown tag such as `[bogustag]` is a dialect error, not a harmless empty result.

## 3. Europe PMC Boolean dialect

Europe PMC uses `FIELD:value` prefixes. Quote multi-word values when an exact phrase is intended.

```text
TITLE:"LL-37"
ABSTRACT:"LL-37"
(TITLE:"cell-penetrating peptide" OR ABSTRACT:"cell-penetrating peptide")
PUB_YEAR:2024
PUB_YEAR:[2020 TO 2025]
FIRST_PDATE:[2020-01-01 TO 2025-12-31]
AUTH:"Smith J"
JOURNAL:"Peptide Science"
PUB_TYPE:"Review"
LANG:eng
OPEN_ACCESS:y
HAS_FT:y
EXT_ID:12345678 AND SRC:MED
```

Date ranges use the Europe PMC bracket form with uppercase `TO`. The bracket is part of the field value:

```text
PUB_YEAR:[2020 TO 2025]
FIRST_PDATE:[2020-01-01 TO 2025-12-31]
```

A complete Europe PMC draft:

```text
(TITLE:"LL-37" OR ABSTRACT:"LL-37" OR TITLE:"cathelicidin" OR ABSTRACT:"cathelicidin")
AND (TITLE:"biofilm" OR ABSTRACT:"biofilm")
AND PUB_YEAR:[2020 TO 2025]
AND LANG:eng
AND OPEN_ACCESS:y
```

Lowercase `and`, `or`, `not`, and `to` are not Boolean operators in Europe PMC; they are treated as literal text. Write them in uppercase. Also prefer `LANG:eng` (or `(LANG:eng OR LANG:en)`) for English filtering: pure MEDLINE records in Europe PMC use 3-letter `eng`, so `LANG:en` alone silently drops non-open-access MEDLINE hits.

## 4. Boolean structure and acronym disambiguation

- **Uppercase operators.** Write `AND`, `OR`, `NOT`, and `TO`. The validator reports lowercase operators as dialect errors.
- **Parenthesize every `OR` group** before combining it with `AND` or `NOT`: `(A OR B) AND (C OR D)`, not `A OR B AND C OR D`.
- **Never leave an ambiguous 2–4 letter acronym unqualified or as a bare `OR` branch.** Short acronyms (`AMP`, `CPP`, `BBB`, `CMP`, `CBP`, `TAT`, `RGD`, etc.) have heavy cross-field homonyms (e.g., `AMP` = adenosine monophosphate vs antimicrobial peptide; `CMP`/`CBP` = kinase/transcription cofactors; `TAT` = thematic apperception test). Putting a bare acronym inside an `OR` clause (`("AMP"[tiab] OR "antimicrobial peptide"[tiab])`) still matches all homonymous papers and wrecks precision. Instead, prefer the unambiguous full term alone, qualify the acronym with `AND` domain context, or use an unambiguous multi-word/hyphenated phrase:

```text
Good: "antimicrobial peptide"[tiab] OR "antimicrobial peptides"[tiab]
Good: ("CPP"[tiab] AND ("membrane translocation"[tiab] OR "intracellular delivery"[tiab])) OR "cell-penetrating peptide"[tiab]
Good: ("RGD peptide"[tiab] OR "Arg-Gly-Asp"[tiab])
Bad:  ("AMP"[tiab] OR "antimicrobial peptide"[tiab])
Bad:  ("BBB"[tiab] OR "blood-brain barrier"[tiab])
```

- **Avoid long quoted phrases** unless exact phrase matching is required. A quoted five- or six-word phrase can suppress valid variants; prefer two or three distinctive words joined with `AND`.
- **Do not encode nuanced full-text requirements as search exclusions.** If reviews are out of scope, exclude them with the source's publication-type syntax (`NOT "Review"[pt]` in PubMed or `NOT PUB_TYPE:"Review"` in Europe PMC) instead of adding extraction requirements to the query.
- Keep a broad recall layer first, then apply eligibility screening to retrieved records. A search term is not an eligibility criterion.

## 5. Deterministic self-check workflow

Validate every draft query against its source before retrieval using the `pepforge-search` MCP tools (`validate_search_query(query, source)` and offline `check_search_dialect(query, source)`) when mounted, or the CLI helper:

```bash
python3 /opt/pepforge/skills/pepforge/scripts/search_fetch.py validate-query \
  --source <pubmed|europepmc> \
  --query "<QUERY>"
```

The command always exits `0` when the request is syntactically executable and prints compact sorted JSON. `valid=false` is a diagnostic, not a command failure.

Inspect these fields:

- `valid`: true only when both the dialect check and the live syntax check pass.
- `dialect_valid`, `dialect_errors`: structural problems, mixed dialect syntax, unknown PubMed tags, or lowercase Boolean operators.
- `api_syntax_valid`, `api_errors`: the source rejected the query or no HTTP check was possible.
- `api_warnings`: ignored or missing phrases, `outputmessages`, and other non-fatal notices.
- `hit_count`: live result count. `0` means over-constrained; an implausibly large count can indicate acronym explosion.
- `query_translation`: PubMed's interpretation of the query; confirm that tags and phrases were parsed as intended.

Refine in at most three iterations:

1. Fix every `dialect_errors` entry and any `api_errors` entry that describes invalid syntax or an unknown field.
2. If `hit_count` is `0`, broaden one dimension at a time: remove a narrow phrase, add a synonym, loosen a date range, or drop a filter.
3. If `hit_count` is unexpectedly large, check ambiguous acronyms and replace bare acronyms with disambiguated full terms.
4. Re-run validation after each change and preserve the final query, its source, the validation JSON, and the retrieval snapshot.

Do not send a query with unresolved structural dialect errors. When network or tool access is unavailable, complete the dialect check and record the pending live check for the Guide rather than assuming success.
