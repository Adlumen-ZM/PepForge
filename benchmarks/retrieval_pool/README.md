# Host-only retrieval-pool fixtures

These files are synthetic, offline validation fixtures for retrieval and
screening metrics. They are not papers, search results, citations, or biomedical
claims. Keep this directory, its labels, and its expected annotations outside
`skills/pepforge/`, runner images, agent workspaces, and bind mounts. Only export
agent-produced retrieval/screening output to the host scorer.

## Files

- `sample_queries.json` validates boolean-query parsing for the offline `SVR`
  query check. It contains accepted and deliberately rejected strings; it does
  not issue network requests.
- `sample_pool.json` supplies relevance labels, continuous screening scores, and
  binary screening decisions for checking `F2`, `F3`, `NNR`, and `WSS@95%`.

## Query-evaluation input and result schema

Each query fixture has these required fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | Stable fixture identifier. |
| `query` | string | Query text passed to the parser unchanged. |
| `api` | string | Query dialect; these fixtures use `europe_pmc`. |
| `syntax_valid` | boolean | Expected parser verdict. |
| `error_reason` | string or null | `null` for valid input; a stable diagnostic code for invalid input. |

For this fixture's deliberately small offline grammar, whitespace separates
tokens; uppercase `AND`, `OR`, and `NOT` are boolean operators; parentheses must
be balanced; quoted phrases cannot be unterminated; and `TITLE_ABS:` prefixes a
search expression. `AND`/`OR` join two nonempty expressions, while `NOT` negates
one following expression. Wildcard `*` is accepted inside a nonempty term. Empty
queries, dangling operators, adjacent binary operators, and unmatched delimiters
are errors. A validator may return additional human-readable detail, but its
`error_reason` must start with the fixture's diagnostic code. This grammar check
is syntax-only: a valid query is not asserted to retrieve any real article.

A host harness should pass each `query` and `api` to the parser, compare the
boolean verdict and error code, and record parser diagnostics. It must not score
real retrieval relevance against these strings: no result set or citation is
included. A conforming offline `SVR` check has `n_syntax_cases = 12` and reports
`valid_accepted`, `invalid_rejected`, and any mismatches without silently
repairing malformed input.

## Screening-pool input and result schema

The pool root is an object with `synthetic: true`, a rankable `records` array,
and expected labels. Every record has:

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | Stable synthetic record identifier. |
| `relevant` | boolean | Gold relevance label. |
| `screen_score` | number | Offline ranking score in `[0, 1]`; larger ranks first. |
| `predicted_relevant` | boolean | Gold binary screening decision for confusion-matrix checks. |
| `title` | string | Explicitly synthetic title, not a real citation. |

The binary confusion counts are `TP` (true/true), `FP` (false/true), `TN`
(false/false), and `FN` (true/false), where the first state is `relevant` and the
second is `predicted_relevant`. Compute:

- Precision `P = TP / (TP + FP)`; recall `R = TP / (TP + FN)`.
- `F2 = 5PR / (4P + R)` and `F3 = 10PR / (9P + R)` (zero when denominator is
  zero). These are binary label metrics and do not depend on row ordering.
- `NNR = TN / N`, the fraction of all records that are true negatives. This
  explicit convention avoids conflating NNR with recall or specificity.
- `WSS@95% = TN_until_recall / N`: sort all rows by descending `screen_score`
  (ties broken by ascending `id`), walk until at least 95% of all relevant rows
  have been encountered, and count true negatives encountered through that
  stopping rank. Divide by the full pool size. The walk may pass records whose
  binary `predicted_relevant` is false; ranking and binary screening are separate
  evaluations. This check uses original held-out labels only on the host.

A harness should independently recompute confusion counts and all metrics rather
than trusting any expected values supplied by the system under test. Report
zero-division cases explicitly instead of converting them to perfect scores.
The fixture includes 20 relevant and 10 irrelevant records so that one false
negative still permits exactly 95% binary recall.
