# SQL and deterministic review contract v1

## Scope

This contract governs one atomic evidence record. The review model may identify findings and supply boolean checklist inputs, quoted evidence, and locators. **Only checklist code computes `c_seq`, `c_val`, `c_cite`, `c_comp`, and `S_rev`.** Ignore any numeric component or admission score emitted by a model.

Use the extraction JSON, frozen field/applicability rules, source manifest, and whitespace-normalized parsed materials as inputs. Preserve a machine-readable checklist evaluation for every calculation. Exact rational arithmetic is preferred; round only a display copy to four decimal places, with half-up rounding. Do not round before the admission comparison.

## State machine

```text
new draft/correction ──> pending
pending ──gate passes after independent review──> verified
pending ──fatal identity/source defect OR failed gate after round 3──> rejected
verified ──material edit, source change, or invalidated check──> pending
rejected ──new authorized evidence or protocol amendment──> pending
```

There is no direct `rejected → verified` transition and no manual state override. A return from `rejected` starts a fresh review round under an explicit reopening reason. A verified record whose score or evidence changes returns to `pending` before recompilation. Every transition stores record ID, prior/new state, draft hash, contract version, checklist hash, reason codes, actor, and timestamp.

Only `verified` rows enter admitted evidence tables. Keep `pending` and `rejected` rows in review/staging storage so that exclusions and failures remain auditable. State alone is insufficient for admission: the compiler recomputes every predicate below.

## Review-round contract

`submit_review_verdict(record_id, verdict, reviewer, ..., round_number=None, max_rounds=3)` implements the T4 loop. `max_rounds` must be at least 1, and an explicit `round_number` must be at least 1.

```text
requested == verified and gate passes        -> verified, needs_retry = False
requested == rejected                        -> rejected, needs_retry = False
requested == verified, gate fails, no round  -> rejected, needs_retry = False  (single-shot Step 1 compatibility)
requested == verified, gate fails, round < max_rounds -> pending,  needs_retry = True
requested == verified, gate fails, round >= max_rounds -> rejected, needs_retry = False
```

Every call is written to `review_logs`. A retained `pending` round records `verdict = 'pending'`, `quote_gate_passed = 0`, and `feedback_json` containing `reasons`, `requested_verdict`, `quote_similarity`, `round_number`, `max_rounds`, and `needs_retry = true`, so intermediate failures remain auditable even though `paper_entity_records.status` stays `pending`. The returned object always includes `status`, `verdict`, `accepted`, `needs_retry`, `round_number`, and `max_rounds` alongside the review id, gate, and rubric scores.

A caller that disables the loop (`enable_review_loop = false`) invokes `submit_review_verdict(..., round_number=1, max_rounds=1)`: the first failed verification is rejected immediately. A passing record is admitted on any round.

## Draft revision and supersession

`write_pending_record(record, paper_text, contract, ..., record_id=None, supersedes_record_id=None)` scores and upserts a staged record. The target id is `record_id`, else `record["record_id"]`, else a deterministic content hash. Passing the existing `record_id` on rounds 2..n updates that exact pending row through `ON CONFLICT(record_id) DO UPDATE` and replaces its components and evidence, so stale drafts do not accumulate.

When `supersedes_record_id` names a different row that is still `pending`, the same transaction marks the old row `status = 'rejected'` with `verdict_reason = 'superseded by <target record_id>'`. A missing or already-decided row is left untouched. This is a housekeeping rejection, not an admission decision; the replacement row still passes the normal review gate.

## Flat exports

`export_run_outputs(db_path, export_dir, include_rejected=True)` writes UTF-8, LF-terminated, atomically replaced T5 artifacts: `verified_records.csv` (verified rows only), `all_records.csv` and `experiment_records.csv` (all rows, or non-rejected rows when `include_rejected=False`), `results.json`, and `qa_report.md`. The JSON and QA report record per-status counts, `S_rev` mean/min/max, component breakdowns, rejection reasons, and the canonical peptide cluster count. Exports read the committed database only and never mutate evidence.

## Stored review fields

The following logical columns are required in review storage; physical table partitioning is an implementation choice.

```sql
review_state TEXT NOT NULL
  CHECK (review_state IN ('pending', 'verified', 'rejected')),
review_round INTEGER NOT NULL CHECK (review_round BETWEEN 1 AND 3),
c_seq REAL NOT NULL CHECK (c_seq BETWEEN 0.0 AND 1.0),
c_val REAL NOT NULL CHECK (c_val BETWEEN 0.0 AND 1.0),
c_cite REAL NOT NULL CHECK (c_cite BETWEEN 0.0 AND 1.0),
c_comp REAL NOT NULL CHECK (c_comp BETWEEN 0.0 AND 1.0),
s_rev REAL NOT NULL CHECK (s_rev BETWEEN 0.0 AND 1.0),
checklist_json TEXT NOT NULL,
contract_version TEXT NOT NULL,
draft_hash TEXT NOT NULL
```

The REAL columns hold deterministic code output for portability; they are never model estimates. `checklist_json` is authoritative for recomputation. Database migrations and exports verify that stored numeric values match a fresh calculation.

## Common predicates

For checklist code, `present(x)` means a non-empty, schema-valid value other than `not_reported` or `unclear`. Numeric zero and `false` are present values. `none` is present only where its definition and field enum allow an explicit absence. Database NULL means N/A and passes only when a frozen applicability rule evaluates true; otherwise it fails the relevant check.

`quote_match(snippet, material)` is true only when the non-empty snippet occurs verbatim after the parser's documented whitespace normalization in the identified source material. This tests text presence. The independent reviewer's boolean `supports` input must additionally confirm that the passage supports the field being checked.

## Exact component rubrics

### `c_seq` — sequence identity and provenance

Implemented deterministically by `_score_sequence` in `scripts/db_compiler.py`:

- **1.00 — complete:** `sequence_status` is `"explicit"` (not `partial`, `not_reported`, or `backtrace_required`), `sequence_normalized` matches `^[ACDEFGHIKLMNPQRSTVWY]+$` within contract length bounds, modifications are allowed by the contract (if constrained), and the core residue sequence matches `quote_snippet`.
- **0.50 — partial or unquoted:** `sequence_status == "partial"` with the disclosed fragment present in `quote_snippet` or `paper_text`, **or** a valid explicit core sequence occurs in `paper_text` but was omitted from `quote_snippet`.
- **0.00 — otherwise:** includes `not_reported`, `backtrace_required`, invalid characters or out-of-bounds length, undeclared modifications, or absence from both `quote_snippet` and `paper_text`.

### `c_val` — value, operator, and canonical unit consistency

Implemented deterministically by `_score_value` in `scripts/db_compiler.py`:

- **1.00 — canonical & grounded:** `value_op` is allowed by the contract, the numeric value or range parses cleanly, `metric_unit` matches the contract's `canonical_unit` (or `allow_unitless` when permitted), and the printed number/range occurs in `quote_snippet` or `paper_text`.
- **0.50 — needs canonical conversion or citation:** `metric_unit` is dimensionally convertible to the contract `canonical_unit` (e.g., `nM` when the contract specifies `μM`, prompting a retry with targeted conversion factor feedback), an uncontracted metric appears when metrics are constrained, or a canonically formatted number was not located in `quote_snippet` / `paper_text`.
- **0.00 — invalid or ungrounded:** disallowed `value_op`, unparseable value, missing required unit, or non-convertible unit.

### `c_cite` — source traceability (`k / 3` gatekeeper)

Implemented deterministically by `_score_citation` in `scripts/db_compiler.py` (`count / 3`, rounded to 4 decimals, over three equal checks):

1. **Identity match:** declared `paper_id`, `pmid`, `doi`, or `pmcid` matches the active sandbox paper identity.
2. **Verbatim quote match:** non-empty `quote_snippet` achieves normalized similarity `>= contract.quote_threshold` (default `0.90`) against `paper_text`.
3. **Entity + value co-presence:** normalized peptide/entity tokens and the reported numeric value occur in `paper_text` (or `quote_snippet` for value).

### `c_comp` — contextual completeness

Implemented deterministically by `_score_components` in `scripts/db_compiler.py` over the frozen contract's declared `core_conditions` list:

- **1** for each condition that either holds a substantive, schema-valid value (including allowed explicit `none`) **or** is explicitly marked `not_reported` (verified absent in the source paper, not penalized as an extraction omission).
- **0** for `unclear`, empty values, `NULL`, or omitted conditions.

```text
c_comp = (filled_count + not_reported_count) / len(core_conditions)
```

(If a minimal contract declares no `core_conditions`, `c_comp = 1.0`.)

## Score and admission gate

For every record, compute exactly:

```text
S_rev = 0.35*c_seq + 0.30*c_val + 0.20*c_cite + 0.15*c_comp
```

A record is admissible to `verified` **if and only if all predicates hold**:

```text
S_rev >= min_s_rev       (default 0.90; avoids the 0.85 zero-completeness loophole)
AND c_seq == 1.0
AND c_val == 1.0
AND c_comp >= min_c_comp (default 0.50)
AND review_round <= 3
```

When a record fails admission with `c_seq >= 0.5` and `S_rev >= 0.5` before round 3, `score_record` returns `next_action = "retry_targeted"` with atomic checklist feedback; fatal defects or round 3 failures transition to `rejected` quarantine.

## Compiler enforcement

Before committing an admitted row, `scripts/db_compiler.py` independently verifies the frozen contract version, review provenance, checklist hash, state history, component calculations, score, and all admission predicates. It rejects model-supplied overrides and stale draft hashes. A database transaction is all-or-nothing for a declared build; export files derive from that committed transaction.

An admission threshold or rubric change is a new review-contract version. Recompute affected records under the new version; never silently mix score definitions within a release.
