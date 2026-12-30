# ADR 0004 — Storage and search: SQLite FTS5 for dev/demo, Postgres + pgvector for prod

- **Status**: Proposed (closes in Phase 3)
- **Date**: 2026-10-30

## Context

Deliverable #1 is `make demo` working from a clean clone. That argues for zero external
dependencies. Deliverable #4 is a real API with filters and hybrid retrieval, and DESIGN.md
§6 describes a scaling path. Serving both with one conflation usually produces a demo that
lies about production behaviour.

## Options

| Option | Demo friction | Hybrid search | Ops surface |
|---|---|---|---|
| SQLite FTS5 only | None | BM25 only (no dense) | Zero |
| Postgres + pgvector only | Requires compose | Yes | DB to run and tune |
| **Both behind one interface** | None | Yes (prod), BM25 (demo) | Two code paths to test |

## Decision

One `Store` and one `SearchBackend` protocol; SQLite is the default profile, Postgres is
opt-in via `STORE_BACKEND=postgres`. Dense retrieval in the SQLite profile uses an
in-process vector index (numpy brute force) over the same embedding cache, so the *fusion*
logic is identical in both profiles and only the index differs. RRF (k=60) is shared code.

## What closes this ADR

- Retrieval quality: nDCG@10 / MRR on a ≥50-query hand-labelled set, for BM25-only,
  dense-only, and RRF — in both profiles, asserting parity within a documented tolerance.
- Write throughput at 50 concurrent streams (segments/s) on both backends.
- Filter pushdown correctness: every filter (speaker, time range, topic, session) tested
  against both implementations, not just the default one.

## Consequences

- Two backends means every query needs a conformance test suite. Budget for it in Phase 3.
- Embedding model choice becomes a versioned artifact; changing it requires a reindex
  migration and invalidates the retrieval numbers in `BENCHMARKS.md`.
