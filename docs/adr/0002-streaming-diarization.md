# ADR 0002 — Streaming diarization: online clustering + periodic reconciliation

- **Status**: Proposed (closes in Phase 2)
- **Date**: 2026-10-30
- **Related**: ADR-0001

## Context

`pyannote/speaker-diarization-3.1` is a **file-mode, offline** pipeline. It expects the
whole recording and performs global clustering. Our product promise is a speaker-labelled
segment within ~3 s. These two facts are in direct tension and cannot both be satisfied
trivially.

## Options

| Strategy | Latency to first labelled speaker | DER | Complexity |
|---|---|---|---|
| A. Re-diarize rolling 60 s buffer every 10 s | 10–15 s | Good | Low |
| B. Online embeddings + incremental agglomerative clustering | ~1–2 s | Worse (no global view, order-sensitive) | Medium |
| C. **B + periodic reconciliation of a 120 s buffer** | ~1–2 s | Approaches A | Medium-high, needs ID remap protocol |

## Decision

**Option C.** Online path (B) produces the live labels; a reconciliation pass re-diarizes
the trailing 120 s every 30 s (or on endpoint of a long turn) and emits `remap` events.
Speaker IDs are append-only: a merged cluster keeps the older ID, the newer one is retired
and never reissued. The transcript store keeps a `speaker_alias` table so history stays
queryable after remaps.

## What closes this ADR

Phase 2 harness on AMI/VoxConverse subsets plus a 2-speaker fixture:

1. DER for streaming-live labels vs. post-reconciliation labels vs. offline pyannote.
2. **Remap churn**: mean number of label changes a client sees per 10 min of audio. A
   design that is accurate but flips labels constantly is unusable.
3. Latency of the reconciliation pass on a 120 s buffer.

## Consequences

- Live labels are explicitly **provisional**; the UI must render them as such.
- The aligner must tolerate a segment's speaker changing after the fact.
- Misidentification risk is a privacy/ethics issue, not only an accuracy one — carried into
  `LIMITATIONS.md`.
