# ADR 0003 — Two-tier decode: fast interim model, large final model, LocalAgreement-2 gating

- **Status**: Proposed (closes in Phase 1)
- **Date**: 2026-10-30
- **Related**: ADR-0001

## Context

A single-model sliding-window design re-decodes `window/hop` seconds of audio per second of
wall time (12 s / 0.5 s = 24×). Section 3 of DESIGN.md shows this caps a single L4 at ~2–3
concurrent streams. Naive fixed-window decoding also produces text that visibly rewrites
itself, which reads as a bug to users.

## Options

| Option | Interim p95 | Quality | Cost |
|---|---|---|---|
| Single large model, fixed window | Fails 1 s target | Best text | 24× audio per wall-s |
| Single small model everywhere | Meets target | Finals degraded | 1× |
| **Small model interim + large model final, agreement-gated** | Meets target | Finals unchanged | ~10× on interim path |

## Decision

Hybrid. Interim uses `distil-whisper`-class or `small` int8 on a 5 s trailing window at
500 ms hop, published only up to the longest common prefix of the last two hypotheses
("LocalAgreement-2"). Finals use the configured large model on the endpointed segment and
are the **only** text that enters the store, the search index, or DSPy.

## What closes this ADR

1. Interim p95 on the L4 harness, ≥200 segments.
2. **Final-text invariance**: finals from the hybrid path are byte-identical to finals from
   a large-only path on the same audio (this is the safety property; if it fails, the
   interim state is leaking into finals and the build is broken).
3. WER of interim text at publication time vs. final (expected gap; report it, don't hide it).

## Consequences

- Users see worse-then-better text. This is normal and must be documented in the README.
- Two model sets to download; the CPU profile may collapse to one model to keep the image small.
- LocalAgreement-2 requires a token-level diff utility, owned and property-tested.
