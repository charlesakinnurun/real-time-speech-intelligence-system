# ADR 0005 — DSPy programs over hand-written prompts; provider-agnostic LM config

- **Status**: Proposed (closes in Phase 4)
- **Date**: 2026-10-30

## Context

Extraction (summary, action items, decisions, Q&A) is the part of the system most likely to
rot. Hand-written prompts drift, cannot be optimised, and have no measurable contract. The
counter-argument is that DSPy adds a dependency, a compilation step, and non-determinism.

## Options

| Option | Optimisable | Testable | Cost |
|---|---|---|---|
| Hand-written prompts + JSON schema | No (manual iteration) | Weakly | Lowest |
| DSPy `Predict` with typed outputs, uncompiled | Marginally | Yes | Low |
| **DSPy + `Refine`/`BestOfN` + MIPROv2 compilation** | Yes | Yes, with reward functions | One-time compile + artifact management |

## Decision

DSPy 3.x, pinned exactly in `pyproject.toml`. Signatures carry Pydantic outputs so invalid
JSON is structurally impossible to return to callers. Ungrounded action items are rejected
by a reward function before they reach the store. Compiled programs are versioned artifacts
with a manifest containing: DSPy version, LM id, dataset hash, metric version, git SHA.

Provider choice stays open (`dspy.LM` from env) **because §4.7 requires an ablation**, not
because provider-swapping is desirable in production.

## What closes this ADR

- Before/after `dspy.Evaluate` on the gold set, with bootstrap CIs, for MIPROv2 vs.
  BootstrapFewShot-with-random-search. If compilation shows no CI-separated improvement,
  we ship the uncompiled program and say so in the README. That is an acceptable outcome.
- Latency and cost per transcript for ≥2 providers.
- ASR-error propagation curve (gold vs. ASR transcripts at matched WER).

## Consequences

- Compilation costs money and time; results must be cached and reproducible by hash.
- Debuggability drops: when output is wrong, the failure is in a compiled program. Mitigate
  with trace logging of every LM call (prompt, response, duration) in `dev` profile only.
- The degraded mode (LM unavailable) must be extractive and deterministic, never a
  plausible-sounding invention.
