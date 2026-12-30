# ADR 0001 — ASR backend: faster-whisper (CTranslate2) as default

- **Status**: Proposed (closes in Phase 1)
- **Date**: 2026-10-30
- **Deciders**: ML Eng (owner), Infra
- **Related**: ADR-0003

## Context

We need word-level timestamps, streaming-friendly latency, and CPU+GPU support. The three
real options are `openai-whisper` (PyTorch), `faster-whisper` (CTranslate2), and
`transformers` Whisper with a custom KV-cache loop.

## Options

| Option | Word timestamps | Latency / memory | Verdict |
|---|---|---|---|
| `openai-whisper` | DTW cross-attention | Slowest; no batching; heavy VRAM | Fallback only |
| `faster-whisper` | native, word-level | 3–4× faster, int8, batched pipeline | **Default** |
| HF `transformers` | via `return_timestamps="word"` | Fast enough, but we hand-roll the streaming loop (more code to own) | Rejected as default |

## Decision

`faster-whisper` is the default backend; `openai-whisper` remains a CI-verified fallback
guarded by a golden-fixture parity test.

## What closes this ADR

Measured on the Phase 1 harness (`scripts/bench_asr_backend.py`): RTF, VRAM, and
**word-timestamp error rate** for both backends on the same 10 files. If timestamp
divergence exceeds the alignment tolerance used by ADR-0002, the fallback is promoted for
the diarization path only.

## Consequences

- CTranslate2 model conversion must be pinned per release; whisper model hashes recorded
  in `REPRODUCIBILITY.md`.
- Batched inference changes the latency/throughput shape — see ADR-0003 and §3 of DESIGN.md.
- We must state loudly in the README that word timestamps are model-derived and not
  human-verified.
