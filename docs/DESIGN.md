# DESIGN — Real-Time Speech Intelligence System

> **Phase 0 deliverable.** Status: **awaiting approval**. Nothing in this document is a
> measured result. Every number is either (a) a *budget allocation* derived from stated
> assumptions, or (b) a *placeholder* to be replaced by Phase 1 measurements. The
> arithmetic is shown so you can attack the assumptions rather than the conclusion.

---

## 0. Assumptions

Stated up front; each is cheap to falsify, expensive to discover late.

| # | Assumption | If wrong, the cost is |
|---|---|---|
| A1 | Single **NVIDIA L4 (24 GB)** is the reference "mid-range GPU" for every latency number; RTX 4090 / A10G numbers reported as a secondary column | Latency budget and capacity table shift ~2–2.5×; conclusions on concurrency change |
| A2 | Client sends **16 kHz mono PCM16, 20 ms frames** over WebSocket; browsers resample in an AudioWorklet | Need server-side resampling of WebM/Opus; adds ~30 ms and a codec path |
| A3 | Conversational audio: **2–6 speakers**, 60–90 % speech duty cycle, 5–60 min sessions | 1:1 calls simplify diarization; 10+ speaker panels break incremental clustering |
| A4 | Hugging Face token available and pyannote gated terms accepted by the user at setup time | No diarization in file mode; forces a non-gated fallback (worse DER) |
| A5 | LM access via API key (hosted) **and** local vLLM/Ollama for the ablation | DSPy ablation collapses to one provider; §4.7 becomes single-point |
| A6 | Audio may contain PII; default retention is off | If retention is required by the use case, storage schema and SECURITY.md change materially |
| A7 | No requirement for on-device / browser-only inference | Would invalidate the Python serving story entirely |
| A8 | Nigerian-accent study runs at **small scale** (≈2–10 h per language) on rented GPU time; not a full fine-tune campaign | A real fine-tune campaign needs a budget conversation before Phase 5 |
| A9 | English is the primary market language; multilingual is a *study*, not a served default | Language-ID routing would move from Phase 5 into the hot path |

---

## 1. Component topology

```mermaid
flowchart LR
  C["Client<br/>browser mic / WAV upload"] -->|"PCM16 20 ms binary"| GW["WS Gateway<br/>auth · limits · session"]
  GW --> RB[("Per-session<br/>ring buffer")]
  RB --> VAD["Silero VAD<br/>hysteresis + endpointing"]
  VAD --> CH["Chunker<br/>hop 500 ms · window 10–20 s"]
  CH -->|"fast window 5 s"| FA["Interim ASR<br/>distil/small · int8"]
  CH -->|"final window 12 s"| FB["Final ASR<br/>large-v3 · int8_float16"]
  FA --> LA["LocalAgreement-2<br/>stable-prefix rule"]
  LA -->|"partial"| GW
  RB --> DZ["Diarizer<br/>pyannote 3.1 · file mode"]
  RB --> ON["Online embedder +<br/>incremental clusterer"]
  DZ --> RC["Reconciler<br/>stable-ID remap"]
  ON --> AL["Word→speaker aligner<br/>midpoint + overlap rules"]
  FB --> AL
  RC --> AL
  AL -->|"final segment"| GW
  AL --> TS[("Transcript store<br/>SQLite/PG + FTS")]
  TS --> IDX[("Hybrid index<br/>BM25 ∥ pgvector · RRF")]
  TS --> Q[["Intelligence queue<br/>Redis / in-proc"]]
  Q --> DP["DSPy worker<br/>map-reduce · Refine"]
  DP --> TS
  TS --> API["REST API<br/>sessions · search · intel"]
  IDX --> API
  AL -.->|"metrics · traces"| OBS["Prometheus · OTel"]
  DP -.-> OBS
```

**Boundaries and why they are where they are**

| Boundary | Transport | Reason |
|---|---|---|
| Client → Gateway | WebSocket binary + JSON control | Lowest-friction browser path; no codec server needed |
| Gateway → pipeline | in-process asyncio queue per session | Session isolation, per-session backpressure accounting |
| Pipeline → ASR | bounded queue → worker pool (thread/process) | CTranslate2 releases the GIL but is blocking; keeps the event loop responsive |
| ASR → diarization | shared ring buffer, read-only views | Diarization needs raw audio, not transcripts; avoids copying 12 s windows |
| Pipeline → DSPy | Redis (prod) / in-proc (dev) queue | Must survive API restarts; LM latency must never touch the audio path |
| Store → search | same DB in dev (FTS5), split in prod (PG + pgvector) | One-box demo vs. production isolation, one interface |

---

## 2. Camera-ready latency budget (targets, with arithmetic)

Reference: A1 (L4), A2/A3 (duty cycle 0.7), warm models, p95.

### 2.1 Final segment path — target ≤ 3.0 s

| Stage | Budget (p95) | Basis |
|---|---|---|
| Endpoint detection (min-silence) | 0.50 s | Silero hysteresis config, by design |
| Hop alignment (wait for next 500 ms boundary) | 0.25 s | Expected 0.5 hop / 2 |
| Final ASR decode, 12 s window, RTF 0.10 | 1.20 s | **assumption** → measured in Phase 1 |
| Diarization/reconcile + word alignment | 0.20 s | CPU-side matching + cached embeddings |
| Emit + store + index | 0.10 s | Single-row write + FTS insert |
| **Total** | **2.25 s** | Margin **0.75 s** |

Tolerance: the budget holds while `RTF_final ≤ 0.16` for a 12 s window. Beyond that the
3 s p95 promise fails and must be renegotiated or fixed with a shorter window (accuracy
cost) or a smaller model (accuracy cost). Both are measurable in Phase 1; neither is free.

### 2.2 Interim transcript path — target ≤ 1.0 s

| Stage | Budget (p95) | Basis |
|---|---|---|
| Hop wait | 0.50 s | decode cadence |
| Interim decode, 5 s window, RTF 0.03 | 0.15 s | **assumption** → measured in Phase 1 |
| LocalAgreement-2 stability check + emit | 0.05 s | prefix diff, O(tokens) |
| **Total** | **0.70 s** | Margin **0.30 s** |

Breaks when `hop + 5·RTF_fast > 1.0`, i.e. the fast model must stay under ~RTF 0.07 at a
500 ms hop. A 250 ms hop buys headroom but doubles GPU work — see §4.

### 2.3 Why this is a **two-tier** ASR design

Decoding the full 12 s window every 500 ms on the interim path costs `12 / 0.5 = 24×` the
audio per wall-second — structurally unaffordable. The interim path therefore decodes a
short trailing window with a small model, and **only the final path uses large-v3**. The
consequence is accepted: interim transcripts are visibly worse than finals (that is
normal for every production dictation product), and we must prove the final path never
inherits interim text. LocalAgreement-2 governs *when* to publish, not *what* the final is.

---

## 3. Capacity: where the design actually breaks

GPU-seconds consumed per wall-second, per stream:

```
final path   : (12 s × RTF_final) / (segment_duration ≈ 10 s)   = 1.2 × RTF_final
interim path : ( 5 s × RTF_fast ) / hop 0.5 s                    = 10  × RTF_fast
                                                        ─────────────────────────
                                    GPU-s per wall-s    = 1.2·RTF_final + 10·RTF_fast
```

With `RTF_final = 0.10`, `RTF_fast = 0.03`: **0.42 GPU-s per wall-s → ≈ 2.4 concurrent
streams per L4.** That is the honest number and it directly contradicts the naive reading
of "50 concurrent streams" in a benchmark table.

Three levers, in order of preference:

1. **Batch the hop-boundary decodes** (CTranslate2 `BatchedInferencePipeline`). Amortized
   RTF per stream drops roughly to 0.02–0.03 in throughput mode; 50 streams become
   plausible *at the cost of tail latency* — which is exactly the p95/p99 trade-off §6
   requires us to measure, not assume.
2. **Decode less**: interim only while speech is active (VAD gate), final on non-overlapping
   blocks instead of sliding windows; cache encoder states where the backend allows it.
3. **Smaller models on the interim path** (distil-small → distil-tiny) with a measured WER
   delta on the *final* output, which must remain unchanged.

**Decision**: ship single-stream-optimal by default; ship batching behind
`ASR_BATCH_SIZE > 1`; report 1 / 10 / 50 streams as three separate operating points with
their own p99 and their own WER. Do not average them into one headline.

---

## 4. Concurrency model

- **asyncio** owns sockets, queues, and session state. No blocking call on the loop.
- **Thread pool** (`anyio.to_thread` / `run_in_executor`) for CTranslate2 and pyannote:
  both are blocking C/C++ with GIL release, so threads give real parallelism without
  process-fork model copies.
- **Process pool** only for genuinely CPU-bound pure-Python (metric computation, text
  normalization over large batches) and for ffmpeg when the file is long.
- **GPU admission control**: a single semaphore sized to the batch capacity; a stream that
  cannot get a slot receives `partial` events with `degraded: true` rather than silent
  stalls. Silent stalls are the worst failure mode in a real-time product.
- **Queues**: bounded, size 8. Interim audio: drop-oldest (stale audio is worthless).
  Final audio: block with a 5 s timeout, then emit an error event and close the segment
  with `truncated: true`. Never drop final audio silently.
- **Backpressure surfaced to the client**: `queue_depth` and `dropped_frames` in every
  control heartbeat, plus a Prometheus gauge per session.

---

## 5. Failure modes

| Failure | Detection | Mitigation |
|---|---|---|
| Client disconnect mid-utterance | WS close during active VAD | Flush partial buffer through final ASR, persist segment with `complete: false` |
| Prolonged silence | VAD idle > 60 s | Emit heartbeat, no empty segments, no LM calls |
| Clipping / DC offset | Peak ≥ 0.99 or mean ≈ 0 | Flag `audio_quality: clipped`, warn client, do not silently "fix" |
| Overlapping speech | Diarizer overlap region | `overlap: true`, confidence < 1, aligner picks max-overlap speaker and records ambiguity |
| GPU OOM | CUDA exception | Shed to CPU int8 backend for that segment, mark `degraded`, alert |
| LM timeout | 20 s per call | Retry once, then emit `intel: unavailable` with a deterministic extractive fallback (no hallucination) |
| Model download / gated 403 | Startup probe | Fail fast with a remediation message naming `huggingface-cli login` and the pyannote terms URL |
| Clock drift (audio vs wall) | Compare monotonic offsets per session | All timestamps derive from sample count, never `time.time()` |

---

## 6. Scaling path (described, not built)

`Redis Streams` → independent ASR / diarization / intelligence worker groups → Triton or
Ray Serve for model hosting → sticky session routing at the gateway (session state stays
local; the ring buffer is the only thing that must be affinity-routed) → multi-GPU
sharding by session hash. Persistence moves from SQLite to Postgres + pgvector. The
`Store` and `SearchBackend` interfaces exist in Phase 3 precisely so this swap is a
config change, not a rewrite.

---

## 7. Repo tree

```
real-time-speech-intelligence-system/
├── README.md                        # badge row, pitch, quickstart, benchmark tables, roadmap
├── LICENSE                          # MIT (code); model/dataset terms in docs/THIRD_PARTY.md
├── pyproject.toml                   # uv-managed deps, ruff/mypy/pytest config, entry points
├── uv.lock                          # pinned, reproducible
├── Makefile                         # demo | eval | bench | test | lint | typecheck | docs
├── docker-compose.yml               # api · worker · redis · postgres (+ optional ollama)
├── Dockerfile                       # multi-stage CPU
├── Dockerfile.cuda                  # multi-stage CUDA 12.x
├── .env.example                     # HF_TOKEN, LM keys, backend selection
├── .pre-commit-config.yaml          # ruff · ruff-format · mypy · trailing-whitespace
├── configs/
│   ├── base.yaml                    # shared defaults, no magic constants in code
│   ├── dev.yaml                     # tiny models, no GPU, sqlite
│   ├── cpu.yaml                     # int8, small window
│   ├── gpu.yaml                     # large-v3 fp16, batch > 1
│   └── test.yaml                    # deterministic, seeded, fake LM
├── src/rt_speech/
│   ├── config.py                    # Pydantic Settings, YAML merge, env override
│   ├── logging.py                   # structured JSON, session/stream contextvars
│   ├── types.py                     # versioned Pydantic transcript schema (source of truth)
│   ├── errors.py                    # typed exception hierarchy → API error mapping
│   ├── audio/
│   │   ├── frames.py                # PCM16 framing, ring buffer, monotonic sample clock
│   │   ├── vad.py                   # Silero ONNX + hysteresis state machine
│   │   ├── chunker.py               # hop/window slicing, endpointing
│   │   ├── resample.py              # polyphase resample (soxr) for file ingest
│   │   └── augment.py               # SNR mixing · RIR convolution · 8 kHz μ-law · Opus
│   ├── asr/
│   │   ├── base.py                  # ASRBackend protocol + WordTiming contract
│   │   ├── faster_whisper.py        # default backend, batched, int8/fp16
│   │   ├── torch_whisper.py         # fallback, verified against golden fixtures
│   │   ├── streaming.py             # LocalAgreement-2, segment lifecycle, dedupe
│   │   └── alignment.py             # forced alignment fallback when backend lacks word ts
│   ├── diarization/
│   │   ├── base.py                  # EmbeddingModel/Diarizer protocols, cosine math
│   │   ├── embedding.py             # pyannote/embedding (gated) + spectral baseline
│   │   ├── online.py                # incremental nearest-centroid clustering
│   │   ├── reconcile.py             # complete-linkage pass + remap protocol
│   │   ├── aligner.py               # word→speaker midpoint rules, segment grouping
│   │   ├── offline.py               # windowed, model-free diarization baseline
│   │   ├── pyannote_backend.py      # file-mode pipeline, overlap marking
│   │   └── tagger.py                # session glue: embed → assign → remember → repair
│   ├── pipeline/
│   │   ├── session.py               # lifecycle, timeouts, drain, resume
│   │   ├── orchestrator.py          # stage wiring, admission control, degraded modes
│   │   ├── queues.py                # bounded queues + explicit drop/block policy
│   │   └── events.py                # server→client event schema (versioned)
│   ├── intelligence/
│   │   ├── signatures.py            # DSPy Signatures with Pydantic outputs
│   │   ├── program.py               # SpeechIntelligenceProgram, map-reduce, Refine
│   │   ├── metrics.py               # grounding, P/R/F1, JSON validity, LLM-judge
│   │   ├── compile.py               # MIPROv2 / BootstrapFewShot runs + artifact manifest
│   │   ├── cache.py                 # (transcript_hash, program_version) → result
│   │   └── worker.py                # async consumer, timeout, fallback
│   ├── store/
│   │   ├── models.py                # ORM / row mapping
│   │   ├── base.py                  # Store protocol
│   │   ├── sqlite_store.py          # dev + single-box demo, FTS5
│   │   ├── postgres_store.py        # prod path
│   │   └── search.py                # BM25 ∥ dense, RRF fusion, filters, nDCG harness
│   ├── store/
│   │   ├── base.py                  # TranscriptStore protocol + SearchHit/SessionRecord
│   │   ├── search.py                # FTS query building, RRF fusion, snippets
│   │   ├── embeddings.py            # hashing (offline) + sentence-transformers (semantic)
│   │   ├── sqlite_store.py          # FTS5 + brute-force cosine, single-box deployment
│   │   ├── postgres_store.py        # tsvector + pgvector + HNSW (unverified in CI)
│   │   └── factory.py               # backend selection from config
│   ├── api/
│   │   ├── app.py                   # FastAPI factory, lifespan, store ownership
│   │   ├── rest.py                  # ingest · list · transcript · search · delete
│   │   ├── ws.py                    # streaming endpoint, persists on close
│   │   ├── auth.py                  # API keys + sliding-window rate limit
│   │   ├── schemas.py               # HTTP wire models (distinct from storage schema)
│   │   └── ...
│   ├── obs/
│   │   ├── metrics.py               # RTF, latency histograms, queue depth, canary WER/DER
│   │   └── tracing.py               # OTel spans across ingest → ASR → diar → extract
│   └── eval/
│       ├── wer.py                   # jiwer + normalizers (default, Nigerian English)
│       ├── der.py                   # pyannote.metrics, collar, overlap variants
│       ├── latency.py               # RTF, TTFP, TTF, p50/95/99, concurrency sweeps
│       ├── retrieval.py             # nDCG@10 / MRR
│       ├── dspy_eval.py             # programmatic + judge, before/after compile
│       ├── stats.py                 # bootstrap CIs, paired tests, effect sizes
│       └── report.py                # renders docs/BENCHMARKS.md from run artifacts
├── tests/
│   ├── unit/                        # per-module, no models
│   ├── property/                    # Hypothesis: aligner, chunker, ring buffer, remap
│   ├── integration/                 # end-to-end WS with fixture WAV, fake LM
│   ├── regression/                  # pinned metric values on golden set
│   └── fixtures/                    # 2-speaker WAV, noisy variants, gold transcripts
├── scripts/
│   ├── download_data.py             # AMI · VoxConverse · FLEURS · Common Voice · AfriSpeech
│   ├── make_fixtures.py             # deterministic augmentation for tests
│   ├── bench_streaming.py           # concurrency sweep → latency artifacts
│   └── check_licenses.py            # THIRD_PARTY.md drift check in CI
├── web/
│   ├── index.html                   # live transcript, speaker colours, summary panel
│   ├── app.js                       # WS client, reconnect, partial rendering
│   ├── recorder-worklet.js          # 16 kHz PCM16 capture + resample
│   └── styles.css
├── notebooks/
│   └── error_analysis.ipynb         # outline + real analysis on saved artifacts
├── docs/
│   ├── DESIGN.md                    # this file
│   ├── BENCHMARKS.md                # tables; TBD until scripts run
│   ├── LIMITATIONS.md               # accent bias, misidentification, deployment exclusions
│   ├── SECURITY.md                  # threat model, auth, retention, PII
│   ├── MODEL_AND_DATA_CARD.md       # intended use, training data lineage, eval slices
│   ├── THIRD_PARTY.md               # every model + dataset license, commercial status
│   ├── REPRODUCIBILITY.md           # hardware, seeds, commands, artifact hashes
│   └── adr/
│       ├── 0001-asr-backend.md
│       ├── 0002-streaming-diarization.md
│       ├── 0003-two-tier-streaming-decode.md
│       ├── 0004-store-and-search.md
│       └── 0005-lm-provider-and-dspy.md
└── .github/workflows/
    ├── ci.yml                       # lint · typecheck · unit · integration · docker · docs
    └── nightly-gpu.yml              # optional GPU bench, artifact upload
```

---

## 8. Wire protocol (draft v1)

Client → server (binary): raw PCM16 LE mono, 16 kHz, 20 ms (640 bytes) per frame.
Client → server (text JSON): `{"type":"start","config":{...}}`, `{"type":"stop"}`.
Server → client (text JSON), each with `session_id`, `seq`, `t` (monotonic sample time):

| Event | Payload | When |
|---|---|---|
| `ready` | negotiated config, model ids, versions | after `start` |
| `partial` | `text`, `stable_prefix`, `segment_id` | stable prefix growth |
| `final` | `segment_id`, `text`, `words[]`, `speaker`, `t_start`, `t_end`, `confidence` | endpoint |
| `remap` | `old_speaker`, `new_speaker`, `segment_ids[]` | reconciliation pass |
| `intel` | `summary`, `action_items[]`, `decisions[]` | after DSPy completes |
| `warning` | `code`, `detail` | clipping, queue shedding, degraded |
| `error` | `code`, `message`, `retryable` | terminal or recoverable |

Versioning: additive only within v1; breaking changes bump `schema_version` in payloads and
`/v1` → `/v2` in routes.

---

## 9. Phase 2 addendum — what changed after building it

Design documents age badly when they are not corrected. These are the deviations from
§3.1–§3.3 that the implementation forced, each with the reason:

1. **`max_segment_ms` now equals `final_window_ms` (12 s).** A 30 s segment would have
   needed a 30 s decode, breaking the budget arithmetic in §2.1. Monologues are split at
   12 s instead; the split is a real boundary and no audio is dropped. Forced-split
   continuations are **not** padded, otherwise the boundary audio would be decoded twice
   and words duplicated.
2. **Reconciliation only merges, never splits.** Merging is safe: a client can apply
   `old → new`. Splitting would require retracting text that has already been rendered and
   attributed, which is a worse product behaviour than a slightly coarse speaker set.
3. **A non-gated baseline (`WindowedDiarizer`) exists.** `make demo`, CI, and the DER
   harness must run without a Hugging Face token. It is reported as `windowed` everywhere
   so it can never be mistaken for pyannote.
4. **DER is implemented in-repo, not only wrapped.** `pyannote.metrics` needs torch; the
   metric needs to run in CI. The implementation applies an optimal speaker mapping (DER
   must be label-invariant), counts overlapping hypothesis frames as confusion, and reports
   both overlap conventions. A `pyannote.metrics` cross-check remains a Phase 5 task.
5. **Live labels are per-segment, not per-word.** Words inside a segment inherit the
   segment's label. Word-level diarization needs turn boundaries inside a segment, which
   the online path does not produce. The offline path (`align_words`) does align per word
   and is what the file-mode transcript uses.

## 10. Phase 3 addendum — storage and API decisions

1. **Upload is a raw body, not multipart.** `POST /v1/sessions` accepts `audio/*` bytes
   directly. Multipart uploads force `python-multipart` on every install and add a parsing
   layer that can lie about size before the limit is enforced. A raw body lets the size check
   happen on bytes we already had to read. Clients set `Content-Type: audio/wav`.
2. **Search lives on the store, not in a service.** BM25 and dense candidates must be
   filtered *identically* before fusion; splitting them across two objects is how one list
   silently ignores a filter the other honours.
3. **SQLite dense retrieval is a full scan.** Correct and fast to ~tens of thousands of
   segments; stated in the README rather than discovered under load. pgvector/HNSW exists
   for the size at which that stops being true.
4. **The hashing embedder is lexical, not semantic.** It is the offline default so retrieval
   works with no model download. `docs/BENCHMARKS.md` reports dense-only retrieval with it as
   a baseline; the README must not call it "semantic search".
5. **Live sessions are persisted on close**, after reconciliation remaps have been applied to
   the in-memory segments, so storage and the client agree about who spoke.
6. **Rate limiting is per process.** Documented in `SECURITY.md` with the Redis path.

## 11. Phase 0 open questions (blocking, ≥1 day of rework each if guessed wrong)

Asked in full at the end of the phase response. Short form: hardware reality (A1),
HF gating (A4), and the intended scale of §7's fine-tune (A8).
