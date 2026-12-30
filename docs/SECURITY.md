# SECURITY

This system stores conversation transcripts, which are among the most sensitive artifacts a
product can hold: they contain names, commitments, and often health or financial detail.
This document states what is implemented, what is assumed, and what is **not** safe.

## Threat model (in scope)

| Threat | Mitigation | Status |
|---|---|---|
| Unauthenticated access to transcripts | API keys on every `/v1` route, constant-time comparison | Implemented |
| Credential stuffing / runaway clients | Per-key sliding-window rate limit (`security.rate_limit_per_minute`) | Implemented, per-process |
| Oversized upload DoS | `security.max_upload_mb`, rejected before decoding | Implemented |
| Unexpected content types | Allow-list of `audio/*`, `application/octet-stream`, `video/webm`, `video/ogg` | Implemented |
| Raw audio retained by accident | `storage.retain_audio` defaults to **false**; audio is not written to disk | Implemented |
| Transcript leakage via logs | Logs carry session ids and timings, never transcript text | Implemented (no text logged) |
| Cross-tenant data access | None — there is no tenancy model | **Not implemented** |
| TLS | Terminate at a proxy; the app speaks plain HTTP | Out of scope, documented |
| Prompt injection via transcript → LLM | Phase 4 concern; extraction must treat transcript as data, never instructions | Pending |

## The default that needs saying out loud

With `security.api_keys: []` the API is **open**. That is deliberate — a clone must run
without ceremony — and it logs a warning on startup:

```
API authentication is disabled (security.api_keys is empty); set
RTSP_SECURITY__API_KEYS before exposing this service
```

Enabling it is one line:

```bash
export RTSP_SECURITY__API_KEYS='["key-one","key-two"]'
```

Any non-empty list turns on authentication for every `/v1` route. There is no partial mode.

## Known weaknesses (stated, not hidden)

1. **Rate limiting is per process.** With `uvicorn --workers 4` the effective limit is 4x the
   configured value. A shared limiter belongs in Redis before any real deployment.
2. **Keys are compared against a list in memory.** No hashing, rotation, expiry, or per-key
   scopes. Appropriate for a demo; not for a multi-tenant service.
3. **No authorization model.** Anyone with a valid key can read and delete any session.
4. **No audit log.** Deletions and reads are not recorded.
5. **WebSocket origin checks are not enforced.** Add an allow-list before exposing a
   browser-facing deployment.
6. **SQLite has no encryption at rest.** Full-disk encryption or Postgres with TDE is the
   operator's responsibility.

## Privacy posture

- Audio is processed in memory. `retain_audio` exists but is off by default and is a
  deliberate, auditable choice.
- `DELETE /v1/sessions/{id}` removes the session, its segments, its turns, and its search
  index entries in one transaction (cascade).
- Transcripts are not sent to any third party by this service. Phase 4 adds LLM calls; when
  it does, `docs/MODEL_AND_DATA_CARD.md` must record exactly what leaves the host.
- Diarization assigns *pseudonymous* labels only (`SPEAKER_00`). It does not identify people,
  and it must not be presented as doing so: misidentification is a real harm.

## Reporting

Open an issue with the `security` label for anything in this document that is wrong, or for
a vulnerability not listed here.
