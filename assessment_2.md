# Assessment 2 — Where We Are Right Now

> Snapshot as of 2026-05-03, after Iteration-3 work (cache audit, FAQ tier system, RAG/REFERENCE_BLOCK consistency, language rule tightening, doctor-name shortcut). Captures the current architecture, real-call evidence, and the gap between what we have and what one paying customer demands.

---

## 1. System Architecture (Current)

```
                ┌──────────────────────────────────────────────────────────────┐
                │                    LiveKit Cloud (Riyadh)                    │
                │   - SIP / WebRTC ingestion                                   │
                │   - Per-call worker process (job_runner)                     │
                └───────────────┬──────────────────────────────────────────────┘
                                │ audio in
                                ▼
       ┌────────────────────────────────────────────────────────────┐
       │                AgentSession (LiveKit Agents v1.5.6)        │
       │   STT WS  ──▶  Turn Detector  ──▶  on_user_turn_completed  │
       │      ▲                                       │             │
       │      │                                       ▼             │
       │      │                             ┌─────────────────┐     │
       │      │                             │  ROUTING TIER   │     │
       │      │                             │ rag/intent.py   │     │
       │      │                             │ (rules+embed)   │     │
       │      │                             └────────┬────────┘     │
       │      │                                      │              │
       │      │                          ┌───────────┼───────────┐  │
       │      │                          ▼           ▼           ▼  │
       │      │                     canned/      action       knowledge
       │      │                     greeting     state         branch
       │      │                     /thanks/     machine       │      │
       │      │                     bye          (booking/     │      │
       │      │                       │          cancel/       │      │
       │      │                       │          transfer)     │      │
       │      │                       │           │            │      │
       │      │                       │           │            ▼      │
       │      │                       │           │   ┌─────────────┐ │
       │      │                       │           │   │ FAQ MATCHER │ │
       │      │                       │           │   │ rag/faq.py  │ │
       │      │                       │           │   │ HIGH≥0.86   │ │
       │      │                       │           │   │ RULE+0.78   │ │
       │      │                       │           │   │ MED ≥0.75   │ │
       │      │                       │           │   └──────┬──────┘ │
       │      │                       │           │          │        │
       │      │                       │           │          │ MISS   │
       │      │                       │           │          ▼        │
       │      │                       │           │    ┌──────────┐   │
       │      │                       │           │    │   RAG    │   │
       │      │                       │           │    │ Chroma + │   │
       │      │                       │           │    │ Cohere   │   │
       │      │                       │           │    └────┬─────┘   │
       │      │                       │           │         │         │
       │      │                       │           │         ▼         │
       │      │                       │           │   llm_node()      │
       │      │                       │           │   - deep copy ctx │
       │      │                       │           │   - window pin+tail│
       │      │                       │           │   - inject RAG eph│
       │      │                       │           │         │         │
       │      │                       │           │         ▼         │
       │      │                       │           │   ┌──────────┐    │
       │      │                       │           │   │ OpenAI   │    │
       │      │                       │           │   │ gpt-4.1- │    │
       │      │                       │           │   │ nano     │    │
       │      │                       │           │   │ temp=0.3 │    │
       │      │                       │           │   └────┬─────┘    │
       │      │                       │           │        │          │
       │      │                       ▼           ▼        ▼          │
       │      │                   session.say  ┌──────────────────┐   │
       │      │                                │ TTS (gpt-4o-mini-│   │
       │      │                                │ tts, voice=alloy)│   │
       │      │                                └────────┬─────────┘   │
       │      │                                         │              │
       │      └─────────────────────────────────────────┘              │
       │                              audio out (WebRTC)               │
       └────────────────────────────────────────────────────────────────┘
                                │
                                ▼
                    Caller (laptop tester / SIP phone)
```

### Components

| Layer | Component | Role | Notes |
|------|-----------|------|-------|
| Edge | LiveKit Cloud (Riyadh) | Telephony / WebRTC ingress | Working. ~250 ms KSA→OpenAI us-east RTT is the unavoidable network floor. |
| Audio In | Deepgram nova-3 STT (WebSocket) | Speech → text streaming, EN+AR | Per-turn STT delays ~430-600 ms after EOU. |
| Turn detection | Silero VAD + LiveKit MultilingualModel | EOU detection | `eou_delay_ms` consistently ~1100 ms (configured). |
| Routing | `rag/intent.py` (IntentClassifier) | Rules + cosine prototype embedding → bucket | Buckets: greeting/affirm/deny/thanks/farewell/filler (canned), action, knowledge. |
| Action flows | `rag/action_flow.py` (ActionFlowManager) | Deterministic state machines: booking, cancel, transfer | Currently NOT firing — booking intent leaks to knowledge branch (Iteration-3 A is deferred). |
| FAQ matcher | `rag/faq.py` (FaqMatcher) | Tiered semantic-first router | NEW in this iteration. Three tiers: HIGH (0.86) / RULE-backed (0.78) / MEDIUM (0.75). |
| RAG retriever | `rag/retriever.py` (ChromaRetriever) | In-memory cosine, 19 chunks, no rerank | Strategy auto-selected by KB size. KB has 19 chunks → `in_memory_no_rerank`. |
| KB ingest | `rag/ingest.py` + `rag/chunker.py` | Semantic chunking + OpenAI embeddings into ChromaDB | Single source: `data/BioHealth_Hospital_Info.pdf`. |
| LLM | OpenAI `gpt-4.1-nano` via LiveKit OpenAI plugin | Knowledge-branch reasoning | temperature=0.3, max_completion_tokens=80. |
| TTS | OpenAI `gpt-4o-mini-tts` (voice=alloy) | Text → audio streaming | TTS TTFB consistently 1.1-1.6 s. |
| Persistence | Airtable HTTP POST | Booking/cancel records | Wired but unexercised (booking flow not firing). |
| Metrics | `metrics/run_*.json`, `prompt_graph_*.json`, `prefix-cache audit` log lines | Per-turn latency + prefix-cache eligibility | Working. CSV exports available. |

---

## 2. Data Flow — One Knowledge Turn (Real Trace)

Walking through the actual log of `*"Tell me about the doctors you have."*` from the 13:39:55 call:

```
T+0.000  STT final transcript ready                         "Tell me about the doctors you have."
T+0.443  EOU detector fires (eou_delay=1.10s, transc=0.44s)
T+0.510  Intent classifier embeds query, scores buckets    knowledge@0.44 (no clear winner)
T+0.512  Intent verdict: route=knowledge, kind=knowledge
T+0.513  FaqMatcher.match() runs:
              best=hours@0.55                               below MEDIUM (0.75)  → MISS
T+0.520  llm_node() invoked:
              - deep-copies chat_ctx
              - applies pin-head + tail window (no truncation, conv too short)
              - prefix-cache audit logs items=3 (cold)
T+0.522  Retrieval (in_memory_no_rerank, 19 chunks)        latency=2 ms
              - top score < 0.40 inject threshold → NO RAG block injected
T+0.530  llm_node passes ctx_copy to OpenAI plugin
T+1.300  LLM TTFT received (790 ms)                        (tokens streaming)
T+1.330  TTS plugin starts streaming first audio chunks
T+2.480  TTS first audio at user (TTFB 1.18 s)
T+2.480  → user_perceived_ms = 3039 ms
```

So one knowledge turn costs:
- **EOU delay** 1100 ms (VAD config — fixed)
- **Transcription delay** 440 ms (Deepgram)
- **Intent embed** 50-300 ms (cached: 5 ms; cold: 1100 ms)
- **FAQ embed** 5-150 ms (shared cache with intent)
- **LLM TTFT** 800-1200 ms (depends on prefix-cache state)
- **LLM token streaming → TTS handoff** 0-300 ms
- **TTS TTFB** 1100-1600 ms (OpenAI us-east)

**Floor for any knowledge turn that isn't FAQ-shortcutted: ~3.0 seconds.** That's the architectural reality given the network/model choices.

A FAQ shortcut turn skips LLM TTFT + token streaming entirely → ~1.5-2.0 s user-perceived. That's the win we already have.

---

## 3. What Works Today (Reality Check From Last 5 Test Calls)

| Capability | Status | Evidence |
|-----------|--------|----------|
| Bilingual STT (EN/AR) | ✅ | Deepgram nova-3 dispatched per-call by metadata. |
| Turn detection | ✅ | `eou_delay_ms` ~1100 ms consistently across all runs. |
| Canned greeting/thanks/bye | ✅ | TTS-only, no LLM call, `route=canned` confirmed. |
| FAQ shortcut for hours/location/insurance/departments/booking_process/5 doctors/overview | ✅ | `FAQ shortcut HIT | id=...` logged. |
| Doctor first-name lookup ("About Sara" / "Tell me about Ahmed") | ✅ | Doctor strong-rule fast path, sub-2-second answer. |
| MEDIUM tier semantic matching | ✅ | Caught *"Okay. Tell me about yeah. Ahmed."* at 0.78 → `doctor_cardiology`. |
| Tier-aware FAQ logging | ✅ | Every match prints `tier=high|medium|rule_backed|doctor_strong_rule`. |
| KB / RAG / Cohere ingestion pipeline | ✅ | 19 chunks, sub-5 ms retrieval, cosine + optional rerank. |
| Ephemeral RAG injection (no chat-history mutation) | ✅ | `prompt_graph_*.json` proves the prefix is byte-identical for items 0..N-1. |
| Pin-head + tail conversation window | ✅ | Implemented; not exercised yet (calls < 16 turns). |
| LLM warmup / TTS warmup / VAD warmup at prewarm | ✅ | First-turn TTFT no longer cold-paying. |
| Voice-style instructions (numbers spelled, no markdown) | ✅ | Replies sound natural in TTS. |
| Persisted metrics (run_*.json + CSV export) | ✅ | Aggregates publish per-call. |
| Prefix-cache audit log (per-turn drift detection) | ✅ | Distinguishes drift from natural growth (just upgraded). |

## 4. What's Broken / Half-Built

| Issue | Severity | Evidence | Root cause |
|-------|----------|----------|-----------|
| **Action flow never engages** — booking, cancel, transfer all leak to knowledge/LLM. | HIGH | Across 5 test calls, `intent_summary=knowledge` even on *"I want to book"*, *"who can appoint"*. ActionFlowManager never instantiated. | Iteration-3 A explicitly deferred. Intent classifier doesn't reach the action threshold on noisy STT. |
| **OpenAI prefix cache misfires** — `prompt_cached_tokens=0` on most turns. | HIGH | Last run: turns 1, 2, 3, 5, 6 = cached=0. Only turn 4 = 1280. | Audit log proved system prompt is byte-stable (`sys=ed18bbb5ac10` constant). The wire-format JSON re-serialisation between turns is the suspect; not yet pinpointed. |
| **STT collects junk fragments under barge-in** — *"No. I say ample is horse"*, *"Is is he hard decision?"*. | HIGH (UX) | Last run turn 3 + turn 5. | Caller talks while agent's TTS is playing → STT picks up partial breath/noise → frames it as a turn. AEC warmup only protects 0.5 s. |
| **RAG is over-permissive at 0.40 inject threshold** — sometimes injects barely-relevant chunks. | MEDIUM | Turn 3 *"No. I say ample is horse"* triggered RAG retrieval even though top score was 0.10 (correctly skipped — but the embed RTT was still spent). | Lowered for the "neurology contradiction" fix; revisit. |
| **REFERENCE_BLOCK contains tenant-specific info** — booking process, hours, insurance brand list hard-coded. | HIGH (SaaS-blocking) | `agent.py:179-228`. | Architectural; needs Stage 1 of SaaS plan to extract. |
| **FaqMatcher entries are hand-authored Python list** — every new tenant requires Python edits. | HIGH (SaaS-blocking) | `rag/faq.py:_FAQ_ENTRIES`. | No data layer; needs Stage 2-3 of SaaS plan. |
| **Doctor names hard-coded in `_FAQ_DOCTOR_NAMES`** | MEDIUM (SaaS-blocking) | `rag/faq.py`. | Needs ingest-time NER extraction (Stage 4). |
| **Preseed phrase list hard-coded** | MEDIUM (SaaS-blocking) | `rag/retriever.py:_PRESEED_QUERIES`. | Auto-derive from FAQ list (Stage 4). |
| **LLM occasionally answers in wrong language** (Arabic to English caller) | MEDIUM | *"Do you accept Bupa Arabic"* run earlier today — LLM answered in Arabic. | Tightened LANGUAGE rule landed but not yet re-verified. |
| **Stuck-turn / "false interrupted speech resumed"** warnings in logs | LOW (cosmetic) | Last run, `_SegmentSynchronizerImpl.on_playback_started called after start_fut is set` warnings. | LiveKit framework race; no functional impact observed. |
| **Worker IPC TimeoutError on first start** | LOW | Every cold start — first init exceeds 10 s window because preseed/FAQ embed pass takes 7-9 s. | Move preseed off the critical path. |
| **`metrics_collected` event deprecated** | LOW | Warning every call. | LiveKit migration to `session_usage_updated`. Cleanup. |
| **No analytics / no admin dashboard / no per-tenant audit trail** | HIGH (production) | n/a | Not yet built. |
| **No automated test suite** | HIGH (production) | `local_test.py` exists but is a manual harness. | Need offline regression tests for routing, FAQ matching, prompt stability. |

---

## 5. Latency Budget Today vs Target

p50 of last 7 turns (filtered to true LLM turns, excluding interrupts):

| Stage | Current p50 | Target (first customer) | Gap |
|-------|-------------|-------------------------|-----|
| EOU delay | 1097 ms | 800 ms | -300 ms (VAD tuning) |
| Transcription delay | 481 ms | 400 ms | -80 ms |
| Intent + FAQ embed (cache hit) | ~10 ms | ~10 ms | 0 |
| LLM TTFT | 1020 ms | 500 ms | -520 ms (cache fix + prompt slim) |
| LLM total → TTS handoff | 200 ms | 200 ms | 0 |
| TTS TTFB | 1248 ms | 800 ms | -448 ms (Cartesia / closer region) |
| **User-perceived knowledge turn** | **3367 ms** | **2000 ms** | **-1367 ms** |
| **User-perceived FAQ turn** | **~1500-2000 ms** | **~1500 ms** | **achieved** |

---

## 6. SaaS Readiness — Honest Audit

For one paying customer running a clone of BioHealth, the agent **works today** in the sense that it can hold a conversation and answer questions. But:

| Requirement | Ready? | Why / Why not |
|-------------|--------|--------------|
| Hold a 5-minute call without major regression | ⚠️ partial | Quality drops after turn 6 (history grows, cache misfires, LLM contradicts itself). Recent fixes addressed contradictions; cache is still flaky. |
| Answer the 10 most common questions correctly | ✅ | Hours, location, phone, insurance, departments, 5 doctors, booking process, overview. All FAQ-shortcut. |
| Answer in the caller's language | ⚠️ | Mostly. One regression observed today (Arabic reply to English caller) — fix landed, not re-verified. |
| Book an appointment | ❌ | Action flow never engages. LLM tries to slot-fill from prose and loops. |
| Cancel an appointment | ❌ | Same as above. |
| Transfer to front desk | ❌ | Same as above. |
| Recover from STT noise / barge-ins | ⚠️ partial | Echo-drop filter handles short overlapped noise. Genuine fragmented utterances during TTS still cause confusion. |
| Onboard a NEW tenant without code change | ❌ | All facts (REFERENCE_BLOCK), FAQ entries, doctor names, preseed phrases live in Python. |
| Logging / observability for production support | ⚠️ partial | Per-call metrics JSON is good. No admin UI, no per-tenant log isolation, no error alerting. |
| Cost predictability | ⚠️ | LLM tokens metered per turn. Embedding tokens unmonitored. No cost-per-call dashboard. |
| Security / multi-tenant isolation | ❌ | Single ChromaDB collection. No auth, no tenant_id propagation. |
| Compliance (PII handling, recording consent) | ❌ | No call recording disclosure. No PII redaction. |

---

## 7. The Three Categories of Work Remaining

### Category A — Quality fixes (must-have for first customer)
Symptoms callers will notice in real conversations. Each one is small in code but high in impact.

1. **Re-engage the action flow.** Booking/cancel/transfer must not leak to LLM. Iteration-3 A — currently a TODO comment.
2. **Resolve the prefix-cache miss.** Pin down which wire-format byte changes between turns. Saves 300-500 ms of LLM TTFT on every turn after the first.
3. **Tighten barge-in handling.** Ignore single-word fragments during agent TTS playback (or extend AEC warmup window per turn).
4. **Verify the language-stickiness fix** with a multilingual test plan.
5. **Verify the booking-process FAQ + insurance brand-name FAQ** don't false-positive for unrelated questions.

### Category B — SaaS architecture (must-have for tenant #2)
Each tenant beyond BioHealth requires:

1. **Stage 1: Extract REFERENCE_BLOCK into the KB.** Single source of truth.
2. **Stage 2: Auto-extract FAQ entries from the KB at ingest time.** Per-tenant `tenants/<id>/faqs.json`. Keep semantic-first matcher.
3. **Stage 3: Tenant config schema** (voice style, language list, brand name, fallback extension) in YAML/Postgres.
4. **Stage 4: Auto-extract doctor names + preseed phrases** at ingest time (NER + top-frequency extraction).
5. **Stage 5: Tenant_id propagation** through all logs, metrics, and Chroma collections.

### Category C — Production-grade infrastructure (must-have to *operate* the SaaS)

1. **Admin dashboard / observability**: per-tenant call list, failed-turn drilldown, latency percentiles, cost-per-call.
2. **Automated regression tests**: offline harness that replays canned conversations and asserts routing decisions, FAQ matches, prefix-cache stability.
3. **Recording / consent / PII**: at-call disclosure, redaction in transcripts, auditable retention.
4. **Cost monitoring + budget guard**: alert if any tenant's daily LLM/embed spend exceeds limit.
5. **Deployment pipeline**: containerise, CI, rollback. Currently runs from `dev` mode on local Windows.

---

## 8. Effort Estimate to First Paying Customer

Honest engineering days (single developer, focused), ordered by shippability:

| Phase | Work | Days | Cumulative |
|------|------|------|-----------|
| Phase 1 — Quality | Items A1–A5 | 4 | 4 |
| Phase 2 — Onboarding-by-data | Items B1, B2 (Stage 1+2) | 5 | 9 |
| Phase 3 — Tenant config | B3 (Stage 3) | 2 | 11 |
| Phase 4 — Auto-NER + preseed | B4 (Stage 4) | 2 | 13 |
| Phase 5 — Tenant isolation | B5 (Stage 5) | 2 | 15 |
| Phase 6 — Tests + observability | C1 + C2 | 4 | 19 |
| Phase 7 — Compliance baseline | C3 | 2 | 21 |
| Phase 8 — Deploy pipeline | C5 | 1 | 22 |
| Buffer | – | 4 | **~26** |

**~5-6 weeks of focused engineering** to be confidently ready to put a SaaS in front of a real paying customer who isn't BioHealth. Could be compressed to 3 weeks if Category B Stages 4-5 are deferred to the second tenant and Category C runs in parallel.

---

## 9. Lowest-Risk Path to First Demo Sale

If the goal is "demo to a hospital next week, get LOI", the bare minimum is:

1. **Phase 1** complete (4 days) — agent feels reliable.
2. **Stage 1 of B** complete (2 days) — KB is the single source of truth, prove it works for BioHealth as the demo case.
3. Fake-but-real "tenant config" — one YAML file, not a schema (1 day).
4. Skip Categories C entirely until tenant #2 signs.

**~7 days** to a demo-able product. ~5 weeks to second tenant onboarding without code change.

---

## 10. The Two Most Important Decisions Right Now

1. **Are we shipping for BioHealth-only or shipping a SaaS?** If BioHealth-only, drop Category B entirely and just finish A. If SaaS, accept that 50% of remaining work is data-layer architecture, not voice-agent tuning.

2. **Cache miss fix vs. ship-it.** The cache currently misses on most turns, costing ~400 ms. Either we keep digging (one more debug cycle to find the wire-byte source of drift) or we accept the slower TTFT for the first customer and revisit. **Recommendation**: one more diagnostic cycle (the audit upgrade I proposed). If it doesn't reveal the cause in that pass, ship without caching and revisit.
