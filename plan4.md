# Plan 4 — From "Working for BioHealth" to "First Paying Customer"

> Companion to [assessment_2.md](assessment_2.md). Plan 4 turns the gap analysis into an executable, dependency-ordered work plan. Each item has clear acceptance criteria, files to touch, and a rough effort estimate. No item depends on something that hasn't shipped earlier in the plan.

---

## North Star

**One thing**: a demo-ready voice agent that any hospital can be onboarded onto by **uploading a knowledge base + filling a small config form** — no developer involved, no code change, no deploy.

Everything in plan4 is the smallest path from "the BioHealth-only build today" to that one thing.

---

## Phase 0 — Stop the Bleeding (1 day)

Tiny fixes that are blocking debug cycles.

### 0.1 — Upgrade the prefix-cache audit so DRIFT is signal, not noise
**Problem.** Every turn currently logs `DRIFT — cache cannot hit` even when the only change is the natural append of a new user/assistant pair. Real mutations are buried.

**Change.** Hash only the OVERLAP RANGE between consecutive turns (items present in both). New items at the end are not "drift" — they're growth. Drift is only flagged when an item that existed in turn N was different in turn N+1.

**Files.** [agent.py](agent.py) — `_log_prefix_hash()`.

**Acceptance.** Replay a 5-turn call. Audit log says `STABLE (cache eligible)` for turns 2-5 (only growth, no overlap drift) OR pinpoints the exact item index that mutated.

**Effort.** 1 hour.

### 0.2 — Capture wire-format hash, not Python-object hash
**Problem.** OpenAI prefix cache hashes the JSON body it receives. The audit hashes Python attributes. If LiveKit re-serialises content (single string vs. list-of-strings) between turns, the wire format changes but our audit reports "stable."

**Change.** When available, call `chat_ctx.to_provider_format("openai")` inside `_log_prefix_hash` and hash that JSON instead. Already used by `_log_prompt_graph` so the helper exists.

**Files.** [agent.py](agent.py) — `_log_prefix_hash()`.

**Acceptance.** When turn N+1 hits the cache (`prompt_cached_tokens > 0`), the audit reports `STABLE`. When the cache misses, the audit reports `DRIFT` with a specific item.

**Effort.** 1 hour.

### 0.3 — Move preseed off the IPC critical path
**Problem.** Worker startup hits the 10 s IPC timeout because the FAQ + preseed embedding pass takes 7-9 s.

**Change.** Run preseed/FAQ-embed as a fire-and-forget background task immediately after `prewarm()` returns. First call still benefits from cache hits if it lands after preseed finishes (~2 s typical), and we never block startup.

**Files.** [rag/tool.py](rag/tool.py), [rag/retriever.py](rag/retriever.py), [rag/faq.py](rag/faq.py).

**Acceptance.** No IPC `TimeoutError` log on startup over 5 consecutive `python local_test.py` runs.

**Effort.** 2 hours.

---

## Phase 1 — Quality Fixes for Real Calls (4 days)

### 1.1 — Re-engage the booking action flow (A from earlier)
**Problem.** Caller says *"I want to book"* / *"I want an appointment"* → routes to knowledge → LLM tries to slot-fill from prose → loops asking for the same slots.

**Change.** Lower the action-route threshold when `contains_action_verb()` returns True. Add the planned booking trigger phrases (already documented in `rag/intent.py:144-189` TODO block). Same for cancel and transfer.

**Files.** [rag/intent.py](rag/intent.py).

**Acceptance.**
- *"I want to book an appointment"* → routes to action=booking, ActionFlowManager engages.
- *"Book me with the cardiologist"* → routes to action=booking with flow="booking".
- *"Cancel my appointment"* → routes to action=cancel.
- *"Transfer me to the front desk"* → routes to action=transfer.
- Pre-recorded test set of 20 variants (10 EN, 10 AR) → ≥18 hit the action route.

**Effort.** 1 day.

### 1.2 — Pin down + fix the prefix-cache miss
**Problem.** `prompt_cached_tokens=0` on most turns. With Phase 0 audit upgrade, the wire-format diff will show what's drifting.

**Change.** Depending on what the audit reveals: most likely candidates are
- (a) message `id` field varying per turn → strip before sending,
- (b) tool-result items containing run-IDs → exclude or canonicalise,
- (c) content stored as string in turn N but list-of-strings in turn N+1 → normalise.

**Files.** [agent.py](agent.py) — `llm_node()`, possibly `_inject_rag_context()`.

**Acceptance.** From turn 3 of any call onward, `prompt_cached_tokens ≥ 1024`. LLM TTFT drops from ~1000 ms to ≤600 ms p50 on cached turns.

**Effort.** 0.5-1 day (depends on what the audit reveals).

### 1.3 — Barge-in robustness
**Problem.** STT picks up fragments while agent is speaking — *"Is is he"*, *"hard decision?"*, *"a."*. Each becomes a turn that confuses the LLM.

**Change.** Two complementary measures:
- **Stricter overlap threshold**: when the agent is actively speaking AND the user input is ≤2 tokens AND no rule anchor matches, drop it (extend the existing echo-drop filter).
- **Buffered fragment merge**: if two transcripts arrive within 500 ms and both are short, concatenate before routing. Already happening in some cases via interim transcripts but not formally.

**Files.** [agent.py](agent.py) — `on_user_turn_completed()` echo-drop block.

**Acceptance.** Run a test call where you cough/breath while agent is speaking. Agent does NOT respond to the cough. Dropped-echo log fires.

**Effort.** 0.5 day.

### 1.4 — Verify language-stickiness regression fix
**Problem.** *"Do you accept Bupa Arabic"* triggered an Arabic LLM reply earlier today. Fix landed; not yet verified.

**Change.** No code; offline test. Run scripted English-only and Arabic-only call sequences (5 turns each, mixed shapes including brand-name questions).

**Acceptance.** All assistant replies in the caller's last-message language. Zero language-flips in 10 test turns each direction.

**Effort.** 0.5 day.

### 1.5 — FAQ false-positive guardrail
**Problem.** New `overview` semantic-only entry could grab unrelated turns at MEDIUM threshold (0.75).

**Change.** Add an offline test fixture (~30 utterances, labelled with expected route) to validate FAQ matcher. If false-positive rate >5%, dial the MEDIUM threshold up to 0.78 or add distinguishing prototypes to the over-eager entry.

**Files.** New `tests/test_faq_routing.py`. Imports `FaqMatcher`, mocks the embedder with deterministic vectors, asserts route.

**Acceptance.** Test green on 30 fixtures with ≥95% accuracy.

**Effort.** 1 day.

---

## Phase 2 — Single Source of Truth (Stage 1, 2 days)

This is the SaaS architecture's load-bearing change. Everything in Phase 3+ depends on it.

### 2.1 — Extract REFERENCE_BLOCK facts into the KB document
**Problem.** Hours, address, phone, insurance, booking process, departments all live as Python strings in [agent.py](agent.py). Cannot change without re-deploying. Conflicts with KB content.

**Change.**
1. Move every fact in `REFERENCE_BLOCK` into the source PDF/TXT under `data/`.
2. Re-run `python -m rag.ingest` to embed the expanded KB.
3. Reduce `REFERENCE_BLOCK` to *behaviour-only*: voice style, language rules, honesty rules, "use search_knowledge_base for anything factual."

**Files.** [agent.py](agent.py), [data/](data/) (new content files).

**Acceptance.**
- `SYSTEM_INSTRUCTIONS_FULL` has zero tenant-specific facts.
- Test call asking *"what are your hours"* still answers correctly via FAQ shortcut (FAQ entries are reusable across tenants — they're question shapes, not facts).
- Test call asking a niche fact (e.g. *"what's your urgent care extension"*) reaches RAG and returns the KB content.

**Effort.** 1 day for content + ingest + verification.

### 2.2 — Tenant config in YAML, not Python constants
**Problem.** Brand name "BioHealth", fallback extension "100", language list, KB collection name are hard-coded.

**Change.**
- Create `tenants/biohealth.yaml` with: `tenant_id`, `brand_name`, `languages`, `voice_style_seed`, `kb_collection`, `fallback_extension`, `tts_voice`, `feature_flags`.
- Read it at session start, inject brand_name + fallback into `SYSTEM_INSTRUCTIONS_CORE` via single substitution at session boot (NOT per-turn — must remain byte-stable across turns).
- Resolution order: env var `TENANT_ID` → `tenants/<id>.yaml`.

**Files.** New `tenants/biohealth.yaml`, [agent.py](agent.py) `prewarm` + `entrypoint`, new `tenant_config.py`.

**Acceptance.** Renaming `tenants/biohealth.yaml` to `tenants/example_clinic.yaml` and editing brand_name results in the agent saying *"Hi, thanks for calling Example Clinic"* without any code change.

**Effort.** 1 day.

---

## Phase 3 — Auto-Generated FAQ (Stage 2, 4 days)

The hardest design lift, but the highest-leverage change. After this phase, no developer is needed to onboard a new tenant.

### 3.1 — FAQ extraction LLM pass at ingest time
**Problem.** Every FAQ entry is hand-authored. New tenant = developer day.

**Design.** During `rag/ingest.py`, after chunking but before upsert, run an extra pass per chunk:
- Send the chunk to `gpt-4.1-mini` with a structured-output prompt: *"Extract any clearly answerable FAQ patterns from this passage. Output JSON: list of {id, prototypes (3-5 paraphrased questions in EN+AR), answer (one short spoken-form sentence)}."*
- Aggregate, dedupe by id, write to `tenants/<tenant_id>/faqs.json`.

**Approx cost.** 19 chunks × 1 LLM call × 1500 tokens ≈ $0.05 per ingest. One-shot, runs once when the tenant uploads.

**Files.** New `rag/faq_extractor.py`, modify `rag/ingest.py` to invoke it as the last step.

**Acceptance.** Re-ingest BioHealth → produces `tenants/biohealth/faqs.json` with ≥10 entries that match the current hand-authored list (overlap ≥80%).

**Effort.** 2 days.

### 3.2 — FaqMatcher loads from JSON, not Python list
**Change.** `FaqMatcher.preload()` reads `tenants/<id>/faqs.json` and builds the `_FAQ_ENTRIES` list at runtime. The Python `_FAQ_ENTRIES` constant becomes a fallback.

**Files.** [rag/faq.py](rag/faq.py).

**Acceptance.** Move `_FAQ_ENTRIES` Python list to `tenants/biohealth/faqs.json`. Agent behaves identically. All test calls hit same FAQ shortcuts.

**Effort.** 0.5 day.

### 3.3 — Distinctive-prototype validation
**Problem.** Auto-generated prototypes might collide between entries (e.g. `overview` and `departments`).

**Change.** Post-extraction step: embed all prototypes, compute pairwise cosine within and across entries. If any cross-entry pair > 0.85, flag for human review.

**Files.** Same `rag/faq_extractor.py` — add a `_validate()` step.

**Acceptance.** No cross-entry collision warnings on the BioHealth re-ingest.

**Effort.** 0.5 day.

### 3.4 — Drop hand-authored entries entirely
**Change.** Once 3.1-3.3 verified, delete the Python `_FAQ_ENTRIES` constant. Tenant onboarding is now: upload KB → run ingest → done.

**Files.** [rag/faq.py](rag/faq.py).

**Acceptance.** No Python literal FAQs anywhere. New tenant onboards by KB upload only.

**Effort.** 0.5 day.

---

## Phase 4 — Auto-Extract Names + Preseed (Stage 4, 2 days)

### 4.1 — Doctor-name NER at ingest time
**Change.** Add a `rag/ner_extractor.py` step in `ingest.py`. Use spaCy (multilingual, free, fast) or call `gpt-4.1-mini` to extract `PERSON` entities from chunks. Write `tenants/<id>/people.json`.

**Files.** New `rag/ner_extractor.py`, `rag/ingest.py`.

**Acceptance.** `tenants/biohealth/people.json` contains all 5 doctor first names automatically. The doctor-strong-rule fast path in `FaqMatcher` reads from this file at preload.

**Effort.** 1 day.

### 4.2 — Auto-derive preseed phrases
**Change.** Take the top 20 prototype phrases from the auto-extracted FAQ list and use those as preseed. Drop the hand-curated `_PRESEED_QUERIES` constant from `rag/retriever.py`.

**Files.** [rag/retriever.py](rag/retriever.py), [rag/tool.py](rag/tool.py).

**Acceptance.** Cold-start latency for the first FAQ-shortcut turn of a fresh call ≤ 50 ms (proves preseed is warm).

**Effort.** 1 day.

---

## Phase 5 — Tenant Isolation (Stage 5, 2 days)

Required before tenant #2 actually goes live alongside BioHealth.

### 5.1 — `tenant_id` propagation
**Change.** Pass `tenant_id` through:
- LiveKit job dispatch metadata → entrypoint reads it → `_state_clock` includes it.
- Every metric record + log line gets `tenant_id`.
- Chroma collection name = `kb_<tenant_id>`.
- Airtable persistence record carries `tenant_id`.

**Files.** [agent.py](agent.py), [rag/retriever.py](rag/retriever.py), [rag/action_flow.py](rag/action_flow.py).

**Acceptance.** Two tenants running concurrently never see each other's KB chunks, FAQ entries, or persisted bookings.

**Effort.** 1.5 days.

### 5.2 — Per-tenant rate limits + cost guards
**Change.** Per-tenant counter for LLM tokens + embed tokens per day. Hard cap (configurable per tenant) → if exceeded, agent says *"Service is temporarily unavailable, please try again later"* and emits an alert.

**Files.** New `rag/tenant_limits.py`, used in `agent.py` before each LLM call.

**Acceptance.** Set cap to 1000 tokens for biohealth. Place 3 test calls. Fourth call hits the limit and returns the canned message.

**Effort.** 0.5 day.

---

## Phase 6 — Tests + Observability (4 days)

### 6.1 — Offline regression test harness
**Change.** Replay a directory of fixture calls (audio + expected transcripts + expected routes). Assert routing decisions, FAQ hits, prefix-cache stability, no language-flip.

**Files.** New `tests/regression/`.

**Acceptance.** `pytest tests/regression` runs in <60 s and covers ≥30 turns across 10 conversation shapes (booking, FAQ, multilingual, barge-in).

**Effort.** 2 days.

### 6.2 — Admin dashboard (minimal)
**Change.** A small FastAPI service that reads `metrics/run_*.json`, presents per-tenant: call count, avg user-perceived latency, FAQ-shortcut rate, LLM tokens/day, language distribution.

**Files.** New `dashboard/`.

**Acceptance.** Open browser to `localhost:8000`, see today's BioHealth calls with sortable latency column.

**Effort.** 2 days.

---

## Phase 7 — Compliance + Deploy (3 days)

### 7.1 — Recording disclosure + PII redaction
**Change.** First sentence of every call: *"This call may be recorded for quality assurance."* Transcript redactor strips obvious PII (phone numbers other than the agent's own, ID numbers).

**Files.** [agent.py](agent.py) — opening greeting + `_format_transcript`.

**Acceptance.** Spot-check 5 transcripts; no caller PII leaks.

**Effort.** 1 day.

### 7.2 — Containerise + deploy pipeline
**Change.** Dockerfile, docker-compose, GitHub Actions for CI on push, deploy hook to a staging server.

**Files.** New `Dockerfile`, `.github/workflows/`.

**Acceptance.** Push to `main` → tests run → image builds → deployed to staging within 10 min, no manual steps.

**Effort.** 2 days.

---

## Critical Path & Schedule

```
Day  Activity
1    Phase 0 (audit upgrade, preseed off critical path)
2-5  Phase 1 (quality fixes — booking flow, cache fix, barge-in, language verify, FAQ tests)
6-7  Phase 2 (extract REFERENCE_BLOCK + tenant config)
8-11 Phase 3 (auto-FAQ extraction)
12-13 Phase 4 (auto-NER + preseed)
14-15 Phase 5 (tenant isolation)
16-19 Phase 6 (tests + dashboard)
20-22 Phase 7 (compliance + deploy)
23-26 Buffer / second-tenant onboarding rehearsal / demo polish
```

**~5 weeks of focused work** for a SaaS-ready product. ~7 days for a polished BioHealth-only demo (Phase 0 + 1 + 2.1).

---

## Two Forks

```
Decision now ─┬─▶ "BioHealth-only demo next week"
              │      → Run Phase 0 + 1 + 2.1 only.
              │      → Stop. Ship. Get feedback.
              │      → 7 days of work.
              │
              └─▶ "True SaaS for tenant #2 in ~5 weeks"
                     → Run all 7 phases in order.
                     → No phase before its dependencies.
                     → 22 days + buffer.
```

Either fork starts identically: **Phase 0 first**. The audit upgrade is the smallest commit that unblocks every cache-related decision downstream, and the preseed move makes every test cycle 8 seconds shorter.

---

## What I'm NOT putting in plan4

Out of scope intentionally. Track these but don't start them yet:

- Cartesia TTS migration (latency optimisation; do after Phase 7 if budget permits).
- Closer LLM region (Saudi Arabia LLM hosting; do when first customer signs).
- gpt-4.1-mini upgrade (revisit when nano shows quality regression that prompt tuning can't fix).
- Hybrid rerank pipeline (KB has 19 chunks; cosine is sufficient until KB > 500 chunks).
- Self-serve tenant onboarding portal (web upload UI; do after tenant #3 manual onboarding becomes painful).
- Multi-channel support (WhatsApp / Telegram / Web chat); voice-only first, then expand.

---

## Open Questions for You

Before Phase 1 starts, decide:

1. **BioHealth-only fork or SaaS fork?** Affects whether Phase 2.1 ships standalone or as part of the bigger arc.
2. **Risk appetite on Phase 3.1?** LLM-extracted FAQs are objectively lower-quality than hand-authored ones for the first 5-10 entries. Acceptable trade for SaaS readiness, or want to keep BioHealth's hand-authored entries as a "verified" tier alongside auto-generated ones?
3. **Where will tenant #2 come from?** Even a hypothetical helps — *"hospital with 30 doctors and 6 specialties"* shapes whether RAG strategy stays in_memory_no_rerank or needs the chroma_with_rerank path.
4. **Testing data**: do you have call recordings from previous tests we can use as regression fixtures, or do we need to record ~30 turns fresh?

The answers to (1) and (2) are the most important. (3) and (4) can be resolved as we go.
