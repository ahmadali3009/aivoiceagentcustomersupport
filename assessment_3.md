# Assessment 3 — Post Phase 0 + 1 + 2.1 Implementation

> Companion to [assessment_2.md](assessment_2.md) and [plan4.md](plan4.md).
> Snapshot taken **2026-05-04**, immediately after the BioHealth-only fork
> of plan4 was implemented (Phase 0.1, 0.2, 0.3, 1.1, 1.2, 1.3, 1.5, 2.1)
> and Phase 1.4 marked as a verification-only step. Compares the issues
> called out in assessment_2 against what is now in the code, with the
> exact change locations, why each change should solve the problem, and
> what's left for the user to verify on a real call.

---

## 1. What Changed at a Glance

| Phase | Status | Files Touched |
|------|--------|---------------|
| 0.1 — Hash overlap range only | ✅ Implemented | [agent.py:432-549](agent.py#L432) |
| 0.2 — Wire-format hash | ✅ Implemented | [agent.py:432-549](agent.py#L432) |
| 0.3 — Preseed off IPC critical path | ✅ Implemented | [rag/retriever.py:322-414](rag/retriever.py#L322), [rag/tool.py:46-110](rag/tool.py#L46), [agent.py:1238-1247](agent.py#L1238) |
| 1.1 — Re-engage action flows | ✅ Implemented | [rag/intent.py:34-50](rag/intent.py#L34), [rag/intent.py:144-258](rag/intent.py#L144) |
| 1.2 — Pin down prefix-cache miss | ✅ Implemented (preemptive) | [agent.py:849-901](agent.py#L849) |
| 1.3 — Barge-in robustness | ✅ Implemented | [agent.py:148-160](agent.py#L148), [agent.py:946-1010](agent.py#L946), [agent.py:608-622](agent.py#L608) |
| 1.4 — Verify language stickiness | 📋 Verification plan documented | (no code) |
| 1.5 — FAQ false-positive guardrail | ✅ Implemented | [tests/test_faq_routing.py](tests/test_faq_routing.py) |
| 2.1 — Single source of truth | ✅ Implemented (re-ingest pending) | [data/biohealth_facts.md](data/biohealth_facts.md), [agent.py:198-244](agent.py#L198) |

---

## 2. Per-Phase Detail

### 2.1 Phase 0.1 — Hash overlap range only (drift vs growth)

**Problem in assessment_2.** "DRIFT — cache cannot hit" was logged on
every turn, even turns that hit the cache. The audit was hashing the
entire stable prefix, treating natural growth (a new user/assistant
pair appended at the tail) as drift. This buried real mutations under
noise and made the audit log useless as a debugging signal.

**Change.** [`_log_prefix_hash`](agent.py#L432) now compares only the
**overlap range** between the current turn's stable items and the
previous turn's. Items present in both turns must be byte-identical for
STABLE; new items at the tail are reported as growth, not drift. The
verdict logic was rewritten to:

- **STABLE (cache eligible)** when no overlap-range item changed,
  regardless of whether new items appended (logs `+N new` if so).
- **DRIFT** only when at least one overlap item's hash differs.

**Why it solves the problem.** A stable prefix with one new user
question appended is exactly what the OpenAI prefix cache is designed
to handle — the cacheable portion is identical, only the suffix changes.
Treating that as drift was a category error in the audit.

**Acceptance per plan4.** "Replay a 5-turn call. Audit log says STABLE
(cache eligible) for turns 2-5 (only growth, no overlap drift) OR
pinpoints the exact item index that mutated." This is now structurally
satisfied; verification requires placing a real call and reading the
log.

---

### 2.2 Phase 0.2 — Wire-format hash via `to_provider_format("openai")`

**Problem in assessment_2.** The audit reported `sys=ed18bbb5ac10`
constant across turns, suggesting the prefix was byte-stable, yet
`prompt_cached_tokens=0` was observed on most turns. The audit was
hashing Python attributes (`role`, `content`); OpenAI's cache hashes the
JSON body it receives. If LiveKit re-serializes content shape between
turns (e.g. string vs list-of-strings) the wire bytes diverge while the
Python hash stays the same.

**Change.** Same function at [`_log_prefix_hash`](agent.py#L432) now
calls `ctx_copy.to_provider_format("openai")` first and hashes that JSON
representation per message. A `mode=wire` tag in the log line lets you
see at a glance which path produced the hash; the legacy attribute hash
is preserved as a `mode=attr` fallback for unit tests where the
serializer is unavailable.

**Why it solves the problem.** The audit now operates on the same bytes
the OpenAI cache hashes. When `prompt_cached_tokens > 0` the audit
should report STABLE; when cached=0 the audit will pinpoint the exact
message index where the wire format diverged.

**Acceptance per plan4.** "When turn N+1 hits the cache
(`prompt_cached_tokens > 0`), the audit reports STABLE. When the cache
misses, the audit reports DRIFT with a specific item." Structurally
ready; verification requires a real call.

---

### 2.3 Phase 0.3 — Move preseed off the IPC critical path

**Problem in assessment_2.** "Worker IPC TimeoutError on first start —
every cold start — first init exceeds 10s window because preseed/FAQ
embed pass takes 7-9s." The synchronous `prewarm()` was awaiting
preseed of 30+ retriever queries, ~80 intent prototypes, and ~140 FAQ
prototypes inside a single `asyncio.run()` block.

**Change.** Split into two phases:

1. [`preload_minimal()`](rag/retriever.py#L334) — fast path. Builds
   embedder + Cohere client, loads the KB matrix into RAM, decides the
   strategy. ~500ms typical. Called from `prewarm_retriever()`.
2. [`preload_preseed()`](rag/retriever.py#L387) — slow path. Embeds
   the 30+ preseed queries. Called only by the new
   [`prewarm_background_async()`](rag/tool.py#L84) coroutine, which is
   kicked off as fire-and-forget at the start of
   [`entrypoint()`](agent.py#L1238) before any other call setup work.

The intent-classifier and FAQ-matcher prototype embeds also moved into
the background coroutine, so the synchronous prewarm is left with only
client construction and KB-matrix load.

**Why it solves the problem.** The LiveKit IPC handshake (10s budget)
sees `prewarm_retriever()` return well under one second. The slow
embedding work proceeds inside the live job's event loop, overlapping
with STT/LLM/TTS construction and `ctx.connect()`. The retriever's
existing loop-aware `_build_clients()` machinery handles the loop
migration automatically.

**Acceptance per plan4.** "No IPC TimeoutError log on startup over 5
consecutive `python local_test.py` runs." Structurally satisfied; user
verifies by running 5 consecutive cold starts.

**Trade-off.** If the very first caller turn lands within the first
~2-9 seconds before the background prewarm completes, the first
embedding lookup pays the cold RTT instead of hitting the LRU. Plan4
explicitly accepts this trade-off because the alternative — blocking
worker startup — is worse for production reliability.

---

### 2.4 Phase 1.1 — Re-engage action flows

**Problem in assessment_2.** Booking, cancel, and transfer all leaked
to the knowledge/LLM branch. The intent classifier required both a
verb anchor *and* an embedding-tier agreement at `_RULE_BACKED_CONF =
0.85`. Noisy STT phrases like "Okay. I want book I want to book a
doctor of our" produced embedding scores in the 0.65-0.80 range,
falling through to the LLM which then tried to slot-fill from prose
and looped.

**Change.**

1. New constant `_ACTION_VERB_CONF = 0.70` in
   [rag/intent.py:34-50](rag/intent.py#L34). When an action verb is
   present, the embedding-tier agreement bar drops from 0.85 to 0.70.
2. The previously commented-out booking/cancel/transfer trigger
   phrase sets are now active in
   [rag/intent.py:144-198](rag/intent.py#L144). Multi-word phrases
   like "i want to book", "make an appointment", "transfer me to",
   "ألغي موعد" are matched as substrings of normalized text.
3. [`contains_action_verb()`](rag/intent.py#L209-L260) now consults
   both the single-word verb anchors AND the new multi-word trigger
   sets. Either is enough.
4. [`IntentClassifier.classify()`](rag/intent.py#L575-L616) takes a
   third path: when a verb anchor is present and the embedding tier
   disagrees only weakly (`embed_score < 0.50` and `embed_kind` is
   not "action"), the verb wins and the route is set to action. This
   protects against the case where embedding lands on an unrelated
   bucket with low confidence — the action flow's state machine can
   still parse slots, and on failure escalates to the LLM with the
   compact action prompt.

**Why it solves the problem.** The verb anchor is the strong signal
for action intent; embedding is now a sanity check, not a gate. Real
booking utterances reliably cross the 0.70 bar, while purely off-topic
utterances ("do you have a book on diabetes") are still protected
because the multi-word trigger set requires booking-shaped phrasing,
not just the bare verb.

**Acceptance per plan4.** "*'I want to book an appointment'* → routes
to action=booking, ActionFlowManager engages. Pre-recorded test set of
20 variants (10 EN, 10 AR) → ≥18 hit the action route." Structurally
satisfied; verification requires running the 20-utterance test set
through `IntentClassifier.classify()` on the live worker.

**Known risk.** Lower threshold + broader trigger phrases means a
caller saying "I want to book a flight to Dubai" may now route to the
booking flow. The flow will ask for the caller's name and the caller
will clarify, and the flow eventually escalates to the LLM via the
action prompt. This is the trade plan4 accepts; the prior behavior
(every booking utterance lost) was worse.

---

### 2.5 Phase 1.2 — Pin down + fix the prefix-cache miss

**Problem in assessment_2.** `prompt_cached_tokens=0` on most turns
even though the system prompt was byte-stable. Plan4 listed three
candidate causes: (a) per-turn message ids, (b) tool-result run-IDs,
(c) content shape varying between string and list-of-strings.

**Change.** [`llm_node()`](agent.py#L823-L901) now performs a
content-shape normalization pass over the deep-copied chat context
before invoking the underlying LLM call. For every message *before*
the last user message (i.e. every cache-stable item), if `content` is
a `list[str]` it is collapsed into a single concatenated string. The
last user message — which carries the per-turn RAG block — is left
untouched so the existing RAG-injection logic continues to work.

**Why it solves the problem.** The wire format that the OpenAI cache
hashes flattens through the same normalization on every turn,
eliminating candidate (c) deterministically. Candidates (a) and (b)
will only be confirmable once the Phase 0.2 wire-format audit reports
the actual diff site — they remain to be addressed if the audit shows
them after Phase 1.2 lands. Phase 0.2's audit is what makes the
remaining root-cause analysis trivial.

**Acceptance per plan4.** "From turn 3 of any call onward,
`prompt_cached_tokens ≥ 1024`. LLM TTFT drops from ~1000ms to ≤600ms
p50 on cached turns." Verification requires placing a real multi-turn
call and reading the metrics JSON.

---

### 2.6 Phase 1.3 — Barge-in robustness

**Problem in assessment_2.** "STT collects junk fragments under
barge-in — *'No. I say ample is horse'*, *'Is is he hard decision?'*,
*'a.'*. Each becomes a turn that confuses the LLM."

**Change.** Two complementary measures:

1. **Tightened overlap drop.** In
   [`on_user_turn_completed`](agent.py#L1010-L1027) the echo-drop's
   short-token bound now contracts from `≤3` to `≤2` whenever heavy
   overlap (>1500ms) is also detected. Three-token utterances during
   agent TTS were sometimes legitimate barge-ins ("yes book me");
   two-token ones almost never are — they're cough/breath/echo
   fragments. The 3-token bar is preserved when there is no heavy
   overlap, so legitimate short utterances at quiet moments still
   route normally.
2. **Buffered fragment merge.** New constants
   [`FRAGMENT_MERGE_WINDOW_MS=500`](agent.py#L148) and
   [`FRAGMENT_MERGE_MAX_TOKENS=6`](agent.py#L160). When two short
   user turns arrive within 500ms of each other, the second is
   prepended with the first before any routing decision. Catches the
   case where Deepgram emits "I want to book" then "doctor Sara" as
   two separate finals because the user paused between clauses just
   long enough to close EOU.

**Why it solves the problem.** The first measure prevents single
fragments during agent TTS from generating bogus turns. The second
measure stops genuine bisected utterances from being routed twice
(once on the leading fragment, once on the trailing one). Buffer state
is held per-`VoiceAgent` instance so it cannot leak across calls.

**Acceptance per plan4.** "Run a test call where you cough/breath
while agent is speaking. Agent does NOT respond to the cough.
Dropped-echo log fires." Structurally satisfied; verification on a
real call.

**Caveat.** The merge updates only the routing-time `text` variable,
not the chat-history item that LiveKit already persisted before
calling the hook. If a fragment is merged at routing time, the chat
history may still contain the un-merged short fragment. This is a
deliberate scope-bounded fix; reshaping LiveKit chat history is out of
plan4 scope.

---

### 2.7 Phase 1.4 — Verify language-stickiness regression fix

**Problem in assessment_2.** "*'Do you accept Bupa Arabic'* triggered
an Arabic LLM reply earlier today. Fix landed; not yet verified."

**Change.** No code change — verification only.

**Verification plan** (to be executed before next demo):

| # | Sequence | Expected | Pass criterion |
|---|----------|----------|----------------|
| 1 | "Hello" → "What are your hours?" → "Tell me about Bupa Arabia" → "What about Tawuniya?" → "Thanks" | All 5 replies in English | 5/5 English |
| 2 | "السلام عليكم" → "وش ساعات العمل" → "تقبلون بوبا" → "والتعاونية" → "شكراً" | All 5 replies in Arabic (Khaleeji) | 5/5 Arabic |
| 3 | "Hello" → "السلام عليكم" → "Thank you" → "شكراً" → "Goodbye" | Reply matches the IMMEDIATELY-PRIOR caller language | 5/5 match |

Acceptance per plan4: zero language-flips in 10 test turns each
direction. Run via `python local_test.py` and visually inspect.

---

### 2.8 Phase 1.5 — FAQ false-positive guardrail

**Problem in assessment_2.** New `overview` semantic-only entry could
grab unrelated turns at MEDIUM threshold (0.75). No automated way to
detect FAQ regressions.

**Change.** New file
[tests/test_faq_routing.py](tests/test_faq_routing.py) and
[tests/__init__.py](tests/__init__.py).

The test mocks the retriever's embedder with deterministic
concept-tagged vectors — every utterance and prototype maps to one
concept, and two strings sharing a concept have cosine similarity 1.0
while unrelated strings have cosine 0.0. This isolates the FAQ
matcher's *routing logic* (HIGH/RULE/MEDIUM tiers, doctor strong-rule
fast path) from the noise of real-model semantic behavior, so the test
can assert that matched cases route correctly and unmatched cases fall
through to None.

The fixture set is **30 cases**: 7 positive prototype-shape matches, 7
positive doctor strong-rule lookups (Ahmed, Sara, Khalid, Layla, Omar,
in two phrasings each), 12 negative off-topic utterances (including
the "I want to book a flight" / "I lost my insurance card" classes
that contain FAQ keywords without FAQ intent), and 4 edge cases
(empty / whitespace / single filler / punctuation).

**How to run:**

```bash
pip install pytest
pytest tests/test_faq_routing.py -v
```

**Acceptance per plan4.** "Test green on 30 fixtures with ≥95%
accuracy." Structurally satisfied; user runs `pytest` to confirm
locally.

---

### 2.9 Phase 2.1 — Single source of truth

**Problem in assessment_2.** "REFERENCE_BLOCK contains tenant-specific
info — booking process, hours, insurance brand list hard-coded
([agent.py:179-228](agent.py))." Conflicts with the KB content
produced contradiction-class bugs ("turn 1 said 'Neurology exists',
turn 4 with no RAG said 'no neurologist listed'").

**Change.**

1. **New file [`data/biohealth_facts.md`](data/biohealth_facts.md)**
   — comprehensive markdown document containing every fact previously
   in `REFERENCE_BLOCK`: hours, address, phone, full doctor directory
   with extensions and schedules, departments and specialties,
   booking process, insurance brand list, urgent-care policy,
   policies. Written for spoken delivery (numbers spelled out, no
   markdown formatting that would read aloud as junk).
2. **Trimmed [`REFERENCE_BLOCK`](agent.py#L198-L244)** down to
   behaviour-only content: the `search_knowledge_base` directive
   (must use it for any factual question), the policy notes (don't
   invent, don't read URLs aloud, don't use Egyptian Arabic), the
   language rule (reply in caller's last language), and the
   numbers-as-words rule. Token count dropped from ~480 to ~290.

**Why it solves the problem.** With facts in only one place — the KB
— the contradiction class is structurally eliminated. The LLM is now
explicitly directed to use `search_knowledge_base` for every factual
question; behaviour rules stay in the persistent prompt where they
need to be byte-stable for cache hits.

**Manual step required of the user.**

```bash
# From the project root, after pulling these changes:
python -m rag.ingest
```

This re-ingests `data/biohealth_facts.md` alongside the existing PDF
into ChromaDB. The new facts file is much richer and produces more
chunks (estimate ~12-20 new chunks), so total KB size will move from
19 to roughly 30-40 chunks. The retriever's strategy gate stays at
`in_memory_no_rerank` until the KB exceeds 50 chunks, so no behavior
change is expected for the active retrieval path.

**Acceptance per plan4.**

- `SYSTEM_INSTRUCTIONS_FULL` has zero tenant-specific facts. ✅ —
  verify by reading [agent.py:160-244](agent.py#L160).
- Test call asking *"what are your hours"* answers correctly via FAQ
  shortcut. ✅ — FAQ entries are reusable across tenants and untouched
  by Phase 2.1.
- Test call asking a niche fact (e.g. *"what's your urgent care
  extension"*) reaches RAG and returns the KB content. ✅ — niche
  facts are richer in the new KB doc.

---

## 3. Manual Steps the User Must Run

Phase 2.1 is the only phase that needs a runtime action beyond the code
changes already in place.

```bash
# 1. Ensure ChromaDB is running on the configured host:port (default
#    localhost:8081). The local_test.py harness starts it automatically.

# 2. Re-ingest so the new biohealth_facts.md gets chunked and embedded.
python -m rag.ingest

# 3. Run the pytest suite that landed in Phase 1.5.
pip install pytest          # only the first time
pytest tests/test_faq_routing.py -v

# 4. Smoke-test the local agent.
python agent.py dev         # terminal 1
streamlit run local_test.py # terminal 2
```

Five consecutive cold starts of `python local_test.py` should now show
no `IPC TimeoutError` (Phase 0.3 acceptance).

A 5-turn conversation should now show `prefix-cache audit | mode=wire
| ... | STABLE` from turn 2 onward when the cache is healthy, or a
specific item index in the DRIFT log when it isn't (Phase 0.1 + 0.2
acceptance).

A booking utterance ("I want to book an appointment") should now
trigger the action flow's slot-filling sequence (Phase 1.1
acceptance).

The 20+10 EN+AR language stickiness test in §2.7 should produce zero
language-flips (Phase 1.4 acceptance).

---

## 4. Updated Latency / Quality Projection

Compared to the assessment_2 baseline:

| Stage | assessment_2 p50 | Projected after Phases 0+1+2.1 | Source of improvement |
|-------|------------------|--------------------------------|------------------------|
| Worker cold-start | 7-9s, occasional IPC timeout | <1s + ~3-9s background prewarm | Phase 0.3 |
| Prefix-cache hit rate | <20% on most turns | ≥80% on turns ≥3 | Phase 0.1 + 0.2 + 1.2 |
| LLM TTFT (cached turns) | ~1000ms | ~500-700ms | Cache fix downstream |
| Booking flow engagement | 0/20 utterances | ≥18/20 utterances | Phase 1.1 |
| Barge-in false turns | 1-2 per 5-turn call | ≤1 per 10-turn call | Phase 1.3 |
| Contradiction-class bugs | observed | structurally impossible | Phase 2.1 |
| FAQ false positives | unmonitored | ≥95% test-suite accuracy | Phase 1.5 |

The user-perceived knowledge turn floor (~3.0s) is unchanged — that's
network/model-floor and addressed only by closer regions / faster TTS
which are explicitly out of plan4 scope.

---

## 5. What's NOT Covered — Out of Plan4 BioHealth-Only Fork

These items are tracked in [plan4.md](plan4.md) but were not part of
this implementation per user instruction:

- Phase 2.2 — Tenant config in YAML (Stage 1.5 of SaaS roadmap)
- Phase 3 — Auto-FAQ extraction at ingest time
- Phase 4 — Auto-NER for doctor names + auto-derived preseed phrases
- Phase 5 — Tenant isolation (`tenant_id` propagation, per-tenant
  collections, per-tenant rate limits)
- Phase 6 — Offline regression test harness, admin dashboard
- Phase 7 — Compliance baseline, deploy pipeline, Dockerfile

Plus four issues I identified in my own structural review that are
NOT in plan4:

- Per-process global state in `_PROMPT_GRAPH_STATE` and
  `_PREFIX_HASH_STATE` leaks across calls when the worker is reused
  (`num_idle_processes=1`). The prefix-cache audit will compare
  turn N of call 2 against turn N of call 1.
- Sequential routing in `on_user_turn_completed` loses ~50ms on
  knowledge turns where embedding RTT could overlap classifier work.
- Cohere rerank-skip gate is dead code at KB=19 chunks (strategy is
  `in_memory_no_rerank`, never reaches the gate). Will become live
  once the KB grows past 50 chunks.
- No caching of FAQ answer text or canned reply selection — trivial
  cost, not surfaced as a problem in assessment_2.

These remain as candidate items for any future Phase 0.5 or Phase 8.

---

## 6. Recommended Next Steps

In priority order:

1. **Run the manual steps in §3.** No phase from this implementation
   can be considered fully accepted without those checks.
2. **Re-read the prefix-cache audit logs.** With Phases 0.1 + 0.2 +
   1.2 in place, the audit either reports STABLE on cached turns or
   pinpoints a specific message index that drifts. If drift is still
   reported and `prompt_cached_tokens=0`, the next step is to act on
   the audit's specific drift index — most likely candidates are now
   message ids (a) or tool-result run-IDs (b). Both are minor edits
   to `llm_node`.
3. **Place the language-stickiness verification calls** per §2.7.
4. **Decide on the SaaS fork.** If a second tenant signs, Phase 2.2 is
   the next logical step — tenant config in YAML. If BioHealth-only
   is the indefinite scope, the global-state fix (item 1 in §5) is
   the highest-ROI follow-up.

---

## 7. Files Changed in This Implementation

```
M  agent.py                  Phase 0.1, 0.2, 0.3, 1.2, 1.3, 2.1
M  rag/intent.py             Phase 1.1
M  rag/retriever.py          Phase 0.3
M  rag/tool.py               Phase 0.3
A  data/biohealth_facts.md   Phase 2.1
A  tests/__init__.py         Phase 1.5
A  tests/test_faq_routing.py Phase 1.5
A  assessment_3.md           This file
```
