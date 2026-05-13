# Assessment — Long-Duration Call Degradation

> Snapshot **2026-05-06**. Companion to `assessment_3.md`.
> Symptom (user-reported): "after 5–7 turns / ~40 s the agent stops working
> well." This document maps the symptom to the actual code paths and
> trace evidence, ranks the likely causes, and lists concrete fixes.

---

## 0. Triaged implementation plan (POST-REVIEW — this supersedes §4-§5)

After tracing the watchdog log (`would_recover: true / actually_recovered: false`)
and reviewer triage, the 10-fix list in §4-§5 is reorganized into **three
failure tiers**. The tier defines what a fix actually addresses, not just its
ROI. Ship by tier — within a tier, fixes are co-dependent.

### Tier 1 — HARD FAILURE ("the call dies after 5-7 turns")
**Ship Steps 1 + 2 together. Step 1 alone is a regression risk** because
recovery without buffer reset just restores a polluted state and continues
acting on ghost prefixes — strictly worse than no recovery.

| Step | Fix | Files / Change | Why this is Tier 1 |
|------|-----|----------------|----|
| **1** | Enable active recovery for STT freeze + VAD mismatch | `.env`: `WATCHDOG_ACTIVE_STT_FREEZE=1` and `WATCHDOG_ACTIVE_VAD_MISMATCH=1` | The watchdog **detects** freezes today (`would_recover: true`) but **never calls** `recovery_engine.recover()` because `"stt_freeze"` is not in `active_watchdog_names` ([watchdogs/shadow_runner.py:130-134](watchdogs/shadow_runner.py#L130-L134)). System sits dead while logs say "would have recovered." Estimated to fix 60-70% of the "system dies mid-call" reports. |
| **2** | Clear `_last_user_text` / `_last_user_ts` / `_pending_rag_block` on every drop site | [agent.py:1894](agent.py#L1894) (`dropped_stale_transcript`), [agent.py:2030](agent.py#L2030) (`dropped_echo`), and any other `raise StopResponse()` in `on_user_turn_completed` | Without this, **recovery brings the agent back to a corrupted state**. Ghost prefixes from a turn dropped 30 s ago still pollute the next fragment-merge → "agent answered the previous question." Step 1 without Step 2 = recovery that re-activates a broken agent. |

### Tier 2 — STRUCTURAL MEMORY FAILURE ("agent forgets booking info")
This is the failure that emerges around turn 9+ when the chat window starts
sliding. Fix once Tier 1 is stable.

| Step | Fix | Files / Change | Why this is Tier 2 |
|------|-----|----------------|----|
| **3** | Re-inject slot state at window collapse | [agent.py:1644](agent.py#L1644) `_windowed_items` — when middle is dropped, synthesize a user message at the head/tail boundary: `"Earlier in this call I told you my name=X, doctor=Y, time=Z."` Read from `ActionFlowManager.slots`. | `_windowed_items` silently drops the middle from turn 9. `ActionFlowManager.slots` ([rag/action_flow.py:122](rag/action_flow.py#L122)) tracks slot state in memory but **no code re-injects it into the prompt** — the very rule at [agent.py:414-419](agent.py#L414-L419) telling the LLM "do NOT re-ask" is contradicted by its own context. |
| **4** | Sliding-window recovery cap | Replace `MAX_RECOVERIES_PER_CALL=3` ([agent.py:296](agent.py#L296)) with "max 3 recoveries per 60 s window" in `watchdogs/recovery.py` | A 5+ minute call with 4 well-spaced stalls today permanently disables recovery for the rest of the call. Sliding window keeps long calls covered. Tier 2 because it only matters once Tier 1's recovery is actually firing. |

### Tier 3 — UX AMPLIFICATION ("system feels broken even when it isn't")
These don't cause failures — they amplify them. **Optimization, not stability.**

| Step | Fix | Files / Change | Why this is Tier 3 |
|------|-----|----------------|----|
| **5** | TTS retry budget + explicit timeout | [agent.py:2547](agent.py#L2547): drop `max_retry_per_tts` from 1 → 0, fall straight to `tts-1` on first timeout. Add explicit `timeout=8.0` to OpenAI TTS client config. | Bounds worst-case TTS dead air at ~2 s instead of 8-16 s. UX win, not a failure fix. |
| **6** | Compress system prompt (deduplicate rules) | [agent.py:368-498](agent.py#L368-L498) merge `SYSTEM_INSTRUCTIONS_CORE` + `REFERENCE_BLOCK`, eliminate duplicate LANGUAGE / NUMBERS / VOICE STYLE blocks (lines 382-391 ↔ 458-461 etc.) | Saves ~250-300 tokens × every turn ≈ 100-150 ms TTFT. **Pure optimization.** Does NOT cause failure — only latency + slight drift. Defer until Tiers 1-2 land. |

### What changed from §5 (and why)

- Added Step 1 (`WATCHDOG_ACTIVE_STT_FREEZE=1`) — the §5 list missed this entirely; it's the highest-ROI single change in the whole plan.
- Promoted "clear buffers on drop" to Tier 1 paired with Step 1 (was §4.5, ranked #2 — correctly identified, just under-emphasized).
- Demoted prompt compression to Tier 3 (was §4.2, ranked #4) — it's optimization, not stability.
- Demoted `max_completion_tokens=120` (was §4.3, ranked #1 in original) — re-classified: it's a **separate** UX fix for truncated long-form answers, not a long-call-stability fix. Ship alongside Tier 3 or as its own fix.
- Reframed "sliding-window recovery" (§4.4) as Tier 2 because it only matters when recovery is already active.

### Verification (per tier)

- **After Tier 1 (Steps 1+2)**: place a 7-turn call, induce a 6 s STT stall mid-call. Expect log line `recovery: stt_freeze stage=soft_reset → recovered` and the next turn answers the *current* question (not the previous one).
- **After Tier 2 (Steps 3+4)**: place a 12-turn booking call. Turn 11 asks "what was my appointment time again?" — expect a correct answer (the synthesized slot-summary line is in the prompt). Place a 5-min call with 4 spaced STT stalls — expect recovery to fire on stall 4.
- **After Tier 3 (Steps 5+6)**: TTS metric `ttfb` capped <2.5 s on simulated primary timeout. Baseline `prompt_tokens` drops by ~250 across all turns.

---

## 1. Hard evidence from real-call telemetry

Source: `metrics/run_20260506T114901Z.json` (6 turns, ~2 min real call) and
`metrics/run_20260506T124547Z.json` (4 turns).

### Per-turn perceived latency (`silence_to_first_audio_ms`)

| Turn | Route          | Perceived | EOU→TTFT | LLM TTFT | TTS TTFB | Prompt tokens | Cached |
|------|----------------|-----------|----------|----------|----------|---------------|--------|
| 1    | knowledge_rag  | 3804 ms   | 2152 ms  | 956 ms   | 1651 ms  | 8298          | 0      |
| 2    | knowledge_rag  | 3735 ms   | 2660 ms  | 1462 ms  | 1075 ms  | 8744          | 7936   |
| 3    | unknown        | 2230 ms   | —        | 1144 ms  | 1085 ms  | 8761          | 7936   |
| 4    | faq            | 1557 ms   | —        | —        | 1557 ms  | —             | —      |
| 5    | knowledge_rag  | 3912 ms   | 2702 ms  | 1504 ms  | 1209 ms  | 9677          | 7936   |
| 6    | knowledge_rag  | 3418 ms   | 2215 ms  | 1018 ms  | 1202 ms  | 10110         | 8960   |

**Trends that confirm the user's intuition:**

1. **`llm_prompt_tokens` grows ~300 tokens/turn** (8298 → 10110 in 6 turns, +22 %).
   At constant cadence, by turn ~12 the prompt will pass 13 k tokens —
   enough to cross gpt-4.1-nano's prompt-prefill cliff, costing an extra
   200–400 ms TTFT per turn.
2. **`eou_to_llm_ttft_ms ≈ 2.1–2.7 s on every knowledge turn**, regardless of cache.
   Routing (intent classify → FAQ match → RAG retrieve → prompt install)
   is sequential and mostly invisible to the caller — but it is the
   dominant pre-LLM cost. At turn 5–7, every round adds another full
   ~2.5 s of user-perceived "dead air after I stopped speaking".
3. **Turn 4 shows `agent_speaking_overlap_ms = 594 ms`** — the user's
   speech overlapped the agent's TTS. On a real phone call this is what
   kicks in the echo-drop / fragment-guard paths and produces "the
   agent ignored my question" and "the agent talked over me" complaints.
4. **TTS TTFB jitter**: 1075–1808 ms range. The primary
   `gpt-4o-mini-tts` is tail-heavy — when it times out, the
   `FallbackAdapter` retries once, then falls to `tts-1`. Each fallback
   path costs an extra ~5–10 s of caller-perceived silence.

**At ~40 s of call wallclock**, the cumulative effect is:

- 4–5 knowledge turns × 3.5–4.0 s perceived = ~16–20 s of latency the
  caller is consciously waiting through, on top of their own speaking time.
- 1–2 `agent_speaking_overlap` events on average (echo / barge-in).
- Prompt size now in the 9–10 k range — one cache invalidation here
  (e.g. an action-flow escalation, a `update_instructions` call, a
  fragment merge in a retained user message) costs a full 7–9 k token
  re-prefill = +500–800 ms TTFT.

This is exactly the "starts strong, falls apart around turn 5–7" pattern
the user is describing.

---

## 2. Root causes, ranked by impact at long call duration

### 2.1 Sequential pre-LLM routing burns ~2.5 s every knowledge turn

**Where:** `agent.py:1817-2210` — `on_user_turn_completed` runs
intent classify → FAQ match → RAG retrieval, all serially, all
on the same coroutine.

**Mechanic.** Even with the embedding LRU and the speculative embed
prewarm at line 2080, the path is:

```
intent.classify           →  ~150–400 ms (embed RTT, classifier)
manager.handle (no-op)    →  ~5 ms
FAQ shortcut match        →  ~50–150 ms
_inject_rag_context       →  ~400–700 ms (retrieve + rerank)
update_instructions       →  ~10–50 ms (idempotent today)
LLM call begins
```

That ladder produces the observed 2.1–2.7 s `eou_to_llm_ttft_ms` baseline.
Comments on lines 1828–1842 explicitly chose sequential to protect the
embedding LRU and avoid OpenAI burst — but the FAQ / RAG embed lookups
share the same cache key on knowledge turns, so the burst-protection
argument no longer holds for the **knowledge branch** specifically.

**Why this gets worse on long calls.** Every knowledge turn pays this
2.5 s; the caller's tolerance for it shrinks the longer they're on the
phone. By turn 6 the cumulative impatience effect is strong even when
each individual turn is statistically identical to turn 1.

### 2.2 Recovery storm-guard permanently disables recovery after the 3rd stall

**Where:** `agent.py:296` — `MAX_RECOVERIES_PER_CALL = 3`.
Implementation in `watchdogs/recovery.py` (engine), guard fires at
`agent.py:3585`.

**Mechanic.** The Phase 4 `RecoveryEngine` aborts further recovery once
a call has triggered 3 recoveries. After that, **every subsequent STT
stall sits in dead air for the remainder of the call**. Combined with
`WATCHDOG_HARD_TIMEOUT_S = 12 s` (line 226) and
`WATCHDOG_COOLDOWN_S = 20 s` (line 237), the worst-case is:

- Turns 1–4 each stall briefly, recovered three times, fourth stall
  is silently dropped.
- Calls of 60–90 s often hit this threshold because Deepgram WS health
  on KSA → us-east is jittery.

**Why this maps to "stops working after 5–7 turns".** After three
silent recoveries, the next 12 s of caller speech can vanish into a
WS that's wedged. That **is** the failure mode: caller talks, agent
sits silent, conversation falls apart.

### 2.3 STT stale-transcript guard escalation runs only once per pair

**Where:** `agent.py:1929-1934` —
`if self._stale_transcript_count >= 2`.

After 2 stales the soft reset is scheduled. After that it never re-fires
because `_stale_transcript_count` only ever increments. A third or
fourth stale on a long call is detected, the recovery prompt plays,
but no soft reset follows — the WS stays in whatever wedged state it
was already in.

### 2.4 `_pending_rag_block` & `_last_user_text` survive across turn cancellations

**Where:** `agent.py:1272` (`self._pending_rag_block`),
`agent.py:1291-1292` (`_last_user_text`, `_last_user_ts`).

**Mechanic.** A barge-in mid-RAG sets a stale `_pending_rag_block` that
the next turn picks up if the staleness check at lines 2149/2198 ran
*before* the inject task finished. There are guarded clears (lines
2150, 2154, 2199), but the buffer for `_last_user_text` (fragment-merge
state) is only cleared when a turn that consumes it runs — not when a
turn is dropped via `dropped_stale_transcript` at line 1894 or
`dropped_echo` at line 2030. On long calls these "ghost prefixes"
accumulate and produce the "agent answered the previous question, not
this one" pattern.

### 2.5 Pin-head + tail window collapses the middle at turn 9+

**Where:** `agent.py:1644-1691` — `_windowed_items`.
`CHAT_HISTORY_PIN_HEAD_PAIRS = 4` (line 163),
`CHAT_HISTORY_TAIL_PAIRS = 4` (line 164).

**Mechanic.** While `total_users <= 8` everything is retained
(line 1680). At turn 9 the middle drops. That's intentional, but two
risks at exactly that boundary:

1. The prompt-cache prefix is `[system, user_1, asst_1, ...]`. Pinning
   head=4 keeps the cache prefix stable, but `prompt_cached_tokens`
   in the run data is already plateauing at 7936 — meaning by turn 6
   the cache is mostly maxed and the "growth" portion (user_5+, user_6,
   etc.) is recomputed every turn. At turn 9 when the window slides,
   any LiveKit-side content-shape inconsistency (str vs list-of-str,
   line 1748) causes the wire-format prefix hash to drift and
   `prompt_cached_tokens` falls to 0 for that turn. That's a sudden
   ~+800 ms TTFT spike on exactly turn 9 — i.e. shortly after the
   "5–7 turn" threshold the user reports.

2. The dropped middle includes the booking slot history. The system
   prompt at lines 414–418 explicitly tells the LLM to "not re-ask for
   information they have already given" — but if the slot-filling
   exchange landed in the dropped middle, the LLM no longer sees it
   and re-asks. This is the "frustrating loop" pattern the prompt
   was trying to prevent, now triggered by the exact mechanism that
   keeps the cache warm.

### 2.6 max_completion_tokens=60 truncates real answers on long-form follow-ups

**Where:** `agent.py:2510` and `agent.py:2520` —
`max_completion_tokens=int(os.getenv("LLM_MAX_TOKENS", "60"))`.

60 tokens is ~45 words. Fine for a one-line acknowledgement; **not**
fine for "tell me about Dr Sara's specialties and her schedule" which
naturally wants 70–100 tokens. The LLM hits the cap, the sentence
truncates mid-clause, the StreamAdapter's `min_sentence_len=120` (line
2572) waits for a sentence boundary that never comes, and the TTS
ttfb on that turn balloons. By turn 5–7 callers are asking
follow-up "tell me more" questions, which is exactly when this hits.

### 2.7 Prompt token bloat: 8 k tokens on turn 1

**Where:** `agent.py:474` — `SYSTEM_INSTRUCTIONS_FULL` is ~1500 tokens
of behaviour rules. The remaining ~6800 of "turn 1 prompt" is
`REFERENCE_BLOCK` echoes, prior turn artefacts, and possibly the RAG
injection. Even a perfect cache hit pays the prefill cost of the
non-cached suffix, and that suffix grows ~300 tokens per turn.

The architecture intentionally moved facts from the prompt into the KB
(Phase 2.1, see `assessment_3.md` §2.6). But the prompt is still very
large because the behaviour-rule sections (LANGUAGE, VOICE STYLE,
HONESTY, BOOKING SLOT MEMORY, NUMBERS, KNOWLEDGE BASE TOOL, POLICY
NOTES) double up: the same rules appear in both `SYSTEM_INSTRUCTIONS_CORE`
and `REFERENCE_BLOCK` (e.g. the language rule appears at lines 384–391
**and** at lines 458–461). Compression here is pure win — every byte
saved is multiplied across every turn of every call.

### 2.8 TTS fallback is single-retry; primary timeouts go silent

**Where:** `agent.py:2559-2562` — `FallbackAdapter(max_retry_per_tts=1)`.

When `gpt-4o-mini-tts` times out the adapter retries once (so two
attempts at the primary, each waiting up to its built-in timeout),
**then** falls through to `tts-1`. On real KSA → us-east traffic
each `gpt-4o-mini-tts` timeout costs 4–8 s. Two of them in a row =
8–16 s of dead air before the fallback even starts. The metrics
handler at lines 2769-2816 detects the fully-failed case (`ttfb < 0`,
`duration <= 0`) and plays a canned "one moment please", but the
*partial* timeout-then-recovered case is silent and contributes to the
"after 5–7 turns the agent feels broken" UX.

### 2.9 `update_instructions` invalidates the prefix cache on first knowledge turn

**Where:** `agent.py:1476-1497` — `_install_prompt_for`.

Comment at lines 1483-1485 already documents this: a single
`update_instructions` invocation breaks the 7000-token cached prefix.
The function is now idempotent for the `"full"` kind (line 1491-1492),
so this is mostly fixed — but the **first** knowledge turn after a
canned/affirm/FAQ turn still pays this cost if `_next_prompt_kind`
ever drifted. On long calls with mixed routes (canned + faq + knowledge)
this is one of the most expensive single events you can pay.

---

## 3. The 40-second / turn-5-to-7 hypothesis, integrated

Putting the above together, the most likely failure mechanic for the
user's observed degradation is a **conjunction**, not any single bug:

1. By turn 5, prompt token count is ~9.5 k and growing.
2. By turn 5, the RecoveryEngine has logged 1–2 stalls (KSA → us-east
   network reality). Storm guard sits at 1–2 / 3.
3. The user, naturally, starts asking longer follow-up questions
   ("tell me more about Dr Sara"). These hit the
   `max_completion_tokens=60` cap → truncated answer → TTS
   StreamAdapter waits → caller perceives a long pause.
4. One of these turns hits a `gpt-4o-mini-tts` timeout. Fallback adds
   5–10 s of silence.
5. The caller, hearing silence, speaks again. That speech overlaps
   the agent's recovering TTS → `agent_speaking_overlap_ms` event →
   echo-drop filter at line 2016 kills that final → caller now has to
   repeat themselves.
6. The repeat triggers the fragment merge buffer (line 1937), which
   may be polluted with stale state from a dropped earlier turn.
7. By turn 7 the conversation has lost coherence even though no
   individual subsystem has actually failed.

Any one of these issues alone is survivable. The compounding is what
the user is feeling.

---

## 4. Proposed fixes, ranked by ROI

### 4.1 Run intent + FAQ + RAG retrieval **in parallel on knowledge route**
**Effort:** S. **Impact:** -800 to -1500 ms `eou_to_llm_ttft_ms` on every
knowledge turn. **Where:** `agent.py:2156-2200`. The current code
already starts FAQ and RAG in parallel after intent — extend to also
run intent classification in parallel with a *speculative* RAG retrieve
that gets cancelled if intent goes canned/action. The shared embedding
LRU (the original objection at line 1830) makes this safe; the cache
hit on the second consumer is free.

### 4.2 Compress the system prompt — eliminate the duplicate rule blocks
**Effort:** S. **Impact:** -1000 to -1500 prompt tokens per turn,
~-100 to -200 ms TTFT. **Where:** `agent.py:377-470`. Merge
`SYSTEM_INSTRUCTIONS_CORE` and `REFERENCE_BLOCK` into a single
~1000-token prompt with no rule duplication. Move the "KNOWLEDGE BASE
TOOL" instructions into a separate tool-description string that
LiveKit attaches automatically.

### 4.3 Raise `max_completion_tokens` to 120 (or split per-route)
**Effort:** S. **Impact:** Eliminates mid-sentence truncation on the
long-form follow-up questions that dominate turns 5+.
**Where:** `agent.py:2510, 2520`. Canned and FAQ paths bypass the LLM
entirely so there's no cost for them; only knowledge turns are
affected, and 60 → 120 adds at most ~200 ms to the worst case while
fixing the worst-perceived class of bug.

### 4.4 Replace `MAX_RECOVERIES_PER_CALL=3` with a sliding-window limit
**Effort:** M. **Impact:** Long calls no longer "go silent forever"
after the 3rd brief stall. **Where:** `agent.py:296` and the engine in
`watchdogs/recovery.py`. Use "max 3 recoveries per 60 s sliding window"
instead of a per-call total. A 5-minute call with 4 well-spaced
recoveries should still be fully covered.

### 4.5 Clear stale buffers on every dropped turn
**Effort:** S. **Impact:** Removes the "agent answered the previous
question" failure class. **Where:** add buffer-clear lines next to
every `raise StopResponse()` in `on_user_turn_completed`
(`agent.py:1827, 1935, 2030, 2064, 2116, 2125, 2131, 2141, 2185`):
explicitly null `self._pending_rag_block`, `self._last_user_text`,
`self._last_user_ts`. The cleanup is cheap; the bug it prevents is
not.

### 4.6 Tighten TTS retry budget
**Effort:** S. **Impact:** Bound worst-case TTS dead-air at ~2 s instead
of ~10 s. **Where:** `agent.py:2559`. Drop `max_retry_per_tts` from 1
to 0 (skip primary retry, fall straight to `tts-1` on the first
timeout). Also add an explicit per-TTS request timeout via the OpenAI
client config — gpt-4o-mini-tts has no caller-set timeout today, so a
hung TCP socket can sit indefinitely.

### 4.7 Anchor the cached prefix more aggressively
**Effort:** M. **Impact:** Pushes the cache-eligible byte count from
7936 (current) toward 9000+, eliminating one source of the
turn-9 TTFT spike. **Where:** `agent.py:1693-1815`. The
content-normalisation pass at lines 1740-1752 only normalises before
the **last** user message, but turn N's "last user message" was
turn (N-1)'s "previous user message" — ensure the same normalisation
runs at write time, not just read time, so list-vs-str inconsistency
never enters chat_ctx in the first place.

### 4.8 Add a "behavioural reminder" pinned message at turn 4+
**Effort:** S. **Impact:** Counters the "agent forgets booking slots"
failure when the slot-filling exchange falls into the dropped middle
of `_windowed_items`. **Where:** new code in `_windowed_items`
(`agent.py:1644`). When the middle is dropped, append a synthesised
`[user]: "Earlier in this call I told you my name=X, doctor=Y, time=Z."`
message at the head/tail boundary. The flow manager already tracks
slot state (see `rag/action_flow.py`) so this is just a read.

### 4.9 EU-region Deepgram + Azure OpenAI for KSA callers
**Effort:** M (already partially present — see
`DEEPGRAM_BASE_URL` at line 2372 and `AZURE_OPENAI_ENDPOINT` at line
2489). **Impact:** -150 ms STT, -300 ms LLM TTFT. The configuration
is plumbed but not enabled in the current `.env`. Set
`DEEPGRAM_BASE_URL=https://api.eu.deepgram.com/v1/listen` and an Azure
endpoint in UAE North / Sweden Central. Worth doing once the prompt
compression and parallelism above are landed; otherwise the wins
overlap and you can't tell which lever is doing what.

### 4.10 Emit a per-call "long-call summary" at shutdown
**Effort:** S. **Impact:** Diagnostic — every long-call regression
becomes a single grep instead of a manual JSONL spelunk. **Where:**
`_write_metrics_run` at `agent.py:3029`. Add per-turn delta of
`prompt_tokens`, cumulative `agent_speaking_overlap_ms`, and a
boolean `recovery_storm_aborted` flag. Right now we have to read
the full JSONL to know whether a call hit the storm guard.

---

## 5. Suggested rollout order

| Order | Change | Why this order |
|-------|--------|----------------|
| 1 | 4.3 (`max_completion_tokens=120`) | One-line; eliminates the most user-visible bug class |
| 2 | 4.5 (clear buffers on drop)        | One-line per call site; defends against silent state corruption |
| 3 | 4.6 (TTS retry budget)             | Bounds worst-case dead air |
| 4 | 4.2 (prompt compression)           | High ROI; touches hot path; needs a regression read of all routes |
| 5 | 4.1 (parallel intent/FAQ/RAG)      | Material latency win on every knowledge turn |
| 6 | 4.4 (sliding-window recovery)      | Fixes the 3rd-recovery cliff for long calls |
| 7 | 4.7 (cache prefix anchoring)       | Pushes turn-9 TTFT spike away |
| 8 | 4.8 (booking-slot reminder)        | Fixes the "loop" UX from the prompt §BOOKING SLOT MEMORY |
| 9 | 4.9 (region cutover)               | Final 300–500 ms once the above land |
| 10 | 4.10 (long-call summary metric)   | Make sure we can measure the wins, not just feel them |

---

## 6. Open questions for the user

1. Confirm "5–7 turns / ~40 s" is wallclock from caller-greeting to the
   point of degradation, **not** turn 5–7 in any specific scenario
   (booking, FAQ, doctor lookup). The proposed fixes cover the
   knowledge-route path; the action-flow path has its own tuning
   (`rag/action_flow.py`) that I haven't traced here.
2. Is the degradation more "agent stops responding" (stall class →
   §4.4, §4.6 dominate), or "agent gives wrong / repetitive answers"
   (state-pollution class → §4.5, §4.8 dominate), or "agent feels slow"
   (latency class → §4.1, §4.2, §4.3 dominate)? The fixes line up
   differently in each case.
3. Confirm we have a real-call recording available for one of the
   degraded calls — pairing the JSONL trace at
   `metrics/run_<call_id>.jsonl` against the audio is the single
   fastest way to confirm which class dominates in production.
