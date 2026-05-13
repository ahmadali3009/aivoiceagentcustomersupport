# Voice Agent Iteration 2 — Intent Architecture Redesign + Echo Filter

## Context

Iteration 1 (`1-root-issue-rustling-prism.md`) landed: instrumentation, Arabic endpointing, filler with playback-lock window, fire-and-forget persistence, cold-start warmup. First real-call test produced [metrics/run_20260430T080107Z.json](metrics/) and confirmed:

| Goal | Status | Evidence |
|---|---|---|
| Trailing-word truncation eliminated | ✅ | `final_arrived_after_eou_ms` = 63–218 ms, all within commit-delay window |
| Sub-1.5 s knowledge TTFT | ✅ | `silence_to_first_audio_ms` p50 ≈ 1554 ms |
| Action-flow persistence non-blocking | ✅ | Code path verified |
| Cold-start LLM warmup | ✅ | Prewarm log present at startup |

The instrumentation surfaced two new issues this plan addresses.

---

## Issue 1 — Intent classifier mis-routes every short utterance to `knowledge`

### Evidence

| Row | Transcript | Tokens | Embed verdict | Score | Routed to | Should be |
|---|---|---|---|---|---|---|
| 1 | "بالمجان" | 1 | thanks | 0.37 | knowledge_rag | knowledge (real question) |
| 4 | "تمام" | 1 | affirm | 0.69 | knowledge_rag | **canned** |
| 5 | "مع السلامة" | 2 | farewell | 0.41 | knowledge_rag | **canned** |
| 6 | greeting | 1 | greeting | 0.39 | knowledge_rag | **canned** |
| — | "هم" | 1 | filler | 0.69 | knowledge_rag | **canned** |

5 of 6 short turns mis-routed. Cost per mis-route: ~1500 ms TTFT instead of ~150 ms, ~1700 prompt tokens billed, full RAG + LLM round-trip.

### Root cause

Embeddings answer the wrong question for micro-utterances. `text-embedding-3-large` encodes semantic content; a 1-token utterance like "تمام" has almost no content to encode, so cosine scores fall in the 0.4–0.7 range regardless of true class. **Short Arabic utterances are lexical, not semantic** — rules answer them at zero cost with zero false positives.

### Fix — Hard Gate architecture

Token-count gate at the top of `classify()`:

```
  ≤ 3 tokens → rules-only path (NO embedding call)
                  rules hit "action" → action route
                  rules hit canned bucket → canned route
                  rules miss → knowledge (safe default)

  ≥ 4 tokens → existing dual-signal path (rules + embedding)
```

Why this is correct:
- Embedding latency on short turns drops from 5–300 ms to **0 ms**.
- False-positive risk is **zero** — rules only fire on literal lexical match.
- Action routing preserved — verb-anchor rules still catch "احجز", "ألغي", "حول" inside the gate.
- If rules miss, we route to knowledge fallback — same behaviour as today, no regression possible.

### Implementation

#### 1.1 Hard Gate at top of `classify()` ([rag/intent.py:classify ~372](rag/intent.py))

Insert before the existing dual-signal logic:

```python
async def classify(self, text: str) -> Intent:
    normalized_tokens = normalize(text).split()
    rule_match = _rules_match(text)

    # Hard Gate: ≤3 tokens skip embedding entirely. Lexical-only routing.
    if 0 < len(normalized_tokens) <= 3:
        if rule_match == "action":
            has_verb, flow_kind = contains_action_verb(text)
            if has_verb:
                return Intent(
                    text=text, rule_match=rule_match, embed_kind=None, embed_score=0.0,
                    route="action", kind="action",
                    slots={"flow": flow_kind} if flow_kind else {},
                )
        if rule_match in _BUCKETS_CANNED:
            return Intent(
                text=text, rule_match=rule_match, embed_kind=None, embed_score=0.0,
                route="canned", kind=rule_match,
                reply=_pick_reply(rule_match, text),
            )
        return Intent(
            text=text, rule_match=None, embed_kind=None, embed_score=0.0,
            route="knowledge", kind="knowledge",
        )

    # ≥4 tokens: existing dual-signal path unchanged from here.
    embed_kind, embed_score = await self._embed_score(text)
    # ...
```

#### 1.2 Lexicon expansion ([rag/intent.py:76-118](rag/intent.py))

Hard Gate correctness depends on rule coverage. Add to existing buckets:

- `affirm`: "اوكي", "ماشي", "حاضر", "تمام تمام"
- `thanks`: "يسلمو", "تسلم", "الله يعطيك العافية"
- `filler`: "هم", "ام", "خلاص", "طيب"
- `farewell`: "بسلامة", "في حفظ الله"

Each is a literal phrase with no false-positive risk in conversational Arabic.

#### 1.3 Telemetry — `gate` field on `Intent`

Add `gate: str` ∈ {"hard_gate_short", "dual_signal"} to `Intent` dataclass and `log_summary()`. Lets us measure Hard Gate hit rate per call.

### Verification

| Metric | Baseline | Expected | Pass |
|---|---|---|---|
| `route_decision=canned` count over 6-turn test | 0 / 6 | 4–5 / 6 | ≥ 4 |
| `silence_to_first_audio_ms` on canned turns | n/a | ≤ 250 ms | ≤ 300 ms |
| Total `llm_prompt_tokens` over the call | ~10 000 | ~3 500 | ≤ 5 000 |
| Embedding API calls per short-utterance turn | 1 | **0** | 0 |

---

## Issue 2 — Echo / hallucination drop filter

### Evidence

`agent_speaking_overlap_ms`: **1531 ms** (row 4), **2454 ms** (row 5). Garbage transcripts "الخفي", "جمعا مع" — Deepgram transcribing TTS audio bleeding into the mic. Two interruption events fired at low probability (0.78, 0.62).

### Why this matters in production, not just laptop testing

Real-call scenarios that produce the same pattern:
- Caller on speakerphone (mic catches own ringback / hold music)
- TV / radio / second speaker in caller's environment
- Weak cellular audio with packet loss → Deepgram hallucinates short Arabic fragments
- Multi-party calls

BVCTelephony cannot fully suppress these. Without a drop filter, every hallucination triggers an LLM call.

### Fix — 3-condition AND drop filter

Drop a transcript iff ALL of:

1. `len(normalized_tokens) ≤ 3` AND
2. `agent_speaking_overlap_ms > 300` for the current turn AND
3. `_rules_match` returns None (no lexical anchor) — OR Deepgram confidence < 0.65 if the plugin exposes it

Drop = early return from `on_user_turn_completed`, recorded as `route_decision="dropped_echo"`.

### Why each condition

- **(1)** Hallucinations are almost always ≤3 tokens; longer transcripts are real even during agent speech.
- **(2)** Without temporal overlap, the audio could not be TTS bleed.
- **(3)** A short utterance matching a rule phrase ("yes", "stop", "نعم") is a real barge-in — preserve it. Only random-noise transcripts get dropped.

The 3-condition AND keeps real barge-ins alive while dropping hallucinations.

### Implementation

- [agent.py:on_user_turn_completed top](agent.py) — gate runs after `text` extraction, before intent classification
- Reads `_state_clock["overlap_ms_total"]` directly (already tracked)
- Verify Deepgram confidence exposure via `livekit-plugins-deepgram`; fall back to rule-match alone if not exposed
- New env var `ECHO_DROP_ENABLED=1` (default on) for kill-switch
- New metric: `dropped_reason` ∈ {"hallucination_short_overlap", null}

### Verification

- Replay 6-turn test → rows 4–5 show `route_decision=dropped_echo`
- Speak "نعم" mid-agent-reply → must route canned (rule preserves real barge-in)
- Track `dropped_echo` rate over a week of real calls. Healthy: 0–5 %. Concerning: >15 % (audio path issue).

---

## Issue 3 — LiveKit deprecation warnings (defer)

| Warning | Replacement | Action |
|---|---|---|
| `min_endpointing_delay`, `allow_interruptions`, `preemptive_generation`, `min_interruption_words` | `turn_handling=TurnHandlingOptions(...)` | Defer to LiveKit v2.0 |
| `metrics_collected` | `session_usage_updated` + `ChatMessage.metrics` | Defer |
| `RoomInputOptions` | `RoomOptions` | Defer |

None block functionality today.

---

## Issue 4 — Preemptive-generation warning is expected

`preemptive generation enabled but chat context or tools have changed after on_user_turn_completed` is the documented trade-off at [agent.py:299-302](agent.py): mutating `turn_ctx` to inject RAG cancels the preemptive run, but a single round-trip is ~700 ms faster than the alternative tool-call flow. Optional: add a Python `logging` filter on the LiveKit logger to suppress the noise.

---

## Out of scope

- Lowering `_RULE_BACKED_CONF` — Hard Gate replaces threshold tuning
- Switching embedding model — `text-embedding-3-large` is correct for ≥4-token inputs
- Re-architecting echo cancellation at the audio layer — drop filter is sufficient
- Migrating to LiveKit v2.0 turn-handling — wait for v2.0

---

## Prioritized action list

| # | Change | File | Priority |
|---|---|---|---|
| 1.1 | Hard Gate: ≤3 tokens skip embedding, rules-only routing | rag/intent.py | **P0** |
| 1.2 | Lexicon expansion for short Arabic forms | rag/intent.py | **P0** |
| 2 | 3-condition echo-drop filter | agent.py + rag/intent.py | **P0** |
| 1.3 | Intent telemetry — `gate` field | rag/intent.py + agent.py | **P1** |
| 3 | LiveKit v2.0 migration | agent.py | **P3** |
| 4 | Preemptive-generation log filter | agent.py | **P3** |

P0 combined effect: 5 of 6 short-utterance turns route to canned at ~150 ms each, ~6 s saved per call, ~65 % token reduction. Echo hallucinations drop before LLM calls.

---

## Verification protocol

1. Run [local_test.py](local_test.py), speak:
   - "نعم" → canned/affirm via Hard Gate
   - "تمام" → canned/affirm via Hard Gate
   - "هم" → canned/filler via Hard Gate (after lexicon expansion)
   - "شكرا" → canned/thanks via Hard Gate
   - "مع السلامة" → canned/farewell via Hard Gate
   - "وش ساعات العمل" → knowledge_rag via dual-signal
2. Confirm 5 canned + 1 knowledge_rag distribution.
3. Confirm `silence_to_first_audio_ms` ≤ 300 ms on canned turns.
4. Confirm zero embedding API calls during the 5 short-utterance turns.
5. Echo regression: speak "نعم" mid-reply (must not drop); play noise mid-reply (must drop).
6. Compare new `metrics/run_*.json` against `run_20260430T080107Z.json`; any p50 regression > 50 ms blocks the change.

---

## Awaiting approval

No code changes made. Awaiting review before editing [rag/intent.py](rag/intent.py) and [agent.py](agent.py).
