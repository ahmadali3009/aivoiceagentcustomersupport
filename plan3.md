# Voice Agent Iteration 3 — Cache Threshold + History Cap + Stuck-Turn Fix

## Context

Iteration 2 (Hard Gate + lexicon + echo filter) and Iteration 3 P0-1 (ephemeral RAG injection in `llm_node`) are landed and verified for correctness. The latest run [metrics/run_20260430T104537Z.json](metrics/) and [rag_metrics_20260430_144316.csv](metrics/) show the next bottleneck:

| Metric (knowledge_no_rag p50) | Latest | Plan2 target |
|---|---|---|
| `silence_to_first_audio_ms` | 1698–1852 ms | ≤ 1200 ms |
| `llm_ttft_ms` | 999–1025 ms | ≤ 500 ms |
| `prompt_cached_tokens` | **0 every turn** | ≥ 600 |
| `llm_prompt_tokens` | 840–998 | n/a |

Two new findings invalidate plan2's premise that ephemeral injection alone unlocks caching:

1. **Prompt size sits below 1024 tokens.** Plan2 assumed 1857-token prompts after RAG injection. In practice every knowledge turn routes to `knowledge_no_rag` (RAG fails the 0.55 score gate or returns empty), so prompts stay 840–998. OpenAI's prefix cache only activates at ≥1024 prompt tokens, so caching never engages and turn N+1 of a long call gets slower instead of faster.

2. **Stuck-turn after barge-in.** The 14:39:57 transcript ("هل" → user_stopped → user_speaking again with no agent reply) shows a fast new turn fires while `_inject_rag_context` is still mid-await. The `_is_stale_turn` guard correctly returns early, but `_install_prompt_for("full")` already cancelled the framework's preemptive run, so the new turn never gets a reply at all.

This iteration crosses the cache threshold, caps unbounded history growth, and fixes the stuck-turn bug.

---

## Issues to fix

### Issue 1 — Prompt below the 1024-token cache threshold

[metrics/prompt_graph_local-test-c2814324.json](metrics/) confirms `SYSTEM_INSTRUCTIONS_FULL` is only **723 tokens**. With a few short Arabic turns the total prompt ranges 840–998. The byte-stable prefix the cache hashes (system + early history) never reaches 1024 tokens during a typical call.

**Diagnosis is unambiguous**: `prompt_cached_tokens=0` on every turn, `first_divergence_index` always at the latest message (proving the prefix IS stable — the cache fix from plan2 P0-1 is correct). The cache simply cannot engage at this token count.

### Issue 2 — Unbounded chat history growth

`llm_node` deep-copies `chat_ctx.items` and forwards every turn the call has accumulated. By turn 6 in the prompt graph there are 12 messages totalling ~1100 tokens of content. By minute 10 the prompt is many KB. There is no upper bound on history length, so:
- Per-turn prefill cost grows linearly with call duration.
- Even after Issue 1 lands, long calls bleed back to high TTFT because the cacheable prefix shifts as more history accumulates between system and current turn.

### Issue 3 — Stuck turn after fast barge-in

[agent.py:767-772](agent.py) — `on_user_turn_completed` calls `_install_prompt_for("full")` BEFORE the staleness check, then awaits `_inject_rag_context`. If a barge-in starts a new turn during retrieval, both staleness guards (after `install_prompt_for` and inside `_inject_rag_context`) return None silently. The framework's preemptive generation was already invalidated by the prompt swap and chat-ctx mutation timing, so the new turn produces no reply at all.

### Issue 4 — Sequential pre-LLM work on the knowledge path

[agent.py:702-770](agent.py) runs intent → FAQ → retrieval strictly sequentially. The comment defends this for canned/action turns (short-circuiting saves work), but **on the knowledge path all three run anyway**. FAQ-match and retriever each pay their own ~80–150 ms — both share the same embedding LRU cache, so concurrent execution adds no API-burst risk.

### Issue 5 — `min_endpointing_delay` 0.14 → 0.10 gate is satisfied

Plan2 §P1-3b gated step-down on `final_arrived_after_eou_ms` p95 ≤ 200 ms. Latest run shows **p95 = 169.6 ms**. Gate passed; the second step is unlocked.

### Issue 6 — TTS cold WebSocket on first turn (Optional, P1)

`_llm_warmup_ping` warms OpenAI but no Cartesia equivalent exists. First knowledge turn pays ~150 ms of WS handshake on top of the normal `tts_ttfb_ms`.

---

## Recommended approach

### P0-1 — Cross the 1024-token cache threshold

**Pad `REFERENCE_BLOCK`** at [agent.py:152-188](agent.py) with ~150 byte-stable tokens of receptionist style/transition examples. The added bytes are "free" because from turn 2 onward they're served from the prefix cache.

**Why padding REFERENCE_BLOCK and not adding a separate message**: the system prompt is the most stable part of every request. New tokens added there fold into the cacheable prefix from the very first turn. Adding a per-turn system message would re-introduce the byte-instability plan2 just eliminated.

**Strict requirements**:
- The added text must be byte-stable (no timestamps, no per-call substitutions, no random ordering).
- Content should be on-topic: example phrasings of warm greetings, polite transitions, a few code-switch examples — material the LLM can reference but that doesn't override behaviour from `SYSTEM_INSTRUCTIONS_CORE`.
- Token-count target: 1100–1150 system tokens after padding (currently 723) so total per-turn prompt is comfortably ≥1024 from turn 1.

**Verification**: `prompt_cached_tokens ≥ 600` from turn 2 onward. Already instrumented at [agent.py:1154](agent.py).

### P0-2 — Cap chat history growth (sliding window in `llm_node`)

In [agent.py:576](agent.py), after the deep-copy of `chat_ctx.items`:

```
keep = system_messages + last_N_pairs (N=8 user/assistant pairs)
older items → drop entirely  (simpler than summarisation; revisit if quality degrades)
```

**Why drop, not summarise**: a "Earlier in this call: …" summary would either be regenerated each turn (byte-unstable, breaks cache) or pinned once (potentially wrong as the call evolves). Dropping is byte-stable: turns 1..N stay identical between consecutive requests until the window slides past them.

**Window size**: 8 pairs covers a typical 90-second context window. Tunable via `CHAT_HISTORY_MAX_PAIRS` env var.

**Strict requirements**:
- Always keep all `role=system` messages (the persistent instructions).
- Drop in pairs (user + matching assistant) so context stays coherent.
- Operate on the deep-copy only — never mutate the real chat_ctx.

### P0-3 — Fix the stuck-turn-after-barge-in bug

In [agent.py:767-772](agent.py):

1. Move `_install_prompt_for("full")` to AFTER the staleness check, OR make it a no-op when `_is_stale_turn(turn_id)` is true.
2. On stale-return at any guard inside `on_user_turn_completed`, do not silently return — the framework's preemptive run is already invalidated. Instead, set `self._pending_rag_block = None` and let the new turn re-enter fresh.

The minimal fix: reorder the staleness check to run *before* `_install_prompt_for`, so a stale turn never mutates the persistent prompt of the new turn.

### P1-4 — Parallelize FAQ + retrieval on the knowledge path

In [agent.py:756](agent.py), after intent classifies as knowledge:

```python
faq_task = asyncio.create_task(self._faq_matcher.match(text))
inject_task = asyncio.create_task(self._inject_rag_context(turn_ctx, text, turn_id=turn_id))
faq_hit, injected = await asyncio.gather(faq_task, inject_task)
if faq_hit is not None: ... cancel inject, say faq, StopResponse
```

Saves ~80–150 ms on every knowledge turn. Both already share the embedding LRU cache so concurrent execution doesn't increase API burst.

**Strict requirement**: if FAQ wins, the retrieval task must be cancelled cleanly. If retrieval has already populated `_pending_rag_block`, clear it before raising StopResponse so the next LLM-bound turn doesn't pick up stale RAG.

### P1-5 — `min_endpointing_delay` 0.14 → 0.10

[agent.py:1082](agent.py). One-line change. Saves ~40 ms. Reverse if `final_arrived_after_eou_ms` p95 climbs above 200 ms.

### P1-6 — Cartesia TTS warmup (optional, low risk)

In [agent.py:1657](agent.py)'s `prewarm`, alongside `_llm_warmup_ping`, add a 1-character synth via the Cartesia HTTP API. Discard the audio. Saves ~150 ms first-turn TTS TTFB. Tolerant to failure.

---

## Out of scope (this iteration)

- **Lowering `RAG_MIN_INJECT_SCORE`** — once history is bounded, persistent `knowledge_no_rag` no longer bleeds tokens, so the score gate can stay conservative.
- **Removing `tools=[search_knowledge_base]`** — small win (~80–150 prompt tokens). Defer until after measuring P0 impact.
- **Region/model swap (Azure UAE, gpt-4o-mini benchmark)** — only meaningful with hot cache as the comparison baseline. Defer to P2.
- **Larger KB / multi-doc retrieval** — different problem.
- **LiveKit v2 turn-handling migration** — wait for v2.0.

---

## Critical files

- [agent.py:152-188](agent.py) — `REFERENCE_BLOCK` padding (P0-1)
- [agent.py:576-650](agent.py) — `llm_node` sliding-window history cap (P0-2)
- [agent.py:702-770](agent.py) — `on_user_turn_completed` staleness reorder + parallel gather (P0-3, P1-4)
- [agent.py:1082](agent.py) — `min_endpointing_delay` (P1-5)
- [agent.py:1657-1679](agent.py) — `prewarm` Cartesia warmup (P1-6)

## Reusable utilities

- `tiktoken.get_encoding("cl100k_base")` already loaded at [agent.py:240-245](agent.py) — reuse for token counting if needed during padding sizing.
- Existing `_log_prompt_graph` at [agent.py:248-320](agent.py) already records `prompt_cached_tokens` indirectly via `LLMMetrics` — verification is reading existing output, no new instrumentation needed.
- `Agent.default.llm_node` at [agent.py:591](agent.py) is the framework fall-through, already used.

## What is NOT changing

- Static system-prompt CORE content (must stay byte-identical for cache).
- Hard Gate / lexicon / echo-drop filter.
- Ephemeral RAG injection architecture (keep mutating only the deep-copy).
- `turn_ctx` itself (mutations remain forbidden).
- Filler / playback-lock window logic.
- `_install_prompt_for` idempotency.

---

## Verification protocol

### After P0-1 (cache padding)

1. Run [local_test.py](local_test.py); read 6-turn script from [data/test_qa_script.pdf](data/test_qa_script.pdf).
2. Inspect `metrics/run_*.json`:
   - From turn 2 onwards on knowledge_rag/no_rag: `prompt_cached_tokens ≥ 600`.
   - `llm_ttft_ms` p50 across knowledge turns ≤ 600 ms.
3. Inspect `metrics/prompt_graph_*.json`:
   - System message tokens ≥ 1100.
   - `first_divergence_index` is always at the LAST user message — confirms only the fresh question diverges.
   - Total per-turn prompt ≥ 1024.

### After P0-2 (history cap)

4. Run a 12-turn scripted call.
5. Confirm `msg_count` in `prompt_graph_*.json` plateaus at `1 system + 16 = 17` (or N=8×2 + 1) instead of growing unbounded.
6. `llm_ttft_ms` should stay flat across turns 8 → 12 instead of climbing.
7. `prompt_cached_tokens` should remain ≥ 600 across the windowed call (cache hits the system + earliest retained pairs).

### After P0-3 (stuck-turn fix)

8. Manually trigger a barge-in: speak query A, immediately barge in with query B before agent replies.
9. Confirm agent replies to query B (not silent, not query A's stale answer).
10. `metrics/run_*.json` shows two turns recorded, no orphaned `route_decision=knowledge_no_rag` with no LLM TTFT.

### After P1-4 (parallel pre-LLM)

11. `eou_to_llm_ttft_ms − llm_ttft_ms` (= pre-LLM time) should drop ~80–150 ms.

### After P1-5 (endpointing 0.10)

12. `final_arrived_after_eou_ms` p95 stays ≤ 200 ms — revert if it climbs.

### Combined target

| Metric | Now | After P0+P1 |
|---|---|---|
| `silence_to_first_audio_ms` p50 | 1698–1852 | ≤ 1100 |
| `llm_ttft_ms` p50 (turn 2+) | 999–1025 | ≤ 500 |
| `prompt_cached_tokens` | 0 | ≥ 600 |
| Long-call TTFT drift | grows | flat |

Honest caveat: cache hit ratio depends on OpenAI's tolerance for whitespace differences and on `tools=[]` being byte-stable. If after P0-1 we still see `prompt_cached_tokens=0`, escalate to P0-1b (set `prompt_cache_key` on the OpenAI request via `lk_openai.LLM(...)` for shard pinning) before tuning the padding further.

---

## Implementation order (strict)

1. **P0-1** — pad REFERENCE_BLOCK. Run, verify `prompt_cached_tokens > 0`.
2. **P0-3** — stuck-turn reorder. Run barge-in test, confirm no orphan turns.
3. **P0-2** — sliding history window. Run 12-turn call, confirm flat TTFT.
4. **P1-4** — parallel FAQ + retrieval.
5. **P1-5** — endpointing 0.14 → 0.10 (gated on p95 still ≤ 200 ms).
6. **P1-6** — TTS warmup ping.
7. Re-measure; decide on P2 region/model evaluation.

Do NOT batch — each step's verification gates the next.

---

## Awaiting approval

No code changes made. P0-1 (REFERENCE_BLOCK padding) lands first; subsequent steps gated on verification.
