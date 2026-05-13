# Voice Agent Iteration 3 — Stable Message Graph + Ephemeral RAG Injection

## Context

Iteration 2 (Hard Gate + lexicon + echo filter) landed and is verified. The latest run [rag_metrics_20260430_122227.csv](metrics/) reveals the next bottleneck: **`prompt_cached_tokens=0` on every knowledge turn**, costing 600–800 ms of LLM TTFT.

| Row | Route | EOU ms | LLM TTFT ms | Prompt tokens | Cached tokens | Total ms |
|---|---|---|---|---|---|---|
| 1 | knowledge_rag | 578 | 1060 | 1857 | **0** | 1974 |
| 2 | knowledge_rag | 580 | 1277 | 1872 | **0** | 2203 |
| 3 | knowledge_rag | 575 | 1025 | 1886 | **0** | 1986 |
| 5 | knowledge_rag | 304 | 845 | 1852 | **0** | 1558 |
| 6 | knowledge_rag | 523 | 838 | 1928 | **0** | 1852 |
| 7 | knowledge_rag | 543 | 835 | 2005 | **0** | 1728 |

p50 silence-to-first-audio ≈ 1850 ms. **Target: ≤ 1100 ms p50.**

## Architectural insight (final)

> Optimal voice agents are **"stable system + stable conversation history + ephemeral per-turn augmentation"**.

OpenAI's prefix cache hashes the longest **byte-identical** prefix of the **whole** message sequence. Cache breaks if any message before the cache boundary differs by a single byte — including history.

This means even inlining RAG into the user message is **wrong if the mutation persists into history**:

```
turn 3 prompt = [system, user_q1+RAG_1, assistant_a1, user_q2+RAG_2, assistant_a2, user_q3+RAG_3]
                          ^^^^^         ^^^^^         ^^^^^         ^^^^^         ^^^^^
                          all different across turns → prefix never stabilises
```

**The correct architecture is ephemeral injection**:

```
chat history (PERSISTENT, byte-stable):
  [system, user_q1, assistant_a1, user_q2, assistant_a2, user_q3]

LLM payload at send-time only (ephemeral copy, never stored):
  [system, user_q1, assistant_a1, user_q2, assistant_a2, user_q3 + RAG_3]
                                                          ^^^ only this differs from history
```

Turn N+1's chat history still contains the ORIGINAL `user_q3` (no RAG block in it), so when we build turn N+1's payload, the prefix `[system, user_q1, ..., user_q3, assistant_a3]` is byte-identical to what was sent on turn N (everything except the final question). Cache hits.

## Pre-flight diagnostic before any code change

`prompt_cached_tokens=0` could be caused by system mutation, message-count drift, history mutation by RAG injection, or hidden formatting differences. Without proof, we'd be guessing. Step 0 logs the actual prompt graph so we know what's broken.

---

## Issues to fix

### Issue 1 — Prefix cache miss on every knowledge turn
`prompt_cached_tokens=0` on every `LLMMetrics`. Most likely cause: `turn_ctx.add_message(role="system", ...)` at [agent.py:_inject_rag_context line ~349](agent.py) PERSISTS into chat history, so each turn's history contains ALL prior turns' RAG blocks (each different) at varying positions.

### Issue 2 — RAG payload bigger than necessary
5 chunks × ~200 tokens = ~1000 tokens injected per turn. Independent of caching — directly inflates prefill cost.

### Issue 3 — `min_endpointing_delay=0.18` adds ~80 ms
Iteration 1 conservative setting. Hard Gate + lexicon make short Arabic robust without it.

---

## Recommended approach

### P0-Step 0 — Log prompt structure + prefix hashes (DIAGNOSTIC, no behaviour change)

**Why first**: without proof of where the cache breaks, every fix is a guess.

**What to record per turn**:
- Total messages in `turn_ctx`
- For each message: `role`, token count (via tiktoken), 60-char content prefix
- **Prefix hash** — `hashlib.sha256(serialise(turn_ctx[:k])).hexdigest()[:8]` for k = 1..N. Lets us spot the exact message index where prefix diverges between turns.
- **First divergence index** — for turn N≥2, the smallest k at which `prefix_hash_turn_N[k] != prefix_hash_turn_(N-1)[k]`.
- Whether any prior `system_RAG_*` blocks are still present in history (count messages with `role=="system"` excluding the bootstrap).

**Output**: `metrics/prompt_graph_<call_id>.json`, one entry per turn.

**Pass criteria for moving on**: from one 6-turn call we can read the file and identify exactly which message index is causing cache miss.

This is purely additive — zero risk to current behaviour.

### P0-1 — Ephemeral RAG injection (NEVER mutate `turn_ctx`)

Once Step 0 confirms the failure mode, implement **ephemeral injection**.

**What "ephemeral" means**: build the LLM message payload at send time, modify a copy of the last user message to include RAG, send to LLM, **never store the modified version back into chat_ctx**. Turn N+1's history then sees the original (un-RAG'd) `user_q_N`.

**LiveKit hook**: investigate which of these the framework offers (Step 0 reads the source to confirm):
- `Agent.llm_node()` — override to intercept the chat_ctx → messages serialisation
- `before_llm_node` callback — runs just before LLM is invoked
- Custom `LLM` wrapper that intercepts `chat()` calls

The fix MUST work via one of these. Whichever exists, the implementation is:

```python
# Pseudocode — exact API depends on LiveKit's hook surface (Step 0 will confirm)
async def _build_llm_payload(self, turn_ctx, retrieved_chunks):
    # Deep-copy the messages list so we never write back to history.
    messages = deepcopy(turn_ctx.messages)

    if retrieved_chunks:
        last = messages[-1]
        # Stable template (byte-identical structure every turn).
        last.content = (
            "Background information from the knowledge base "
            "(use to answer; do not announce that you searched):\n\n"
            f"{retrieved_chunks}\n\n"
            "---\n\n"
            f"Question:\n{last.content}"
        )

    return messages
```

**Strict requirements**:
- Deep-copy or build a fresh list. No mutation of original `turn_ctx`.
- The modified user message replaces the last entry of the COPY only.
- The template must be byte-stable (identical separators, no trailing whitespace, no random newlines).
- Zero new messages added — message count stays exactly `1 system + 2*N`.

**Why the previous draft was wrong**: it proposed mutating `new_message.text_content`. LiveKit may persist that mutation back into chat_ctx (this is exactly the bug the existing code already exhibits with `add_message`). Ephemeral copy is the only safe pattern.

**Expected impact**: turn 2's `prompt_cached_tokens` ≥ 800 (system + user_q1 + assistant_a1 portion). LLM TTFT 1000 ms → ~400 ms.

**Verification**: Step 0's prompt graph for turn 2's history must contain `user_q1` with original content (no RAG), AND turn 2's outgoing payload must contain `user_q2 + RAG_2`.

### P0-2 — Total RAG token budget (not per-chunk cap)

Per-chunk caps (the earlier draft's idea) waste tokens — some chunks are small, some redundant. Total-budget is more efficient.

**Sub-changes**:
- 2.1 [rag/retriever.py:108](rag/retriever.py) — `top_k_final=3 → 2`
- 2.2 New env var `RAG_MAX_TOTAL_TOKENS` (default 400). In `_build_llm_payload`, append retrieved chunks to a buffer until the next chunk would exceed the budget; stop. Use `tiktoken.get_encoding("cl100k_base")` (already imported at [rag/chunker.py](rag/chunker.py)).
- 2.3 Skip injection entirely if the top retrieved chunk's `dense_score < 0.55` — let the LLM answer from REFERENCE_BLOCK in the system prompt.

**Expected impact**: per-turn prompt 1900 → ~1300 tokens. Combined with P0-1: only ~500 tokens of fresh prefill per turn instead of 1900.

### P1-3 — Tune `min_endpointing_delay` in two steps

Earlier plan said `0.18 → 0.10` in one shot. Safer in two steps because Arabic phonology can bite back.

- Step 3a: `0.18 → 0.14` ([agent.py:AgentSession ~691](agent.py)). Run scripted test. Confirm `final_arrived_after_eou_ms` p95 ≤ 200 ms and no trailing-word regressions on the Arabic test cases.
- Step 3b: only if 3a passes, `0.14 → 0.10`.

**Expected impact**: 40 ms (3a) + 40 ms (3b) saved per turn. Either step is independently revertible.

### P2-4 — LLM model evaluation (NOT this iteration)

Model swap (`gpt-4.1-nano` → `gpt-4o-mini` or `gpt-4.1-mini`) deserves its own measurement pass. Reason to defer:
- LLM TTFT differences are model-dependent and region-dependent; the cache fix may make the current model fast enough.
- Multilingual quality (Arabic) is the real reason to consider 4o-mini, not raw TTFT.
- Should be evaluated AFTER P0 lands so the comparison isn't confounded by the cache miss.

Track as a follow-up: re-run the 6-turn test on each model, compare `llm_ttft_ms` p50 and a qualitative spot-check of Arabic replies.

---

## Combined expected impact (after Step 0 + P0-1 + P0-2 + P1-3)

| Metric | Current p50 | Target p50 |
|---|---|---|
| `silence_to_first_audio_ms` (knowledge_rag) | 1850 ms | ≤ 1200 ms |
| `llm_ttft_ms` | 1000 ms | ≤ 500 ms |
| `prompt_cached_tokens` (turn 2+) | 0 | ≥ 800 |
| `llm_prompt_tokens` per knowledge turn | 1900 | ≤ 1500 |
| EOU delay | 550 ms | ~450 ms |

Honest caveat: cache hit rate depends on LiveKit's serialisation and OpenAI's tolerance for whitespace. Step 0 prefix-hash logging is what proves the fix landed — not the theoretical analysis above.

---

## Critical files

- [agent.py](agent.py) — Step 0 prompt-graph logger; P0-1 ephemeral-injection hook (precise API depends on what Step 0 confirms is available); `min_endpointing_delay` step-down
- [rag/retriever.py](rag/retriever.py) — `top_k_final` reduction
- New `metrics/prompt_graph_*.json` — Step 0 diagnostic output

## Reusable functions / utilities

- `tiktoken.get_encoding("cl100k_base")` already used at [rag/chunker.py](rag/chunker.py); reuse for token counting and budget enforcement
- `hashlib.sha256` for prefix hashing (stdlib)
- `_state_clock` exposes `final_arrived_after_eou_ms` for P1-3 risk monitoring
- LLMMetrics already exposes `prompt_cached_tokens` — already captured in `_current_turn`; surface in `metrics/run_*.json` aggregates so cache-hit ratio is auditable per run

## What's NOT changing

- Static system prompt content (must stay byte-identical for cache hit)
- Filler / playback-lock window
- Hard Gate / lexicon / echo-drop filter
- Action flow persistence + drain
- `turn_ctx` itself — mutations are FORBIDDEN this iteration. Number of messages in chat history must stay zero-delta from current behaviour minus the existing `add_message` call we're removing.

---

## Verification protocol

### After Step 0 (diagnostic only)

1. Run a 6-turn call.
2. Read `metrics/prompt_graph_<call_id>.json`.
3. Look for these signals:
   - System-role RAG messages persisting across turns (message count grows)
   - `first_divergence_index` < 1 (prefix breaks at message 0 or earlier — system prompt drift)
   - `first_divergence_index` between turns 2 and 3 — indicates persistent RAG mutation in history
4. Use the prefix-hash table to identify the EXACT message index where prefix divergence starts.

### After P0-1 + P0-2 + P1-3a

1. Run [local_test.py](local_test.py); read 6-turn script from [data/test_qa_script.pdf](data/test_qa_script.pdf).
2. Inspect `metrics/run_*.json`:
   - From turn 2 onwards on knowledge_rag: `prompt_cached_tokens ≥ 600`
   - `llm_ttft_ms` p50 across knowledge turns: ≤ 500 ms
   - `silence_to_first_audio_ms` p50: ≤ 1300 ms (3a not 3b yet)
   - `llm_prompt_tokens` per turn: ≤ 1500
3. Inspect `metrics/prompt_graph_*.json`:
   - Message count constant across turns: `1 + 2*N` exactly
   - `first_divergence_index` is always at the LAST user message (i.e. only the fresh question diverges)
   - System prompt bytes IDENTICAL turn-over-turn
4. Compare against baseline `run_20260430T080107Z.json`:
   - No regression on canned turns (still ≤ 300 ms)
   - No regression on echo-drop coverage
   - `final_arrived_after_eou_ms` p95 ≤ 200 ms (validates 3a; gates 3b)

### After P1-3b (if 3a passes)

5. Re-run scripted call; confirm `final_arrived_after_eou_ms` p95 still ≤ 200 ms with `min_endpointing_delay=0.10`.
6. If trailing-word truncation reappears on any Arabic ≥4-token utterance, revert to 0.14.

---

## Out of scope (this iteration)

- LLM model swap — P2 follow-up after caching fix proves out
- Larger KB / multi-doc retrieval
- LiveKit v2.0 turn-handling migration
- Adding more rule-lexicon entries
- Mutating `turn_ctx` in any way (explicitly forbidden — this is THE bug we're fixing)

---

## Implementation order (strict)

1. **Step 0** — diagnostic logger only. Land + run + read the data.
2. **P0-1** — ephemeral injection. Only after Step 0 confirms the persistent-mutation failure mode AND we know which LiveKit hook to use.
3. **P0-2** — RAG token budget + score gate.
4. **P1-3a** — `min_endpointing_delay 0.18 → 0.14`. Verify, then 3b.

Do NOT batch — each step's verification gates the next.

---

## Awaiting approval

No code changes made. Step 0 (diagnostic logging) is purely additive and safe to land on approval. P0-1 lands only AFTER Step 0 data and the LiveKit hook for ephemeral injection are both confirmed.
