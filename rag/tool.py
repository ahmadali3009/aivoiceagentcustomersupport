"""
tool.py — LangChain-compatible function tool that exposes the retriever to
the LiveKit voice agent's LLM, plus singletons for the intent classifier and
FAQ matcher.

The LLM sees `search_knowledge_base` and decides when to call it. Intent
classification and FAQ shortcutting happen earlier (in agent.on_user_turn_completed)
so when this tool fires, the turn really did need RAG.
"""

import asyncio
import logging
from collections import deque
from time import perf_counter
from typing import Optional

from livekit.agents import function_tool

from rag.faq import FaqMatcher
from rag.intent import IntentClassifier
from rag.retriever import HybridRetriever, build_retriever

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singletons. Built once at prewarm (or lazily on first call as a fallback).
# ---------------------------------------------------------------------------
_retriever: Optional[HybridRetriever] = None
_intent_classifier: Optional[IntentClassifier] = None
_faq_matcher: Optional[FaqMatcher] = None

# Buffered RAG timings — drained by the metrics handler in agent.py per turn.
_rag_timings_log: deque = deque(maxlen=50)


def get_recent_rag_timings() -> list:
    items = list(_rag_timings_log)
    _rag_timings_log.clear()
    return items


# ---------------------------------------------------------------------------
# Phase 0.3 — Two-phase prewarm.
#
#   prewarm_retriever()         — sync, called by LiveKit before any calls.
#                                 Builds the three singletons + KB-matrix
#                                 load. Fast (~500ms) and cannot exceed the
#                                 LiveKit 10s IPC budget.
#
#   prewarm_background_async()  — slow, awaited as a fire-and-forget task
#                                 from entrypoint(). Embeds the preseed
#                                 query list + intent prototypes + FAQ
#                                 prototypes (~2-9s). First caller turn
#                                 benefits from cache hits if it lands
#                                 after this completes.
#
# Tolerant: any failure here logs and falls back to lazy init at call time.
# ---------------------------------------------------------------------------
def prewarm_retriever() -> None:
    """Phase 0.3 fast prewarm. Build singletons + KB matrix only."""
    global _retriever, _intent_classifier, _faq_matcher
    try:
        if _retriever is None:
            logger.info("Prewarm: building retriever singleton...")
            _retriever = build_retriever()
        if _intent_classifier is None:
            _intent_classifier = IntentClassifier(_retriever)
        if _faq_matcher is None:
            _faq_matcher = FaqMatcher(_retriever)
        asyncio.run(_async_prewarm_fast())
        logger.info(
            "Prewarm fast-path complete | singletons + KB matrix ready. "
            "Preseed runs in background from entrypoint()."
        )
    except Exception:
        logger.exception("Prewarm failed (non-fatal — components will lazy-init on first call)")


async def _async_prewarm_fast() -> None:
    """Fast prewarm body — only loads the KB matrix into RAM."""
    assert _retriever is not None
    await _retriever.preload_minimal()


async def prewarm_background_async() -> None:
    """Slow prewarm: preseed retriever cache + embed intent/FAQ prototypes.

    Phase 0.3 — Called as fire-and-forget from agent.entrypoint() so the
    LiveKit IPC handshake (10s budget) is never blocked by this work. The
    retriever's _build_clients is loop-aware and will rebuild for the
    entrypoint loop on first use, so running this in a different loop than
    prewarm_retriever() is safe.
    """
    if _retriever is None or _intent_classifier is None or _faq_matcher is None:
        logger.warning(
            "prewarm_background_async called before singletons exist — skipping"
        )
        return
    try:
        # Sequential is fine: intent and FAQ prototype embeds reuse the
        # retriever's shared LRU cache, so the second + third passes mostly
        # hit cached vectors after the preseed warms them.
        await _retriever.preload_preseed()
        await _intent_classifier.preload()
        await _faq_matcher.preload()
        logger.info(
            "Background prewarm complete | preseed + intent prototypes + FAQ prototypes ready."
        )
    except Exception:
        logger.exception("Background prewarm failed (non-fatal)")


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        logger.info("Lazy-init: HybridRetriever singleton...")
        _retriever = build_retriever()
    return _retriever


def get_intent_classifier() -> IntentClassifier:
    global _intent_classifier
    if _intent_classifier is None:
        _intent_classifier = IntentClassifier(get_retriever())
    return _intent_classifier


def get_faq_matcher() -> FaqMatcher:
    global _faq_matcher
    if _faq_matcher is None:
        _faq_matcher = FaqMatcher(get_retriever())
    return _faq_matcher


# ---------------------------------------------------------------------------
# Tool — exposed to the LLM. Cancellable: if LiveKit cancels the parent task
# (e.g. caller barges in), the inflight retrieval stops cleanly.
# ---------------------------------------------------------------------------
@function_tool
async def search_knowledge_base(query: str) -> str:
    """Search BioHealth's internal knowledge base for information about company
    services, projects, partnerships, healthcare technologies, and Vision 2030
    alignment. Use this whenever the caller asks a specific factual question
    about BioHealth that you don't already know. Works in both English and
    Arabic — pass the user's actual query, do not translate it."""

    t_start = perf_counter()
    retriever = get_retriever()

    try:
        docs = await retriever.aretrieve(query)
    except asyncio.CancelledError:
        logger.info("search_knowledge_base cancelled mid-flight (caller interrupted)")
        raise
    except Exception as exc:
        logger.error("RAG retrieval failed: %s", exc, exc_info=True)
        return "Knowledge base search failed. Answer from general knowledge."

    t_total_ms = round((perf_counter() - t_start) * 1000, 1)
    inner_timings = docs[0].metadata.get("_rag_timings", {}) if docs else {}

    logger.info(
        "Tool search_knowledge_base: query=%r | total=%dms | inner=%s | docs=%d",
        query[:80], t_total_ms, inner_timings, len(docs),
    )

    _rag_timings_log.append({
        "type":          "rag_metrics",
        "query":         query[:120],
        "tool_total_ms": t_total_ms,
        "strategy":      docs[0].metadata.get("_rag_strategy") if docs else None,
        **inner_timings,
    })

    if not docs:
        return "No relevant information found in the knowledge base."

    chunks = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        chunks.append(f"[Source: {source}]\n{doc.page_content}")

    formatted = "Context from BioHealth knowledge base:\n\n" + "\n\n".join(chunks)
    logger.info(
        "search_knowledge_base: returning %d chunk(s), %d chars total",
        len(docs), len(formatted),
    )
    return formatted
