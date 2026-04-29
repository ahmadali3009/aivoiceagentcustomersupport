"""
tool.py — LangChain-compatible function tool that exposes the hybrid retriever
to the LiveKit voice agent's LLM.

The LLM sees the function's docstring as its description and decides when to
call it based on the caller's question.  The tool is stateless from the LLM's
perspective — it returns a plain string that the LLM uses as grounded context.
"""

import json
import logging
from collections import deque
from time import perf_counter
from typing import Optional

from livekit.agents import function_tool

from rag.retriever import HybridRetriever, build_retriever

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singleton retriever
# Built once on the first tool call, then reused for the lifetime of the
# worker process.  Avoids re-downloading the SPLADE++ model and re-opening
# Pinecone connections on every invocation.
# ---------------------------------------------------------------------------
_retriever: Optional[HybridRetriever] = None

# ---------------------------------------------------------------------------
# Per-call RAG timings ring buffer.
# The metrics handler in agent.py drains this after each complete turn and
# publishes the entries to the room data channel for the Streamlit UI.
# ---------------------------------------------------------------------------
_rag_timings_log: deque = deque(maxlen=50)


def get_recent_rag_timings() -> list:
    """Return all buffered RAG timing records and clear the buffer."""
    items = list(_rag_timings_log)
    _rag_timings_log.clear()
    return items


def prewarm_retriever() -> None:
    """Force-initialize the HybridRetriever singleton during worker prewarm."""
    _get_retriever()


def _get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        logger.info("Initialising HybridRetriever singleton...")
        _retriever = build_retriever()
        logger.info("HybridRetriever ready.")
    return _retriever


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------

@function_tool
async def search_knowledge_base(query: str) -> str:
    """Search BioHealth's internal knowledge base for information about company
    services, projects, partnerships, healthcare technologies, and Vision 2030
    alignment. Use this whenever the caller asks a specific factual question
    about BioHealth that you don't already know. Works in both English and
    Arabic — pass the user's actual query, do not translate it."""

    t_start = perf_counter()
    retriever = _get_retriever()

    try:
        docs = await retriever.aretrieve(query)
    except Exception as exc:
        logger.error("RAG retrieval failed: %s", exc, exc_info=True)
        return "Knowledge base search failed. Answer from general knowledge."

    t_total_ms = round((perf_counter() - t_start) * 1000, 1)

    inner_timings = docs[0].metadata.get("_rag_timings", {}) if docs else {}

    logger.info(
        "Tool search_knowledge_base: query=%r | total=%dms | inner=%s | docs=%d",
        query[:80],
        t_total_ms,
        inner_timings,
        len(docs),
    )

    # Buffer timings for the agent to drain and publish to the UI.
    _rag_timings_log.append({
        "type":          "rag_metrics",
        "query":         query[:120],
        "tool_total_ms": t_total_ms,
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
        len(docs),
        len(formatted),
    )
    return formatted
