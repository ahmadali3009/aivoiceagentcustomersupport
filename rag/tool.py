"""
tool.py — LangChain-compatible function tool that exposes the hybrid retriever
to the LiveKit voice agent's LLM.

The LLM sees the function's docstring as its description and decides when to
call it based on the caller's question.  The tool is stateless from the LLM's
perspective — it returns a plain string that the LLM uses as grounded context.
"""

import logging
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

    logger.info("search_knowledge_base called | query='%s'", query[:80])

    retriever = _get_retriever()
    results = await retriever.aretrieve(query)

    if not results:
        logger.info("search_knowledge_base: no results returned")
        return "No relevant information found in the knowledge base."

    chunks = []
    for doc in results:
        source = doc.metadata.get("source", "unknown")
        chunks.append(f"[Source: {source}]\n{doc.page_content}")

    formatted = "Context from BioHealth knowledge base:\n\n" + "\n\n".join(chunks)
    logger.info(
        "search_knowledge_base: returning %d chunk(s), %d chars total",
        len(results),
        len(formatted),
    )
    return formatted
