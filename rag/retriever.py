"""
retriever.py — Production hybrid retriever for the BioHealth RAG pipeline.

Architecture:
  1. Dense retrieval  — OpenAI text-embedding-3-large → Pinecone ANN search
  2. Sparse retrieval — SPLADE++ (local, free) → Pinecone sparse search
  3. Fusion          — Reciprocal Rank Fusion merges both ranked lists
  4. Reranking       — Cohere rerank-multilingual-v3.0 picks the best chunks

This pattern consistently outperforms either dense-only or BM25-only retrieval,
especially for domain-specific corpora in multiple languages.
"""

import asyncio
import logging
import os
import time
from contextlib import contextmanager
from time import perf_counter
from typing import Any

import cohere
from fastembed import SparseTextEmbedding
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone

logger = logging.getLogger(__name__)


@contextmanager
def _timer(label: str, timings: dict):
    """Records elapsed milliseconds for a code block into the given dict."""
    start = perf_counter()
    try:
        yield
    finally:
        timings[label] = round((perf_counter() - start) * 1000, 1)


# Standard RRF constant — empirically chosen to dampen the influence of very
# high ranks. k=60 is the de-facto default across the research literature.
_RRF_K = 60


class HybridRetriever:
    """
    Hybrid dense + sparse retriever with RRF fusion and multilingual reranking.

    Dependencies are injected so the class is testable and the caller controls
    client lifecycle (connection pooling, retries, etc.).
    """

    def __init__(
        self,
        pinecone_client: Pinecone,
        dense_index_name: str,
        sparse_index_name: str,
        dense_embedder: OpenAIEmbeddings,
        sparse_embedder: SparseTextEmbedding,
        cohere_client: cohere.AsyncClient,
        top_k_retrieval: int = 20,
        top_k_final: int = 3,
        min_score: float = 0.3,
    ) -> None:
        # Resolve index handles once at construction time — Index objects are
        # lightweight wrappers around the index name and are safe to reuse.
        self.dense_index = pinecone_client.Index(dense_index_name)
        self.sparse_index = pinecone_client.Index(sparse_index_name)

        self.dense_embedder = dense_embedder
        self.sparse_embedder = sparse_embedder
        self.cohere_client = cohere_client

        self.top_k_retrieval = top_k_retrieval
        self.top_k_final = top_k_final
        self.min_score = min_score

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sparse_to_pinecone(self, fastembed_output: Any) -> dict:
        """
        Convert a FastEmbed SparseEmbedding object to Pinecone's expected format.

        Pinecone sparse vectors require {"indices": [int, ...], "values": [float, ...]}.
        FastEmbed returns a SparseEmbedding with .indices and .values attributes.
        """
        result = next(iter(fastembed_output))  # embed() returns a generator
        return {
            "indices": [int(i) for i in result.indices],
            "values":  [float(v) for v in result.values],
        }

    def _apply_rrf(
        self,
        dense_matches: list[dict],
        sparse_matches: list[dict],
    ) -> list[dict]:
        """
        Merge two ranked result lists using Reciprocal Rank Fusion.

        RRF merges rankings without needing to normalise raw scores from
        different systems (cosine similarity vs. SPLADE++ dot product have
        different scales and distributions). The formula is:

            score(doc) = Σ  1 / (k + rank_in_list)

        where k=60 dampens the advantage of top-ranked documents just enough
        to let high-quality lower-ranked documents surface. This is the
        de-facto standard for hybrid search fusion and is proven robust across
        domains, languages, and embedding models.

        Documents are identified by their Pinecone vector ID. Duplicates
        across lists accumulate scores from both lists — the intended behaviour.
        """
        scores: dict[str, float] = {}
        metadata_map: dict[str, dict] = {}

        for rank, match in enumerate(dense_matches, start=1):
            vid = match["id"]
            scores[vid] = scores.get(vid, 0.0) + 1.0 / (_RRF_K + rank)
            metadata_map[vid] = match.get("metadata", {})

        for rank, match in enumerate(sparse_matches, start=1):
            vid = match["id"]
            scores[vid] = scores.get(vid, 0.0) + 1.0 / (_RRF_K + rank)
            if vid not in metadata_map:
                metadata_map[vid] = match.get("metadata", {})

        fused = sorted(scores.keys(), key=lambda v: scores[v], reverse=True)
        return [
            {"id": vid, "rrf_score": scores[vid], "metadata": metadata_map[vid]}
            for vid in fused[: self.top_k_retrieval]
        ]

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def aretrieve(self, query: str) -> list[Document]:
        """
        Run the full hybrid retrieval pipeline for a voice-agent query.

        Returns a ranked list of LangChain Documents (best first), each with
        all original Pinecone metadata plus a "rerank_score" field.
        Returns [] if anything fails — RAG must never crash the voice agent.
        If retrieval fails the agent answers from its own system-prompt knowledge.
        """
        timings: dict = {}
        t_start = time.perf_counter()
        short_query = query[:80] + ("…" if len(query) > 80 else "")
        num_fused = 0
        num_after_rerank = 0
        results: list[Document] = []

        try:
            with _timer("total", timings):
                # ----------------------------------------------------------
                # Step A — Dense embedding (OpenAI, one API call)
                # ----------------------------------------------------------
                with _timer("dense_embed", timings):
                    dense_vec: list[float] = await self.dense_embedder.aembed_query(query)

                # ----------------------------------------------------------
                # Step B — Sparse embedding (SPLADE++, runs locally)
                # SPLADE++ beats BM25 for exact-keyword and rare-term matching
                # and runs entirely on-device — no additional API cost or latency
                # from a remote call.
                # ----------------------------------------------------------
                with _timer("sparse_embed", timings):
                    sparse_vec: dict = self._sparse_to_pinecone(
                        self.sparse_embedder.embed([query])
                    )

                # ----------------------------------------------------------
                # Step C — Parallel Pinecone queries
                # Running dense and sparse queries concurrently cuts this step's
                # latency roughly in half versus sequential execution.
                # ----------------------------------------------------------
                with _timer("pinecone", timings):
                    dense_resp, sparse_resp = await asyncio.gather(
                        asyncio.to_thread(
                            self.dense_index.query,
                            vector=dense_vec,
                            top_k=self.top_k_retrieval,
                            include_metadata=True,
                        ),
                        asyncio.to_thread(
                            self.sparse_index.query,
                            sparse_vector=sparse_vec,
                            top_k=self.top_k_retrieval,
                            include_metadata=True,
                        ),
                    )

                dense_matches: list[dict] = dense_resp.get("matches", [])
                sparse_matches: list[dict] = sparse_resp.get("matches", [])

                logger.info(
                    "Retrieval | query='%s' | dense=%d | sparse=%d",
                    short_query,
                    len(dense_matches),
                    len(sparse_matches),
                )

                # ----------------------------------------------------------
                # Step D — Reciprocal Rank Fusion
                # ----------------------------------------------------------
                with _timer("rrf", timings):
                    fused = self._apply_rrf(dense_matches, sparse_matches)
                num_fused = len(fused)
                logger.info("After RRF fusion: %d candidate(s)", len(fused))

                if len(fused) < 2:
                    # ----------------------------------------------------------
                    # Step E — Skip rerank if not enough candidates
                    # ----------------------------------------------------------
                    logger.info(
                        "Fewer than 2 candidates after fusion — skipping rerank"
                    )
                    results = [
                        Document(
                            page_content=c["metadata"].get("text", ""),
                            metadata={**c["metadata"], "rerank_score": c["rrf_score"]},
                        )
                        for c in fused
                    ]
                else:
                    # ----------------------------------------------------------
                    # Step F — Cohere multilingual reranking
                    # rerank-multilingual-v3.0 handles Arabic and English in the
                    # same call with no language detection step required — it was
                    # trained on over 100 languages simultaneously.
                    # ----------------------------------------------------------
                    rerank_docs = [c["metadata"].get("text", "") for c in fused]
                    with _timer("rerank", timings):
                        rerank_resp = await self.cohere_client.rerank(
                            model="rerank-multilingual-v3.0",
                            query=query,
                            documents=rerank_docs,
                            top_n=self.top_k_final,
                        )

                    # ----------------------------------------------------------
                    # Step G — Filter by minimum rerank score
                    # ----------------------------------------------------------
                    surviving = [
                        r for r in rerank_resp.results
                        if r.relevance_score >= self.min_score
                    ]
                    num_after_rerank = len(surviving)
                    logger.info(
                        "After rerank + score filter (min=%.2f): %d result(s)",
                        self.min_score,
                        len(surviving),
                    )

                    # ----------------------------------------------------------
                    # Step H — Convert to LangChain Documents
                    # ----------------------------------------------------------
                    for r in surviving:
                        candidate = fused[r.index]
                        results.append(
                            Document(
                                page_content=candidate["metadata"].get("text", ""),
                                metadata={
                                    **candidate["metadata"],
                                    "rerank_score": r.relevance_score,
                                },
                            )
                        )

            # "total" is now finalized — log full per-stage breakdown
            elapsed_ms = int((time.perf_counter() - t_start) * 1000)
            logger.info(
                "Retrieval complete | final=%d chunk(s) | latency=%dms",
                len(results),
                elapsed_ms,
            )
            logger.info(
                "RAG timings (ms): %s | candidates fused=%d, after rerank=%d",
                timings,
                num_fused,
                num_after_rerank,
            )
            if results:
                results[0].metadata["_rag_timings"] = timings
                results[0].metadata["_rag_query"] = query[:120]
            return results

        except Exception:
            elapsed_ms = int((time.perf_counter() - t_start) * 1000)
            logger.exception(
                "Retrieval failed for query='%s' after %dms — returning empty list. "
                "Agent will answer from system-prompt knowledge.",
                short_query,
                elapsed_ms,
            )
            return []


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_retriever() -> HybridRetriever:
    """
    Read environment variables and return a fully configured HybridRetriever.

    All credentials come from .env via load_dotenv() called in agent.py.
    Call this once at worker startup, not per request.
    """
    pinecone_client = Pinecone(api_key=os.getenv("PINECONE_API_KEY", ""))

    dense_embedder = OpenAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-large"),
    )

    # SPLADE++ sparse model — downloaded on first use (~500 MB) and cached
    # locally in ~/.cache/fastembed. Subsequent startups load from disk.
    sparse_embedder = SparseTextEmbedding(
        model_name="prithivida/Splade_PP_en_v1",
    )

    cohere_client = cohere.AsyncClient(
        api_key=os.getenv("COHERE_API_KEY", ""),
    )

    return HybridRetriever(
        pinecone_client=pinecone_client,
        dense_index_name=os.getenv("PINECONE_DENSE_INDEX", "biohealth-dense"),
        sparse_index_name=os.getenv("PINECONE_SPARSE_INDEX", "biohealth-sparse"),
        dense_embedder=dense_embedder,
        sparse_embedder=sparse_embedder,
        cohere_client=cohere_client,
        top_k_retrieval=int(os.getenv("RAG_TOP_K_RETRIEVAL", "20")),
        top_k_final=int(os.getenv("RAG_TOP_K_FINAL", "3")),
        min_score=float(os.getenv("RAG_MIN_SCORE", "0.3")),
    )
