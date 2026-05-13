"""
retriever.py — Local ChromaDB retriever for the BioHealth RAG pipeline.

Architecture:
  Strategy is chosen at prewarm time based on KB size:
    n <= 50    : in_memory_no_rerank      (current 5-chunk reality)
    n <= 500   : in_memory_with_rerank    (cosine top-k → Cohere rerank)
    n  > 500   : chroma_with_rerank       (full production pipeline)

  All strategies share a query-embedding LRU cache, so a phrase only pays the
  OpenAI embedding RTT once per process. The cache is also consumed by the
  intent classifier (rag/intent.py) and FAQ matcher (rag/faq.py).

  ChromaDB stays as durable storage (ingest writes there) regardless of the
  active runtime strategy.
"""

import asyncio
import logging
import os
import time
from collections import OrderedDict
from contextlib import contextmanager
from time import perf_counter
from typing import Any, Optional

import chromadb
import cohere
import numpy as np
from chromadb.config import Settings
from langchain_core.documents import Document
from langchain_openai import AzureOpenAIEmbeddings, OpenAIEmbeddings

from rag.http_client import get_shared_http_client

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Phrases preseeded at prewarm. Overlaps with FAQ triggers so the FAQ matcher
# (rag/faq.py) and intent classifier (rag/intent.py) get warm cache hits on
# the most common opening turns.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Manual local-docs bypass (latency benchmark mode).
# When `RAG_USE_LOCAL_DOCS=1`, aretrieve() short-circuits and returns these
# in-process Documents instead of running embedding + Chroma + Cohere. Lets
# us measure end-to-end voice-pipeline latency with all RAG network/API
# calls removed (embedding RTT, Chroma query, Cohere rerank). Real retriever
# infrastructure stays intact and re-enables the moment the env var is unset.
# ---------------------------------------------------------------------------
_LOCAL_DOCS: list[dict] = [
    {
        "source": "biohealth_overview",
        "content": (
            "BioHealth Medical Center is an industrial healthcare accelerator in "
            "Riyadh, Saudi Arabia. We operate a multi-specialty medical center in "
            "King Abdullah Financial District on King Fahad Road. The center is open "
            "Saturday through Thursday from eight in the morning until ten at night, "
            "and Fridays from two in the afternoon until ten at night. Twenty-four-"
            "hour urgent care unit on site. Main contact number: plus nine six six "
            "eleven two three four five six seven eight."
        ),
    },
    {
        "source": "biohealth_doctors",
        "content": (
            "Our doctors include Dr. Ahmed Al-Rashidi (consultant cardiologist, "
            "twenty plus years; Sun/Tue/Thu, nine to three, extension one zero one), "
            "Dr. Sara Al-Otaibi (women's health and obstetrics; Mon to Wed, ten to "
            "six, extension one zero two), Dr. Khalid Mansour (orthopedic surgeon, "
            "sports injuries and joint replacement; Sat/Mon, eight to two, extension "
            "one zero three), Dr. Layla Nasser (pediatrician, newborns to sixteen "
            "years; daily except Friday, nine to five, extension one zero four), and "
            "Dr. Omar Bakr (dermatologist; Tue/Wed/Sat, eleven to seven, extension "
            "one zero five)."
        ),
    },
    {
        "source": "biohealth_services",
        "content": (
            "Departments offered: General Medicine, Cardiology, Orthopedics, "
            "Pediatrics, Dermatology, Women's Health and Obstetrics, Dental, "
            "Ophthalmology, and Radiology and Imaging. Appointments require full "
            "name, preferred doctor or department, and preferred date and time, "
            "with SMS confirmation within two hours. Urgent same-day requests go "
            "to the front desk at extension one zero zero. Accepted insurance: "
            "Bupa Arabia, Tawuniya, MedGulf, AXA Cooperative, and Malath Insurance."
        ),
    },
]


def _use_local_docs() -> bool:
    return os.getenv("RAG_USE_LOCAL_DOCS", "0").strip() == "1"


def _build_local_docs(top_k_final: int) -> list[Document]:
    """Construct the canned local Documents with the same metadata shape the
    real retriever produces, so downstream code (score gate, token budget,
    log_summary) cannot tell the difference."""
    docs: list[Document] = []
    for entry in _LOCAL_DOCS[:top_k_final]:
        docs.append(Document(
            page_content=entry["content"],
            metadata={
                "source": entry["source"],
                "rerank_score": 0.99,  # high — bypasses the inject score gate
            },
        ))
    return docs


_PRESEED_QUERIES: list[str] = [
    # AR — high-frequency knowledge / FAQ phrases
    "ساعات العمل",
    "متى تفتحون",
    "وين موقعكم",
    "أين موقعكم",
    "ما هي خدماتكم",
    "هل عندكم دكتور قلب",
    "كم التكلفة",
    "رقم التواصل",
    "أيش التأمين تقبلون",
    "أيش الأقسام عندكم",
    # EN
    "what are your hours",
    "where are you located",
    "what services do you offer",
    "do you have a cardiologist",
    "how much does it cost",
    "what insurance do you accept",
    # Doctor-name lookups. Without these, the FIRST turn where a caller names
    # a specific doctor pays a 1+ second cold-embed RTT (observed in log:
    # "About Sara" → 1122 ms dense_embed). Preseeding the EN+AR forms warms
    # the LRU so doctor queries are sub-5 ms from the start of the call.
    "tell me about doctor ahmed",
    "doctor ahmed al rashidi",
    "tell me about doctor sara",
    "doctor sara al otaibi",
    "tell me about doctor khalid",
    "doctor khalid mansour",
    "tell me about doctor layla",
    "doctor layla nasser",
    "tell me about doctor omar",
    "doctor omar bakr",
    "أبغى الدكتور أحمد",
    "الدكتورة سارة",
    "الدكتور خالد",
    "الدكتورة ليلى",
    "الدكتور عمر",
]


@contextmanager
def _timer(label: str, timings: dict):
    """Records elapsed milliseconds for a code block into the given dict."""
    start = perf_counter()
    try:
        yield
    finally:
        timings[label] = round((perf_counter() - start) * 1000, 1)


def _normalize_query(q: str) -> str:
    """Cache key normalization: lowercase, collapse whitespace, strip punctuation edges."""
    return " ".join(q.strip().lower().split())


class ChromaRetriever:
    """
    Strategy-aware retriever with shared query-embedding cache.

    Public API:
        await retriever.preload()            — prewarm: load KB into RAM, seed cache
        await retriever.aretrieve(query)     — main retrieval call
        await retriever.aembed_cached(text)  — shared embed cache (intent + FAQ reuse)
    """

    def __init__(
        self,
        chroma_client: chromadb.HttpClient,
        collection_name: str,
        top_k_retrieval: int = 20,
        # Iteration-3 P0-2 — default reduced from 3 to 2. With the ephemeral
        # injection in llm_node and the RAG_MAX_TOTAL_TOKENS=400 budget, two
        # well-ranked chunks consistently outperform three borderline ones.
        # Override via RAG_TOP_K_FINAL env var if needed.
        top_k_final: int = 2,
        min_score: float = 0.3,
        embed_cache_size: int = 256,
        force_strategy: Optional[str] = None,
    ) -> None:
        self.collection = chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        # Constructed lazily inside preload() so they share the process-wide
        # HTTP/2 pool. None until preload() runs.
        self.dense_embedder: Optional[OpenAIEmbeddings] = None
        self.cohere_client: Optional[cohere.AsyncClient] = None
        self.top_k_retrieval = top_k_retrieval
        self.top_k_final = top_k_final
        self.min_score = min_score

        # Rerank-skip gating (Phase 4.1). Skip Cohere when cosine is decisive.
        self.rerank_skip_score = float(os.getenv("RAG_RERANK_SKIP_SCORE", "0.75"))
        self.rerank_margin = float(os.getenv("RAG_RERANK_MARGIN", "0.10"))
        self.rerank_force = os.getenv("RAG_RERANK_FORCE", "0").strip() == "1"

        # Strategy is set in preload(); default to chroma path for safety if
        # preload is skipped (e.g. unit tests or partial failure).
        self._strategy: str = "chroma_with_rerank"
        self._force_strategy = force_strategy

        # In-memory KB mirror — populated by preload().
        self._kb_matrix: Optional[np.ndarray] = None  # shape (n, dim), L2-normalized
        self._kb_docs: list[str] = []
        self._kb_metas: list[dict] = []

        # Shared LRU embed cache (query → vector).
        self._embed_cache: "OrderedDict[str, list[float]]" = OrderedDict()
        self._embed_cache_size = embed_cache_size

        # Locks are created lazily inside the running event loop because
        # asyncio.Lock binds to a loop on construction. prewarm() uses
        # asyncio.run() in a throwaway loop; the LiveKit job runs in a
        # different loop. Building the lock at __init__ time would bind
        # it to the wrong loop and crash with "bound to a different event
        # loop" on the second loop's first acquire. _ensure_loop_locals()
        # binds them ONCE per loop transition.
        self._cache_lock: Optional[asyncio.Lock] = None

        # In-flight embed dedup (Phase 4.2). Per-key Future map: concurrent
        # cache misses for the same key share one outbound embedding request.
        self._inflight_embeds: dict[str, asyncio.Future[list[float]]] = {}

        # Loop tracking — TWO separate sentinels.
        #   _locks_loop_id   — the loop the current locks were bound to.
        #                      Updated by _ensure_loop_locals.
        #   _client_loop_id  — the loop the current embedder + cohere_client
        #                      were built in. Updated by _build_clients
        #                      AFTER the build completes inside the lock.
        # Earlier the two were conflated, which caused a race where 30
        # concurrent preseed callers all saw `_client_loop_id != loop_id`
        # (because nobody had built yet), each rebuilt their OWN fresh
        # `_build_lock`, and the slow-path serialization broke. Decoupling
        # the two sentinels means once `_locks_loop_id == loop_id`, every
        # concurrent caller observes the SAME `_build_lock` and `_cache_lock`,
        # restoring the serialization guarantee.
        self._client_loop_id: Optional[int] = None
        self._locks_loop_id: Optional[int] = None
        self._build_lock: Optional[asyncio.Lock] = None

    def _ensure_loop_locals(self) -> None:
        """Bind asyncio.Lock instances to the current running loop ONCE per
        loop transition. Sync method — runs atomically within a single
        coroutine because there are no awaits, so concurrent coroutines
        on the same loop will see the post-update state.
        """
        loop_id = id(asyncio.get_running_loop())
        if self._locks_loop_id == loop_id:
            return  # locks already valid for this loop — no-op
        # Loop transition (or very first call). Bind sentinel FIRST so that
        # any concurrent coroutine entering here next observes the new
        # state and skips the rebuild.
        self._locks_loop_id = loop_id
        self._cache_lock = asyncio.Lock()
        self._build_lock = asyncio.Lock()
        self._inflight_embeds = {}
        # Force client rebuild on real loop changes — the existing
        # embedder + cohere_client are bound to the previous loop's
        # transport pool and would crash on use.
        if self._client_loop_id is not None and self._client_loop_id != loop_id:
            self.dense_embedder = None
            self.cohere_client = None
            self._client_loop_id = None

    # ------------------------------------------------------------------
    # Build embedder + Cohere client wired to the shared HTTP/2 pool.
    # Idempotent within a loop. Rebuilt when the active loop changes
    # (prewarm uses asyncio.run in a throwaway loop; the actual job runs
    # in a different framework-owned loop).
    # ------------------------------------------------------------------
    async def _build_clients(self) -> None:
        # Bind locks to the running loop before any await on them. Handles
        # the prewarm-loop → job-loop transition cleanly.
        self._ensure_loop_locals()
        loop_id = id(asyncio.get_running_loop())
        # Fast path: clients already built for this loop. Common case.
        if (
            self.dense_embedder is not None
            and self.cohere_client is not None
            and self._client_loop_id == loop_id
        ):
            return

        # Slow path: serialize the build so concurrent first-callers (e.g. the
        # 16-query preseed gather) don't all redundantly construct embedders +
        # cohere clients (which produces noisy duplicate log lines and wastes
        # SDK init cost).
        assert self._build_lock is not None
        async with self._build_lock:
            # Re-check after acquiring the lock — another caller may have
            # finished building while we were waiting.
            if (
                self.dense_embedder is not None
                and self.cohere_client is not None
                and self._client_loop_id == loop_id
            ):
                return

            # Loop changed (or first build) — drop stale clients and rebuild.
            if self._client_loop_id != loop_id:
                self.dense_embedder = None
                self.cohere_client = None
            self._client_loop_id = loop_id

            shared = await get_shared_http_client()

            if self.dense_embedder is None:
                embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
                azure_embed_endpoint = (
                    os.getenv("AZURE_OPENAI_EMBED_ENDPOINT")
                    or os.getenv("AZURE_OPENAI_ENDPOINT")
                )
                azure_embed_key = (
                    os.getenv("AZURE_OPENAI_EMBED_API_KEY")
                    or os.getenv("AZURE_OPENAI_API_KEY")
                )
                api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")

                # Only inject the async httpx client — `http_client` (sync)
                # would be rejected as an AsyncClient. We never use sync embed.
                if azure_embed_endpoint and embedding_deployment:
                    self.dense_embedder = AzureOpenAIEmbeddings(
                        azure_endpoint=azure_embed_endpoint,
                        api_key=azure_embed_key,
                        azure_deployment=embedding_deployment,
                        api_version=api_version,
                        http_async_client=shared,
                    )
                    logger.info(
                        "Embeddings: Azure OpenAI | endpoint=%s | deployment=%s",
                        azure_embed_endpoint, embedding_deployment,
                    )
                else:
                    self.dense_embedder = OpenAIEmbeddings(
                        model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-large"),
                        http_async_client=shared,
                    )
                    logger.info("Embeddings: OpenAI public API (legacy path)")

            if self.cohere_client is None:
                co_base_url = os.getenv("CO_API_URL") or None
                self.cohere_client = cohere.AsyncClient(
                    api_key=os.getenv("COHERE_API_KEY", ""),
                    httpx_client=shared,
                    base_url=co_base_url,
                )
                logger.info("Cohere AsyncClient ready (base_url=%s)", co_base_url or "<default>")

    # ------------------------------------------------------------------
    # Phase 0.3 — Split prewarm into two phases:
    #   preload_minimal()  — fast (~500ms): clients + KB matrix into RAM
    #   preload_preseed()  — slow (~2-9s):  embed common queries to warm LRU
    #
    # The fast phase runs synchronously inside prewarm() so the worker is
    # immediately able to handle a call. The slow phase is kicked off as a
    # fire-and-forget task in entrypoint() so we never block the LiveKit
    # 10s IPC startup budget. preload() is preserved as the union for any
    # caller that doesn't differentiate.
    # ------------------------------------------------------------------
    async def preload_minimal(self) -> None:
        """Phase 0.3 fast path: clients + KB matrix only. Skips preseed."""
        await self._build_clients()

        try:
            n = self.collection.count()
        except Exception:
            logger.exception("preload_minimal: collection.count() failed; staying on chroma_with_rerank")
            return

        if self._force_strategy:
            self._strategy = self._force_strategy
        elif n <= 50:
            self._strategy = "in_memory_no_rerank"
        elif n <= 500:
            self._strategy = "in_memory_with_rerank"
        else:
            self._strategy = "chroma_with_rerank"

        logger.info("preload_minimal: KB size=%d → strategy=%s", n, self._strategy)

        if self._strategy != "chroma_with_rerank":
            try:
                resp = await asyncio.to_thread(
                    self.collection.get,
                    include=["documents", "metadatas", "embeddings"],
                )
                docs_raw = resp.get("documents")
                metas_raw = resp.get("metadatas")
                embs_raw = resp.get("embeddings")

                docs = list[Any](docs_raw) if docs_raw is not None else []
                metas = list[Any](metas_raw) if metas_raw is not None else []

                if embs_raw is None or len(embs_raw) == 0:
                    logger.warning("preload_minimal: collection has no embeddings; staying on chroma path")
                    self._strategy = "chroma_with_rerank"
                else:
                    mat = np.asarray(embs_raw, dtype=np.float32)
                    norms = np.linalg.norm(mat, axis=1, keepdims=True)
                    norms[norms == 0] = 1.0
                    self._kb_matrix = mat / norms
                    self._kb_docs = list(docs)
                    self._kb_metas = [m or {} for m in metas]
                    logger.info(
                        "preload_minimal: in-memory KB ready | chunks=%d dim=%d",
                        self._kb_matrix.shape[0],
                        self._kb_matrix.shape[1],
                    )
            except Exception:
                logger.exception("preload_minimal: KB load failed; staying on chroma path")
                self._strategy = "chroma_with_rerank"

    async def preload_preseed(self) -> None:
        """Phase 0.3 slow path: embed common queries to warm the LRU cache.
        Kicked off as fire-and-forget at entrypoint() start so it overlaps
        with call connection. First caller turn benefits if it lands after
        this finishes (~2-9s typical, depending on cold endpoint state).
        """
        await self._build_clients()
        try:
            await asyncio.gather(
                *(self.aembed_cached(q) for q in _PRESEED_QUERIES),
                return_exceptions=True,
            )
            logger.info(
                "preload_preseed: preseeded %d common queries (cache size=%d)",
                len(_PRESEED_QUERIES),
                len(self._embed_cache),
            )
        except Exception:
            logger.exception("preload_preseed: failed (non-fatal)")

    async def preload(self) -> None:
        """Combined: minimal + preseed. Back-compat for callers that don't
        differentiate. New code should call preload_minimal() at startup
        and preload_preseed() in a background task."""
        await self.preload_minimal()
        await self.preload_preseed()

    # ------------------------------------------------------------------
    # Shared embedding cache. Used by aretrieve, intent classifier, FAQ matcher.
    # ------------------------------------------------------------------
    async def aembed_cached(self, text: str) -> list[float]:
        # Idempotent within a loop; rebuilds if loop changed (prewarm vs job).
        # _build_clients calls _ensure_loop_locals which guarantees the
        # cache_lock is bound to the current loop before we await on it.
        await self._build_clients()
        assert self.dense_embedder is not None
        assert self._cache_lock is not None

        key = _normalize_query(text)
        if not key:
            return await self.dense_embedder.aembed_query(text)

        async with self._cache_lock:
            if key in self._embed_cache:
                self._embed_cache.move_to_end(key)
                return self._embed_cache[key]
            inflight = self._inflight_embeds.get(key)
            if inflight is None:
                fut: asyncio.Future[list[float]] = asyncio.get_running_loop().create_future()
                self._inflight_embeds[key] = fut
            else:
                fut = None  # type: ignore[assignment]

        if fut is None:
            # Another caller is already embedding this key; wait for them.
            return await inflight

        try:
            vec = await self.dense_embedder.aembed_query(text)
        except BaseException as exc:
            async with self._cache_lock:
                self._inflight_embeds.pop(key, None)
            if not fut.done():
                fut.set_exception(exc)
            raise

        async with self._cache_lock:
            self._embed_cache[key] = vec
            self._embed_cache.move_to_end(key)
            while len(self._embed_cache) > self._embed_cache_size:
                self._embed_cache.popitem(last=False)
            self._inflight_embeds.pop(key, None)
        if not fut.done():
            fut.set_result(vec)
        return vec

    # ------------------------------------------------------------------
    # Main retrieval entry point — dispatches to the active strategy.
    # ------------------------------------------------------------------
    async def aretrieve(self, query: str) -> list[Document]:
        timings: dict = {}
        t_start = time.perf_counter()
        short_query = query[:80] + ("…" if len(query) > 80 else "")
        results: list[Document] = []

        # Latency-benchmark bypass — no embedding, no Chroma, no Cohere.
        if _use_local_docs():
            with _timer("local_docs", timings):
                results = _build_local_docs(self.top_k_final)
            elapsed_ms = int((time.perf_counter() - t_start) * 1000)
            logger.info(
                "Retrieval (LOCAL_DOCS bypass) | query='%s' | final=%d | latency=%dms",
                short_query, len(results), elapsed_ms,
            )
            if results:
                results[0].metadata["_rag_timings"] = timings
                results[0].metadata["_rag_query"] = query[:120]
                results[0].metadata["_rag_strategy"] = "local_docs"
            return results

        try:
            with _timer("total", timings):
                if self._strategy == "in_memory_no_rerank":
                    results = await self._retrieve_in_memory(query, timings, rerank=False)
                elif self._strategy == "in_memory_with_rerank":
                    results = await self._retrieve_in_memory(query, timings, rerank=True)
                else:
                    results = await self._retrieve_chroma_reranked(query, timings)

            elapsed_ms = int((time.perf_counter() - t_start) * 1000)
            logger.info(
                "Retrieval | strategy=%s | query='%s' | final=%d | latency=%dms | timings=%s",
                self._strategy, short_query, len(results), elapsed_ms, timings,
            )
            if results:
                results[0].metadata["_rag_timings"] = timings
                results[0].metadata["_rag_query"] = query[:120]
                results[0].metadata["_rag_strategy"] = self._strategy
            return results

        except asyncio.CancelledError:
            logger.info("Retrieval cancelled (caller interrupted)")
            raise
        except Exception:
            elapsed_ms = int((time.perf_counter() - t_start) * 1000)
            logger.exception(
                "Retrieval failed for query='%s' after %dms — returning empty list. "
                "Agent will answer from system-prompt knowledge.",
                short_query, elapsed_ms,
            )
            return []

    # ------------------------------------------------------------------
    # Strategy: in-memory cosine, optionally followed by Cohere rerank.
    # ------------------------------------------------------------------
    async def _retrieve_in_memory(
        self,
        query: str,
        timings: dict,
        rerank: bool,
    ) -> list[Document]:
        if self._kb_matrix is None or len(self._kb_docs) == 0:
            # In-memory path was selected but matrix isn't ready — fall back.
            return await self._retrieve_chroma_reranked(query, timings)

        with _timer("dense_embed", timings):
            vec = await self.aembed_cached(query)

        with _timer("cosine", timings):
            q = np.asarray(vec, dtype=np.float32)
            n = np.linalg.norm(q)
            if n > 0:
                q = q / n
            scores = self._kb_matrix @ q  # cosine similarity for unit vectors
            k_initial = min(self.top_k_retrieval, scores.shape[0])
            top_idx = np.argpartition(-scores, k_initial - 1)[:k_initial]
            top_idx = top_idx[np.argsort(-scores[top_idx])]

        if not rerank:
            results = []
            for i in top_idx[: self.top_k_final]:
                results.append(Document(
                    page_content=self._kb_docs[i],
                    metadata={**self._kb_metas[i], "rerank_score": float(scores[i])},
                ))
            return results

        # Rerank path
        candidates = [self._kb_docs[i] for i in top_idx]
        if len(candidates) < 2:
            i = int(top_idx[0])
            return [Document(
                page_content=self._kb_docs[i],
                metadata={**self._kb_metas[i], "rerank_score": float(scores[i])},
            )]

        # Gate: skip rerank when cosine is decisive (high top1 + clear margin).
        top1 = float(scores[int(top_idx[0])])
        top2 = float(scores[int(top_idx[1])])
        if (
            not self.rerank_force
            and top1 >= self.rerank_skip_score
            and (top1 - top2) >= self.rerank_margin
        ):
            timings["rerank_skipped"] = True
            logger.info(
                "rerank=skipped (top1=%.2f, margin=%.2f, threshold=%.2f/%.2f)",
                top1, top1 - top2, self.rerank_skip_score, self.rerank_margin,
            )
            results = []
            for i in top_idx[: self.top_k_final]:
                results.append(Document(
                    page_content=self._kb_docs[i],
                    metadata={**self._kb_metas[i], "rerank_score": float(scores[i])},
                ))
            return results

        assert self.cohere_client is not None
        with _timer("rerank", timings):
            rerank_resp = await self.cohere_client.rerank(
                model="rerank-multilingual-v3.0",
                query=query,
                documents=candidates,
                top_n=self.top_k_final,
            )

        results = []
        for r in rerank_resp.results:
            if r.relevance_score < self.min_score:
                continue
            kb_i = int(top_idx[r.index])
            results.append(Document(
                page_content=self._kb_docs[kb_i],
                metadata={**self._kb_metas[kb_i], "rerank_score": r.relevance_score},
            ))
        return results

    # ------------------------------------------------------------------
    # Strategy: original Chroma + Cohere rerank pipeline (large KBs).
    # ------------------------------------------------------------------
    async def _retrieve_chroma_reranked(
        self,
        query: str,
        timings: dict,
    ) -> list[Document]:
        with _timer("dense_embed", timings):
            dense_vec: list[float] = await self.aembed_cached(query)

        with _timer("chroma", timings):
            resp = await asyncio.to_thread(
                self.collection.query,
                query_embeddings=[dense_vec],
                n_results=self.top_k_retrieval,
                include=["documents", "metadatas", "distances"],
            )

        docs_list = (resp.get("documents") or [[]])[0]
        metas_list = (resp.get("metadatas") or [[]])[0]
        dists_list = (resp.get("distances") or [[]])[0]

        if not docs_list:
            return []

        if len(docs_list) < 2:
            return [Document(
                page_content=docs_list[0],
                metadata={
                    **(metas_list[0] or {}),
                    "rerank_score": 1.0 - (dists_list[0] if dists_list else 0.0),
                },
            )]

        # Gate: skip rerank when Chroma's cosine top hit is decisive.
        # Chroma returns cosine distance (lower = closer); convert to similarity.
        top1 = 1.0 - float(dists_list[0])
        top2 = 1.0 - float(dists_list[1])
        if (
            not self.rerank_force
            and top1 >= self.rerank_skip_score
            and (top1 - top2) >= self.rerank_margin
        ):
            timings["rerank_skipped"] = True
            logger.info(
                "rerank=skipped (top1=%.2f, margin=%.2f, threshold=%.2f/%.2f)",
                top1, top1 - top2, self.rerank_skip_score, self.rerank_margin,
            )
            results = []
            for i in range(min(self.top_k_final, len(docs_list))):
                results.append(Document(
                    page_content=docs_list[i],
                    metadata={
                        **(metas_list[i] or {}),
                        "rerank_score": 1.0 - float(dists_list[i]),
                    },
                ))
            return results

        assert self.cohere_client is not None
        with _timer("rerank", timings):
            rerank_resp = await self.cohere_client.rerank(
                model="rerank-multilingual-v3.0",
                query=query,
                documents=docs_list,
                top_n=self.top_k_final,
            )

        results = []
        for r in rerank_resp.results:
            if r.relevance_score < self.min_score:
                continue
            results.append(Document(
                page_content=docs_list[r.index],
                metadata={
                    **(metas_list[r.index] or {}),
                    "rerank_score": r.relevance_score,
                },
            ))
        return results


# Backwards-compatible alias so existing imports (rag.tool) keep working.
HybridRetriever = ChromaRetriever


def build_retriever() -> ChromaRetriever:
    """Read environment variables and return a fully configured ChromaRetriever."""
    chroma_host = os.getenv("CHROMA_HOST", "localhost")
    chroma_port = int(os.getenv("CHROMA_PORT", "8081"))
    collection_name = os.getenv("CHROMA_COLLECTION", "biohealth")

    logger.info(
        "Connecting to ChromaDB | host=%s port=%d collection=%s",
        chroma_host, chroma_port, collection_name,
    )

    chroma_client = chromadb.HttpClient(
        host=chroma_host,
        port=chroma_port,
        settings=Settings(anonymized_telemetry=False),
    )

    force = os.getenv("RAG_FORCE_STRATEGY") or None
    if force and force not in {"in_memory_no_rerank", "in_memory_with_rerank", "chroma_with_rerank"}:
        logger.warning("Ignoring unknown RAG_FORCE_STRATEGY=%r", force)
        force = None

    # Embedder + Cohere client are constructed inside preload() so they share
    # the process-wide HTTP/2 pool (rag.http_client.get_shared_http_client).
    return ChromaRetriever(
        chroma_client=chroma_client,
        collection_name=collection_name,
        top_k_retrieval=int(os.getenv("RAG_TOP_K_RETRIEVAL", "20")),
        top_k_final=int(os.getenv("RAG_TOP_K_FINAL", "2")),
        min_score=float(os.getenv("RAG_MIN_SCORE", "0.3")),
        embed_cache_size=int(os.getenv("RAG_EMBED_CACHE_SIZE", "256")),
        force_strategy=force,
    )
