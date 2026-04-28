"""
ingest.py — Loads documents, chunks them, embeds them, and upserts everything
into the two Pinecone indexes (dense + sparse).

Importable async function (Streamlit, scripts):
    from rag.ingest import ingest_documents
    summary = await ingest_documents(data_dir="data", progress_callback=cb)

CLI (idempotent upsert):
    python -m rag.ingest

Re-ingestion is idempotent: chunk IDs are deterministic hashes of
(source path, chunk index), so upserting the same content twice is safe.
Pass replace_existing=True to delete and recreate both indexes from scratch.
"""

import asyncio
import hashlib
import logging
import os
import time
from collections.abc import Callable
from typing import Optional

import tiktoken
from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone, ServerlessSpec
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from rag.chunker import load_documents, semantic_chunk

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("rag.ingest")

# Batch sizes — 100 is well within Pinecone's upsert limit and OpenAI's
# embedding endpoint limit for text-embedding-3-large.
_EMBED_BATCH_SIZE = 100
_UPSERT_BATCH_SIZE = 100

# How long to wait after detecting existing indexes so the user can abort.
_EXISTING_INDEX_WARN_SLEEP = 5


# ---------------------------------------------------------------------------
# Retry-wrapped embedding call
# Wraps the OpenAI embedding call with exponential backoff so transient rate
# limits (HTTP 429) don't abort a long ingestion run mid-way.
# ---------------------------------------------------------------------------
@retry(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=1, min=2, max=60),
    stop=stop_after_attempt(5),
    reraise=True,
)
async def _embed_batch_with_retry(
    embedder: OpenAIEmbeddings,
    texts: list[str],
) -> list[list[float]]:
    return await embedder.aembed_documents(texts)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk_id(source: str, chunk_index: int) -> str:
    """
    Deterministic 32-char hex ID for a chunk.

    Using a hash of (source, chunk_index) makes re-ingestion idempotent:
    the same document chunk always gets the same ID, so upserting it a
    second time simply overwrites the existing vector rather than creating
    a duplicate. This also keeps IDs identical across the dense and sparse
    indexes, which is what allows RRF to deduplicate by ID at query time.
    """
    raw = f"{source}::{chunk_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _estimate_tokens(texts: list[str], model: str = "text-embedding-3-large") -> int:
    """Estimate OpenAI token count using tiktoken (no API call)."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return sum(len(enc.encode(t)) for t in texts)


def _wait_for_index_ready(pc: Pinecone, name: str) -> None:
    """Poll until the named Pinecone index reports status.ready == True."""
    logger.info("Waiting for index '%s' to be ready...", name)
    while True:
        status = pc.describe_index(name).status
        if status.ready:
            logger.info("Index '%s' is ready.", name)
            return
        time.sleep(2)


def _wait_for_index_deleted(pc: Pinecone, name: str) -> None:
    """Poll until the named index no longer appears in list_indexes.

    Pinecone deletion is async — calling create_index immediately after
    delete_index with the same name can fail with 'index already exists'
    if the control plane hasn't finished tearing it down yet.
    """
    logger.info("Waiting for index '%s' to finish deleting...", name)
    while True:
        if name not in pc.list_indexes().names():
            logger.info("Index '%s' fully deleted.", name)
            return
        time.sleep(2)


def _batches(items: list, size: int):
    """Yield successive fixed-size batches from a list."""
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _upsert_all(index, records: list[dict], label: str) -> None:
    """Upsert all records into a Pinecone index in batches, logging progress."""
    total = 0
    for batch in _batches(records, _UPSERT_BATCH_SIZE):
        index.upsert(vectors=batch)
        total += len(batch)
        logger.info("  %s: upserted %d / %d", label, total, len(records))
    logger.info("%s upsert complete.", label)


def _cb(
    callback: Optional[Callable[[str, float], None]],
    label: str,
    frac: float,
) -> None:
    """Fire the progress callback if one was provided."""
    if callback:
        callback(label, frac)


# ---------------------------------------------------------------------------
# Public async function
# ---------------------------------------------------------------------------

async def ingest_documents(
    data_dir: str = "data",
    progress_callback: Optional[Callable[[str, float], None]] = None,
    replace_existing: bool = False,
) -> dict:
    """
    Load, chunk, embed, and upsert documents into both Pinecone indexes.

    Args:
        data_dir:          Folder containing source documents (PDF, DOCX, MD, TXT).
        progress_callback: Optional function(stage_label, fraction_done) called at
                           each major stage so callers can update a progress bar.
                           fraction_done ranges from 0.0 to 1.0.
        replace_existing:  If True, delete and recreate both indexes before ingesting.
                           If False (default), upsert into existing indexes.

    Returns:
        dict with keys: docs_loaded, chunks_created, embedding_tokens,
                        elapsed_seconds, dense_index, sparse_index.

    Raises:
        RuntimeError: if required env vars are missing or no documents are found.
    """
    wall_start = time.perf_counter()

    # ------------------------------------------------------------------
    # a. Read env vars
    # ------------------------------------------------------------------
    pinecone_api_key = os.getenv("PINECONE_API_KEY", "")
    dense_name       = os.getenv("PINECONE_DENSE_INDEX", "biohealth-dense")
    sparse_name      = os.getenv("PINECONE_SPARSE_INDEX", "biohealth-sparse")
    cloud            = os.getenv("PINECONE_CLOUD", "aws")
    region           = os.getenv("PINECONE_REGION", "us-east-1")
    embedding_model  = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")

    if not pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is not set in .env")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set in .env")

    logger.info(
        "Ingestion starting | cloud=%s region=%s dense=%s sparse=%s model=%s",
        cloud, region, dense_name, sparse_name, embedding_model,
    )

    # ------------------------------------------------------------------
    # b. Connect to Pinecone
    # ------------------------------------------------------------------
    _cb(progress_callback, "Connecting to Pinecone", 0.05)
    pc = Pinecone(api_key=pinecone_api_key)
    existing_indexes = list(pc.list_indexes().names())

    # ------------------------------------------------------------------
    # c. Prepare indexes (create or replace)
    # ------------------------------------------------------------------
    _cb(progress_callback, "Preparing indexes", 0.10)

    if replace_existing:
        for name in (dense_name, sparse_name):
            if name in existing_indexes:
                logger.info("Deleting index '%s' (replace_existing=True)...", name)
                pc.delete_index(name)
                _wait_for_index_deleted(pc, name)
        existing_indexes = []

    any_existed = False

    # Dense index — cosine similarity, fixed 3072-dim for text-embedding-3-large.
    if dense_name not in existing_indexes:
        logger.info("Creating dense index '%s' (dim=3072, metric=cosine)...", dense_name)
        pc.create_index(
            name=dense_name,
            dimension=3072,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region),
        )
        _wait_for_index_ready(pc, dense_name)
    else:
        logger.warning("Dense index '%s' already exists — will UPSERT.", dense_name)
        any_existed = True

    # Sparse index — dotproduct only (Pinecone requirement for sparse vectors).
    if sparse_name not in existing_indexes:
        logger.info("Creating sparse index '%s' (metric=dotproduct, sparse)...", sparse_name)
        pc.create_index(
            name=sparse_name,
            metric="dotproduct",
            spec=ServerlessSpec(cloud=cloud, region=region),
            vector_type="sparse",
        )
        _wait_for_index_ready(pc, sparse_name)
    else:
        logger.warning("Sparse index '%s' already exists — will UPSERT.", sparse_name)
        any_existed = True

    # Warn and pause when upserting into existing indexes so the CLI user
    # can abort before overwriting anything.
    if any_existed and not replace_existing:
        print()
        print("  WARNING: One or both indexes already exist.")
        print("  Ingestion will UPSERT (update existing vectors, add new ones).")
        print("  To fully replace the knowledge base, delete both indexes in")
        print("  the Pinecone console first, then re-run this script.")
        print(f"  Continuing in {_EXISTING_INDEX_WARN_SLEEP} seconds — press Ctrl+C to abort.")
        print()
        time.sleep(_EXISTING_INDEX_WARN_SLEEP)

    dense_index  = pc.Index(dense_name)
    sparse_index = pc.Index(sparse_name)

    # ------------------------------------------------------------------
    # d. Load documents
    # ------------------------------------------------------------------
    _cb(progress_callback, "Loading documents", 0.20)
    documents = load_documents(data_dir)
    if not documents:
        raise RuntimeError(
            f"No documents found in '{data_dir}/'. Add PDF/DOCX/MD/TXT files and re-run."
        )

    # ------------------------------------------------------------------
    # e. Chunk semantically
    # ------------------------------------------------------------------
    _cb(progress_callback, "Chunking semantically", 0.40)
    chunks = semantic_chunk(documents)
    if not chunks:
        raise RuntimeError("Chunking produced zero chunks. Check your documents.")

    logger.info("Ready to embed and upsert %d chunk(s).", len(chunks))
    texts = [c.page_content for c in chunks]

    token_estimate = _estimate_tokens(texts, model=embedding_model)
    logger.info(
        "Estimated embedding tokens: %d  (~$%.4f at $0.13/1M tokens)",
        token_estimate,
        token_estimate / 1_000_000 * 0.13,
    )

    # ------------------------------------------------------------------
    # f. Dense embeddings — OpenAI in batches with retry
    # ------------------------------------------------------------------
    _cb(progress_callback, "Generating dense embeddings", 0.60)
    embedder = OpenAIEmbeddings(model=embedding_model)
    dense_vecs: list[list[float]] = []
    total_batches = -(-len(texts) // _EMBED_BATCH_SIZE)
    for i, batch_texts in enumerate(_batches(texts, _EMBED_BATCH_SIZE)):
        logger.info(
            "  Embedding batch %d/%d (%d texts)...",
            i + 1,
            total_batches,
            len(batch_texts),
        )
        batch_vecs = await _embed_batch_with_retry(embedder, batch_texts)
        dense_vecs.extend(batch_vecs)
    logger.info("Dense embeddings done: %d vectors.", len(dense_vecs))

    # ------------------------------------------------------------------
    # g. Sparse embeddings — SPLADE++ runs locally
    # SPLADE++ is fast enough that a single pass over all chunks is fine.
    # ------------------------------------------------------------------
    _cb(progress_callback, "Generating sparse embeddings", 0.75)
    logger.info("Generating sparse embeddings (SPLADE++, local)...")
    sparse_model = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")
    sparse_results = list(sparse_model.embed(texts))
    logger.info("Sparse embeddings done: %d vectors.", len(sparse_results))

    # ------------------------------------------------------------------
    # h. Build Pinecone records
    # Matching IDs across dense and sparse indexes are critical — RRF
    # deduplicates by ID at query time, so a mismatch would cause the
    # same content to appear twice in the fused ranking.
    # ------------------------------------------------------------------
    dense_records:  list[dict] = []
    sparse_records: list[dict] = []

    for idx, (chunk, d_vec, s_vec) in enumerate(zip(chunks, dense_vecs, sparse_results)):
        source      = chunk.metadata.get("source", "unknown")
        chunk_index = chunk.metadata.get("chunk_index", idx)
        cid         = _chunk_id(source, chunk_index)
        meta = {
            "text":        chunk.page_content,
            "source":      source,
            "chunk_index": chunk_index,
        }
        dense_records.append({"id": cid, "values": d_vec, "metadata": meta})
        sparse_records.append({
            "id": cid,
            "sparse_values": {
                "indices": [int(i) for i in s_vec.indices],
                "values":  [float(v) for v in s_vec.values],
            },
            "metadata": meta,
        })

    # ------------------------------------------------------------------
    # i. Upsert to both indexes in batches
    # ------------------------------------------------------------------
    _cb(progress_callback, "Upserting to Pinecone (dense)", 0.85)
    logger.info("Upserting to dense index '%s'...", dense_name)
    _upsert_all(dense_index, dense_records, "Dense")

    _cb(progress_callback, "Upserting to Pinecone (sparse)", 0.95)
    logger.info("Upserting to sparse index '%s'...", sparse_name)
    _upsert_all(sparse_index, sparse_records, "Sparse")

    _cb(progress_callback, "Done", 1.0)

    elapsed = time.perf_counter() - wall_start
    return {
        "docs_loaded":      len(documents),
        "chunks_created":   len(chunks),
        "embedding_tokens": token_estimate,
        "elapsed_seconds":  round(elapsed, 1),
        "dense_index":      dense_name,
        "sparse_index":     sparse_name,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print()
    print("=" * 65)
    print("  BioHealth RAG — Pinecone ingestion starting")
    print(f"  Dense index  = {os.getenv('PINECONE_DENSE_INDEX', 'biohealth-dense')}")
    print(f"  Sparse index = {os.getenv('PINECONE_SPARSE_INDEX', 'biohealth-sparse')}")
    print(f"  Embedding    = {os.getenv('EMBEDDING_MODEL', 'text-embedding-3-large')}  (3072 dims)")
    print("=" * 65)
    print()

    summary = asyncio.run(ingest_documents(replace_existing=False))

    print()
    print("=" * 65)
    print("  Ingestion complete")
    print(f"  Documents loaded : {summary['docs_loaded']}")
    print(f"  Chunks produced  : {summary['chunks_created']}")
    print(f"  Tokens estimated : {summary['embedding_tokens']:,}")
    print(f"  Dense index      : {summary['dense_index']}")
    print(f"  Sparse index     : {summary['sparse_index']}")
    print(f"  Total wall time  : {summary['elapsed_seconds']}s")
    print("=" * 65)
    print()
