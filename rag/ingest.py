"""
ingest.py — Loads documents, chunks them, embeds them, and upserts everything
into a local ChromaDB collection.

Importable async function (Streamlit, scripts):
    from rag.ingest import ingest_documents
    summary = await ingest_documents(data_dir="data", progress_callback=cb)

CLI (idempotent upsert):
    python -m rag.ingest

Re-ingestion is idempotent: chunk IDs are deterministic hashes of
(source path, chunk index), so upserting the same content twice is safe.
Pass replace_existing=True to delete and recreate the collection from scratch.
"""

import asyncio
import hashlib
import logging
import os
import time
from collections.abc import Callable
from typing import Optional

import chromadb
import tiktoken
from chromadb.config import Settings
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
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

_EMBED_BATCH_SIZE = 100
_UPSERT_BATCH_SIZE = 100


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


def _chunk_id(source: str, chunk_index: int) -> str:
    """Deterministic 32-char hex ID for a chunk (idempotent re-ingest)."""
    raw = f"{source}::{chunk_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _estimate_tokens(texts: list[str], model: str = "text-embedding-3-large") -> int:
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return sum(len(enc.encode(t)) for t in texts)


def _batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _cb(
    callback: Optional[Callable[[str, float], None]],
    label: str,
    frac: float,
) -> None:
    if callback:
        callback(label, frac)


async def ingest_documents(
    data_dir: str = "data",
    progress_callback: Optional[Callable[[str, float], None]] = None,
    replace_existing: bool = False,
) -> dict:
    """
    Load, chunk, embed, and upsert documents into the ChromaDB collection.

    Args:
        data_dir:          Folder containing source documents (PDF, DOCX, MD, TXT).
        progress_callback: function(stage_label, fraction_done) for progress bars.
        replace_existing:  If True, delete and recreate the collection first.

    Returns:
        dict with keys: docs_loaded, chunks_created, embedding_tokens,
                        elapsed_seconds, collection.
    """
    wall_start = time.perf_counter()

    chroma_host = os.getenv("CHROMA_HOST", "localhost")
    chroma_port = int(os.getenv("CHROMA_PORT", "8081"))
    collection_name = os.getenv("CHROMA_COLLECTION", "biohealth")
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set in .env")

    logger.info(
        "Ingestion starting | chroma=%s:%d collection=%s model=%s",
        chroma_host, chroma_port, collection_name, embedding_model,
    )

    # ------------------------------------------------------------------
    # b. Connect to local ChromaDB
    # ------------------------------------------------------------------
    _cb(progress_callback, "Connecting to ChromaDB", 0.05)
    chroma_client = chromadb.HttpClient(
        host=chroma_host,
        port=chroma_port,
        settings=Settings(anonymized_telemetry=False),
    )

    # ------------------------------------------------------------------
    # c. Prepare collection
    # ------------------------------------------------------------------
    _cb(progress_callback, "Preparing collection", 0.10)

    if replace_existing:
        try:
            chroma_client.delete_collection(name=collection_name)
            logger.info("Deleted existing collection '%s'.", collection_name)
        except Exception:
            logger.info("No existing collection to delete.")

    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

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
            i + 1, total_batches, len(batch_texts),
        )
        batch_vecs = await _embed_batch_with_retry(embedder, batch_texts)
        dense_vecs.extend(batch_vecs)
    logger.info("Dense embeddings done: %d vectors.", len(dense_vecs))

    # ------------------------------------------------------------------
    # g. Build records and upsert into Chroma
    # ------------------------------------------------------------------
    _cb(progress_callback, "Upserting to ChromaDB", 0.85)

    ids:        list[str]  = []
    embeddings: list[list[float]] = []
    documents_text: list[str] = []
    metadatas:  list[dict] = []

    for idx, (chunk, d_vec) in enumerate(zip(chunks, dense_vecs)):
        source      = chunk.metadata.get("source", "unknown")
        chunk_index = chunk.metadata.get("chunk_index", idx)
        cid         = _chunk_id(source, chunk_index)
        ids.append(cid)
        embeddings.append(d_vec)
        documents_text.append(chunk.page_content)
        metadatas.append({
            "source":      source,
            "chunk_index": chunk_index,
        })

    total = 0
    for batch_ids, batch_vecs, batch_docs, batch_meta in zip(
        list(_batches(ids, _UPSERT_BATCH_SIZE)),
        list(_batches(embeddings, _UPSERT_BATCH_SIZE)),
        list(_batches(documents_text, _UPSERT_BATCH_SIZE)),
        list(_batches(metadatas, _UPSERT_BATCH_SIZE)),
    ):
        collection.upsert(
            ids=batch_ids,
            embeddings=batch_vecs,
            documents=batch_docs,
            metadatas=batch_meta,
        )
        total += len(batch_ids)
        logger.info("  Upserted %d / %d", total, len(ids))

    _cb(progress_callback, "Done", 1.0)

    elapsed = time.perf_counter() - wall_start
    return {
        "docs_loaded":      len(documents),
        "chunks_created":   len(chunks),
        "embedding_tokens": token_estimate,
        "elapsed_seconds":  round(elapsed, 1),
        "collection":       collection_name,
    }


if __name__ == "__main__":
    print()
    print("=" * 65)
    print("  BioHealth RAG — ChromaDB ingestion starting")
    print(f"  Host         = {os.getenv('CHROMA_HOST', 'localhost')}:{os.getenv('CHROMA_PORT', '8081')}")
    print(f"  Collection   = {os.getenv('CHROMA_COLLECTION', 'biohealth')}")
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
    print(f"  Collection       : {summary['collection']}")
    print(f"  Total wall time  : {summary['elapsed_seconds']}s")
    print("=" * 65)
    print()
