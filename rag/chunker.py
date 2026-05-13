"""
chunker.py — Document loading and semantic chunking for the BioHealth RAG pipeline.

Loads source documents from the data/ directory, splits them into semantically
coherent chunks using embedding similarity, and applies a hard size ceiling so
no chunk is too large to fit comfortably in an LLM context window.
"""

import logging
import os
from pathlib import Path

import tiktoken
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

# File extensions we support.
_SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".txt"}

# All chunk thresholds are now measured in TOKENS, not characters. Arabic text
# uses 2–4 BPE tokens per character on OpenAI's tokenizer (vs ~0.25 for English),
# so a character-based 1500-char limit silently produced 4000+ token chunks for
# Arabic — bloating both ingest cost and per-turn prompt size at retrieval time.
# Token-based thresholds keep chunk size predictable across languages.
_OVERSIZE_THRESHOLD_TOKENS = int(os.getenv("RAG_CHUNK_OVERSIZE_TOKENS", "500"))
_SAFETY_CHUNK_SIZE_TOKENS = int(os.getenv("RAG_CHUNK_SIZE_TOKENS", "400"))
_SAFETY_CHUNK_OVERLAP_TOKENS = int(os.getenv("RAG_CHUNK_OVERLAP_TOKENS", "50"))

# Tokenizer matching the embedding model. cl100k_base covers text-embedding-3-*
# and the gpt-4o family — same encoding as the agent's LLM, so chunk-token
# accounting at ingest matches prompt-token accounting at retrieval time.
_TOKEN_ENCODING = "cl100k_base"


def _token_length(text: str) -> int:
    """Token count using the same encoding as the embedding + LLM models."""
    try:
        enc = tiktoken.get_encoding(_TOKEN_ENCODING)
    except Exception:
        # Tokenizer load failure → fall back to a coarse char/4 estimate so
        # ingest never crashes on a missing encoding file.
        return max(1, len(text) // 4)
    return len(enc.encode(text))


def _read_file(path: Path) -> str:
    """
    Extract plain text from a single file using lightweight, dependency-free loaders.

    Avoids UnstructuredFileLoader which requires libmagic (a system-level C library
    not available on Windows by default) and fails silently when missing.

    - TXT / MD  : read directly as UTF-8 text
    - PDF       : PyPDFLoader (uses pypdf, pure Python)
    - DOCX      : python-docx (pure Python)
    """
    suffix = path.suffix.lower()

    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")

    if suffix == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader
        pages = PyPDFLoader(str(path)).load()
        return "\n\n".join(p.page_content for p in pages if p.page_content.strip())

    if suffix == ".docx":
        import docx  # python-docx
        doc = docx.Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    raise ValueError(f"Unsupported extension: {suffix}")


def load_documents(data_dir: str) -> list[Document]:
    """
    Recursively load all supported documents from data_dir.

    Supported formats: PDF, DOCX, Markdown, plain text.
    Each Document's metadata["source"] is set to the path relative to data_dir
    so chunk provenance is human-readable in ChromaDB metadata.

    Args:
        data_dir: Path to the directory containing source documents.

    Returns:
        A flat list of LangChain Document objects, one per loaded file.

    Raises:
        FileNotFoundError: if data_dir does not exist.
        RuntimeError: if files were found but every one failed to load (surfaces
                      the individual errors so the caller can show them to the user).
    """
    root = Path(data_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"data_dir does not exist: {root}")

    docs: list[Document] = []
    failures: list[str] = []

    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
            continue
        if not path.is_file():
            continue

        relative_path = str(path.relative_to(root))
        logger.info("Loading: %s", relative_path)

        try:
            text = _read_file(path)
            if not text.strip():
                logger.warning("Empty content in %s — skipping", relative_path)
                continue
            docs.append(Document(
                page_content=text,
                metadata={"source": relative_path},
            ))
        except Exception as exc:
            logger.exception("Failed to load %s: %s", relative_path, exc)
            failures.append(f"{relative_path}: {exc}")

    if failures and not docs:
        # Every file failed — surface all errors so the caller can show them.
        detail = "\n".join(f"  • {f}" for f in failures)
        raise RuntimeError(
            f"Found {len(failures)} file(s) but none could be loaded:\n{detail}"
        )

    logger.info("Loaded %d document(s) from %s", len(docs), data_dir)
    return docs


def semantic_chunk(documents: list[Document]) -> list[Document]:
    """
    Split documents into semantically coherent chunks using embedding similarity.

    Semantic chunking splits where the cosine similarity between adjacent
    sentences drops sharply (at the 95th percentile of similarity drops),
    rather than at arbitrary character counts. This preserves the natural
    topic and paragraph boundaries in both English and Arabic prose —
    important because Arabic sentence structure differs from English and
    fixed-size splitters tend to break mid-thought.

    After semantic splitting, any chunk that exceeds 2000 characters is split
    again by a RecursiveCharacterTextSplitter as a safety net — the semantic
    chunker occasionally produces oversized chunks for unstructured documents
    such as scanned PDFs where sentence boundaries are ambiguous.

    Args:
        documents: List of Documents as returned by load_documents().

    Returns:
        List of chunk Documents with preserved parent metadata and a
        chunk_index field added to each chunk's metadata.
    """
    if not documents:
        logger.warning("semantic_chunk() received an empty document list")
        return []

    # OpenAI text-embedding-3-large: 3072 dimensions, strong multilingual
    # performance including Arabic. The same model must be used at ingest
    # time and query time — mismatch produces garbage retrieval results.
    embeddings = OpenAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-large"),
    )

    # breakpoint_threshold_type="percentile" + amount controls split density:
    # higher = fewer/larger chunks, lower = more/smaller chunks. 95 works for
    # long-form clinical text; for short FAQ-style PDFs (a few KB total)
    # lower this via RAG_SEMANTIC_BREAKPOINT to force more granular chunks.
    breakpoint_amount = float(os.getenv("RAG_SEMANTIC_BREAKPOINT", "95"))
    chunker = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=breakpoint_amount,
    )

    # Safety-net splitter applied only to chunks that came out oversized.
    # length_function=_token_length makes chunk_size + chunk_overlap measured
    # in BPE tokens (matching the embedding + LLM tokenizer) instead of raw
    # characters — essential for Arabic, where 1 char ≈ 2–4 tokens.
    safety_splitter = RecursiveCharacterTextSplitter(
        chunk_size=_SAFETY_CHUNK_SIZE_TOKENS,
        chunk_overlap=_SAFETY_CHUNK_OVERLAP_TOKENS,
        length_function=_token_length,
    )

    all_chunks: list[Document] = []
    chunk_index = 0

    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        logger.info("Chunking: %s (%d chars)", source, len(doc.page_content))

        try:
            raw_chunks = chunker.create_documents(
                texts=[doc.page_content],
                metadatas=[doc.metadata],
            )
        except Exception:
            logger.exception("Semantic chunker failed for %s — skipping", source)
            continue

        for chunk in raw_chunks:
            # Safety net: re-split any chunk that is still too large.
            # This can happen when the semantic chunker cannot find a good
            # split point (e.g. a single dense paragraph with no variation
            # in embedding similarity between sentences). Measured in tokens
            # so the threshold is meaningful regardless of language.
            chunk_tokens = _token_length(chunk.page_content)
            if chunk_tokens > _OVERSIZE_THRESHOLD_TOKENS:
                logger.debug(
                    "Oversized chunk (%d tokens, %d chars) in %s — applying safety splitter",
                    chunk_tokens,
                    len(chunk.page_content),
                    source,
                )
                sub_chunks = safety_splitter.create_documents(
                    texts=[chunk.page_content],
                    metadatas=[chunk.metadata],
                )
            else:
                sub_chunks = [chunk]

            for sub in sub_chunks:
                sub.metadata["chunk_index"] = chunk_index
                all_chunks.append(sub)
                chunk_index += 1

    logger.info(
        "Chunking complete: %d document(s) → %d chunk(s)",
        len(documents),
        len(all_chunks),
    )
    return all_chunks
