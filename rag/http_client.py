"""
http_client.py — Shared httpx.AsyncClient with HTTP/2 + keep-alive.

One pool per asyncio event loop, reused across Azure OpenAI embeddings and
Cohere on the RAG path. KSA→EU/UAE network distance plus per-call TCP+TLS
handshakes were the two biggest contributors to RAG turn latency; this
client kills the second one within a loop.

Why per-loop, not per-process:
  - prewarm_retriever() runs `asyncio.run(_async_prewarm())` (loop A) which
    preseeds the embedding cache.
  - The actual LiveKit job runs in a different loop (loop B) created by the
    framework. httpx connections opened in loop A are bound to loop A's
    asyncio selector and cannot be reused from loop B.
  - We key by loop id and build a fresh pool per loop. Within a single loop
    (i.e. all calls during one job) the pool is fully shared, which is what
    matters for handshake reuse.

The LiveKit OpenAI plugin keeps its own internal pool tuned for streaming —
do NOT inject this client there.
"""

from __future__ import annotations

import asyncio
import atexit
import logging

import httpx

logger = logging.getLogger(__name__)

_clients: dict[int, httpx.AsyncClient] = {}


def _build_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        http2=True,
        limits=httpx.Limits(
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=120.0,
        ),
        timeout=httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0),
        follow_redirects=True,
    )


async def get_shared_http_client() -> httpx.AsyncClient:
    """Return the shared HTTP/2 client for the current event loop, building
    it lazily. One pool per loop — see module docstring for why."""
    loop_id = id(asyncio.get_running_loop())
    client = _clients.get(loop_id)
    if client is not None and not client.is_closed:
        return client
    client = _build_client()
    _clients[loop_id] = client
    logger.info("Shared HTTP/2 client created (loop=%d, http2=True, keepalive=20)", loop_id)
    return client


async def close_shared_http_client() -> None:
    """Close the shared client for the current loop. Idempotent."""
    loop_id = id(asyncio.get_running_loop())
    client = _clients.pop(loop_id, None)
    if client is None or client.is_closed:
        return
    try:
        await client.aclose()
        logger.info("Shared HTTP/2 client closed (loop=%d)", loop_id)
    except Exception:
        logger.exception("Error closing shared HTTP/2 client (non-fatal)")


@atexit.register
def _atexit_close() -> None:
    # OS reclaims sockets on process exit. We just clear the registry so
    # httpx's __del__ doesn't whine about unclosed clients on stderr.
    _clients.clear()
