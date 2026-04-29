"""
test_cartesia.py — Cartesia TTS diagnostics + smoke test.

Run with: python test_cartesia.py
"""

import asyncio
import os
import sys

import aiohttp
import numpy as np
import sounddevice as sd
from dotenv import load_dotenv

load_dotenv()

CARTESIA_API_KEY  = os.getenv("CARTESIA_API_KEY", "")
CARTESIA_VOICE_ID = os.getenv("CARTESIA_VOICE_ID", "a0e99841-438c-4a64-b679-ae501e7d6091")
BASE_URL          = "https://api.cartesia.ai"
API_VERSION       = "2025-04-16"
MODEL             = "sonic-3"   # sonic-2 is English-only; sonic-3 supports ar + en


def _check_key():
    if not CARTESIA_API_KEY:
        print("FATAL: CARTESIA_API_KEY is not set in .env")
        print("  Get a key from https://play.cartesia.ai → API Keys")
        sys.exit(1)
    masked = CARTESIA_API_KEY[:8] + "*" * max(0, len(CARTESIA_API_KEY) - 8)
    print(f"  API key  : {masked}  (length={len(CARTESIA_API_KEY)})")
    print(f"  Voice ID : {CARTESIA_VOICE_ID}")


async def _test_connectivity():
    """Step 1 — plain HTTPS reachability check."""
    print("\n[Step 1] Testing HTTPS connectivity to api.cartesia.ai …")
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{BASE_URL}/voices",
                headers={
                    "X-API-Key": CARTESIA_API_KEY,
                    "Cartesia-Version": API_VERSION,
                },
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                body = await resp.text()
                print(f"  HTTP {resp.status} — {resp.reason}")
                if resp.status == 200:
                    print("  Connection OK — API key is valid.")
                    return True
                elif resp.status == 401:
                    print("  401 Unauthorized — API key is INVALID or expired.")
                    print(f"  Response: {body[:200]}")
                    return False
                else:
                    print(f"  Unexpected status. Body: {body[:300]}")
                    return False
    except aiohttp.ClientConnectorError as exc:
        print(f"  FAILED — Cannot reach api.cartesia.ai: {exc}")
        print("  Possible causes:")
        print("    • No internet connection")
        print("    • Firewall / proxy blocking outbound HTTPS on port 443")
        print("    • Corporate VPN intercepting SSL")
        return False
    except Exception as exc:
        print(f"  FAILED — Unexpected error: {type(exc).__name__}: {exc}")
        return False


async def _test_tts_raw():
    """Step 2 — raw HTTP TTS request (bypasses LiveKit plugin retry logic)."""
    print("\n[Step 2] Raw TTS HTTP request …")
    payload = {
        "model_id": MODEL,
        "transcript": "Hello, this is a Cartesia test.",
        "voice": {"mode": "id", "id": CARTESIA_VOICE_ID},
        "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": 24000},
        "language": "en",
    }
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{BASE_URL}/tts/bytes",
                headers={
                    "X-API-Key": CARTESIA_API_KEY,
                    "Cartesia-Version": API_VERSION,
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=aiohttp.ClientTimeout(total=15),
            ) as resp:
                print(f"  HTTP {resp.status} — {resp.reason}")
                if resp.status != 200:
                    body = await resp.text()
                    print(f"  Error body: {body[:400]}")
                    return None
                raw = await resp.read()
                print(f"  Received {len(raw):,} bytes of PCM audio.")
                return raw
    except aiohttp.ClientConnectorError as exc:
        print(f"  FAILED — {exc}")
        return None
    except Exception as exc:
        print(f"  FAILED — {type(exc).__name__}: {exc}")
        return None


def _play_pcm(raw: bytes, sample_rate: int = 24000):
    """Step 3 — play raw PCM through default speaker."""
    print(f"\n[Step 3] Playing {len(raw):,} bytes through speaker …")
    audio = np.frombuffer(raw, dtype=np.int16)
    duration_s = len(audio) / sample_rate
    print(f"  Duration : {duration_s:.2f}s at {sample_rate} Hz")
    sd.play(audio, samplerate=sample_rate)
    sd.wait()
    print("  Playback complete.")


async def _test_arabic(api_ok: bool):
    """Step 4 — Arabic phrase (only if English worked)."""
    if not api_ok:
        print("\n[Step 4] Skipping Arabic test — fix connectivity first.")
        return
    print("\n[Step 4] Arabic phrase test …")
    payload = {
        "model_id": MODEL,
        "transcript": "مرحباً، هذا اختبار لنظام الصوت في مركز بيوهيلث الطبي.",
        "voice": {"mode": "id", "id": CARTESIA_VOICE_ID},
        "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": 24000},
        "language": "ar",
    }
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{BASE_URL}/tts/bytes",
                headers={
                    "X-API-Key": CARTESIA_API_KEY,
                    "Cartesia-Version": API_VERSION,
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=aiohttp.ClientTimeout(total=15),
            ) as resp:
                print(f"  HTTP {resp.status}")
                if resp.status != 200:
                    body = await resp.text()
                    print(f"  Error: {body[:300]}")
                    return
                raw = await resp.read()
                print(f"  Received {len(raw):,} bytes")
                audio = np.frombuffer(raw, dtype=np.int16)
                sd.play(audio, samplerate=24000)
                sd.wait()
                print("  Playback complete.")
    except Exception as exc:
        print(f"  FAILED — {type(exc).__name__}: {exc}")


async def main():
    print("=" * 60)
    print("Cartesia TTS diagnostics")
    print("=" * 60)
    _check_key()

    # Step 1 — connectivity
    connected = await _test_connectivity()

    # Step 2 — raw TTS call
    raw_pcm = await _test_tts_raw() if connected else None

    # Step 3 — play audio
    if raw_pcm:
        _play_pcm(raw_pcm)
        english_ok = True
    else:
        english_ok = False

    # Step 4 — Arabic
    await _test_arabic(english_ok)

    # Summary
    print("\n" + "=" * 60)
    if english_ok:
        print("RESULT: Cartesia is working. You should have heard both phrases.")
        print("If the agent is still silent, the issue is in agent.py config.")
        print("  → Check: language='auto' may not be supported; try language='en'")
    else:
        print("RESULT: Cartesia is NOT working. Fix the issue above first.")
        print("Common fixes:")
        print("  1. Paste a fresh API key into .env  (CARTESIA_API_KEY=sk-...)")
        print("  2. Disable VPN / proxy temporarily and retry")
        print("  3. Check https://status.cartesia.ai for outages")


if __name__ == "__main__":
    asyncio.run(main())
