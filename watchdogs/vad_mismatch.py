"""
VADMismatchWatchdog — the original "VAD says speaking, no STT output" case.

This mirrors the existing _stt_watchdog_loop in agent.py so we can
trace-compare new vs. old. When both fire on the same incident we know
the new evaluator agrees with the existing safety net; when only the
shadow watchdog fires we know we caught something the old one missed.

Trigger condition (logical AND):
  * derived.user_active(now)                         — VAD currently armed
  * (now - last_vad_speaking_ts) > vad_mismatch_s
  * (now - last_interim_ts) > vad_mismatch_s
"""

from __future__ import annotations

from typing import Optional

from .base import RateLimitedWatchdog, WatchdogContext


class VADMismatchWatchdog(RateLimitedWatchdog):
    name = "vad_mismatch"

    def __init__(self, *, vad_mismatch_s: float = 8.0, cooldown_s: float = 10.0) -> None:
        super().__init__(cooldown_s=cooldown_s)
        self.vad_mismatch_s = vad_mismatch_s

    def evaluate(self, ctx: WatchdogContext) -> Optional[str]:
        derived = ctx.derived
        # Note: no state guard here. The existing _stt_watchdog_loop has
        # no state guard either; we want trace-comparison parity.
        if not derived.user_active(ctx.now):
            return None

        raw = ctx.raw
        speaking_ts = getattr(raw, "last_vad_speaking_ts", 0.0) or 0.0
        interim_ts = getattr(raw, "last_interim_ts", 0.0) or 0.0
        speaking_age = (ctx.now - speaking_ts) if speaking_ts > 0 else float("inf")
        interim_age = (ctx.now - interim_ts) if interim_ts > 0 else float("inf")

        if speaking_age < self.vad_mismatch_s:
            return None
        if interim_age < self.vad_mismatch_s:
            return None
        return "vad_armed_no_transcripts"
