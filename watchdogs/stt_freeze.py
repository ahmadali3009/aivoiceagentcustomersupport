"""
STTFreezeWatchdog — early-warning class for partial Deepgram WS freeze.

Distinct from AudioFlowWatchdog: here we *do* still see transcripts
(maybe finals are arriving) but the interim stream has effectively
stopped. The user is talking right now (per VAD) yet the rolling
interim rate sits below a threshold that healthy traffic always clears.

Original (pre-tightening) trigger condition (logical AND):
  * turn_state in {LISTENING, USER_SPEAKING}
  * derived.audio_active(now)
  * derived.user_active(now)
  * derived.interim_rate_per_10s(now) < rate_threshold
  * (now - last_interim_ts) > warning_timeout_s

That version had two false-positive holes that surfaced in production:

  1. **Cold start (no interim yet).** When `last_interim_ts == 0`, the
     branch `interim_age = inf` skipped the early-return and fell
     straight through to firing. Effectively NO timeout protection on
     the first utterance of a session.

  2. **No warmup on user_active edge.** The moment VAD flips
     speaking, the watchdog evaluates immediately. nova-3 has ~1-2 s
     of legitimate startup latency on a new utterance — that brief
     "no interim yet" window was being read as a freeze and triggering
     a soft_reset that interrupted the user mid-sentence.

This version adds two gates:

  * **sustained_speech_s** — the user must have been continuously
    speaking (last_vad_speaking_ts > last_vad_quiet_ts AND age >=
    threshold) for at least N seconds before evaluation runs.
    Eliminates fires on short utterances and the first 1-2 s of any
    new utterance.

  * **sustained_low_rate_s** — the low-rate condition must persist
    across at least N seconds of ticks before firing. Eliminates fires
    on transient rate dips between interim bursts.

Both gates default to 2 s. With a 1 s tick that means the watchdog
needs ~3-4 s of confirmed speaking + sustained low rate before firing,
versus the original "first low-rate tick during user_active." Real
freezes (interim stream dies and never recovers) still fire, just 2-3 s
later — well within the budget for a multi-second freeze.
"""

from __future__ import annotations

from typing import Optional

from .base import RateLimitedWatchdog, WatchdogContext


class STTFreezeWatchdog(RateLimitedWatchdog):
    name = "stt_freeze"

    def __init__(
        self,
        *,
        warning_timeout_s: float = 12.0,
        rate_threshold: float = 0.1,
        cooldown_s: float = 10.0,
        sustained_speech_s: float = 2.0,
        sustained_low_rate_s: float = 2.0,
    ) -> None:
        super().__init__(cooldown_s=cooldown_s)
        self.warning_timeout_s = warning_timeout_s
        self.rate_threshold = rate_threshold
        self.sustained_speech_s = sustained_speech_s
        self.sustained_low_rate_s = sustained_low_rate_s
        # Wall-clock at which we first observed rate < threshold during
        # this stretch of user_active. Reset to 0.0 the moment any of
        # the upstream gates fail. The watchdog only fires once
        # (now - _low_rate_since) >= sustained_low_rate_s, so we need
        # at least N consecutive ticks of low rate.
        self._low_rate_since: float = 0.0

    def reset_on_state_change(self) -> None:
        # Inherited mixin clears the rate-limit cooldown. We piggyback
        # to also clear the sustained-low-rate clock so a new turn
        # starts with a fresh evaluation window.
        super().reset_on_state_change()
        self._low_rate_since = 0.0

    def evaluate(self, ctx: WatchdogContext) -> Optional[str]:
        state_value = getattr(ctx.state, "value", str(ctx.state))
        if state_value not in ("LISTENING", "USER_SPEAKING"):
            self._low_rate_since = 0.0
            return None

        derived = ctx.derived
        if not derived.audio_active(ctx.now):
            self._low_rate_since = 0.0
            return None

        # User-speaking gate — uses raw VAD edges directly rather than
        # derived.user_active(), because the latter has a hardcoded
        # 1.5 s staleness window that conflicts with our 2 s warmup
        # gate (the user_active check would expire before warmup
        # cleared, making firing impossible). The two checks below
        # encode the same intent — speaking edge is the more-recent
        # of the two VAD transitions, AND it has lasted long enough —
        # without the staleness collision.
        last_vad_speaking_ts = float(getattr(ctx.raw, "last_vad_speaking_ts", 0.0) or 0.0)
        last_vad_quiet_ts = float(getattr(ctx.raw, "last_vad_quiet_ts", 0.0) or 0.0)
        if last_vad_speaking_ts <= last_vad_quiet_ts:
            self._low_rate_since = 0.0
            return None
        if last_vad_speaking_ts <= 0.0:
            self._low_rate_since = 0.0
            return None  # cold start — VAD hasn't fired any speaking edge yet

        # Warmup gate — sustained speaking. Without this the watchdog
        # can fire within 100 ms of VAD flipping speaking, well before
        # nova-3 has had a chance to emit its first interim.
        if (ctx.now - last_vad_speaking_ts) < self.sustained_speech_s:
            self._low_rate_since = 0.0
            return None

        rate = derived.interim_rate_per_10s(ctx.now)
        if rate >= self.rate_threshold:
            # Rate recovered — reset the sustained-low-rate clock so
            # the next dip starts counting from zero, not from where
            # the previous one left off.
            self._low_rate_since = 0.0
            return None

        # Sustained-low-rate gate — first tick that meets all upstream
        # conditions starts the clock; we only fire once the clock has
        # ticked past sustained_low_rate_s. This filters transient
        # rate dips between interim bursts (which produce a single
        # low-rate tick that the original code would have fired on).
        if self._low_rate_since == 0.0:
            self._low_rate_since = ctx.now
            return None
        if (ctx.now - self._low_rate_since) < self.sustained_low_rate_s:
            return None

        # warning_timeout_s applies only when we have a real prior
        # interim to age against. When last_interim_ts == 0 (cold start
        # with no interim ever), the warmup + sustained-low-rate gates
        # above are sufficient evidence on their own — three or more
        # ticks of low rate while the user has been speaking for >2 s
        # is a confirmed freeze regardless of the absent timestamp.
        interim_ts = float(getattr(ctx.raw, "last_interim_ts", 0.0) or 0.0)
        if interim_ts > 0:
            interim_age = ctx.now - interim_ts
            if interim_age < self.warning_timeout_s:
                return None

        return "stt_partial_freeze"
