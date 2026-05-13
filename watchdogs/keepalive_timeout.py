"""
KeepaliveTimeoutWatchdog — secondary safety net for missed keepalive
failures.

Primary detection of a wedged Deepgram WebSocket lives in agent.py's
_DeepgramKeepaliveHandler, which intercepts the LiveKit Deepgram
plugin's WARNING log when its keepalive_task exits and triggers
recovery in <1 s. This watchdog covers the case where that log
match degrades or the warning never fires for some reason — the
keepalive_task simply stops sending pings, the WS sits silent, and
no one notices until Deepgram's TCP timeout (~12 s) closes the
connection.

Two-tier evaluation, by design:

  Fast path ("keepalive_timeout_audio_confirmed")
    Fires when the LOCAL VAD has transitioned recently (last
    speaking/quiet edge < vad_recent_s ago). VAD runs in-process and
    is independent of the Deepgram WS, so a recent transition proves
    audio frames are flowing. If audio is flowing AND the STT side
    has been silent past stt_silence_s, the WS is wedged. This is
    the high-confidence trigger; thresholds are tighter (15 s STT
    silence, 30 s minimum WS age).

  Slow path ("keepalive_timeout_time_only")
    Fires when VAD has been silent too — the user is genuinely idle
    or VAD itself is degraded. We can't confirm audio is flowing,
    so we use looser time thresholds (30 s STT silence, 60 s WS age)
    to avoid false-positive resets during long quiet stretches. This
    path still catches the case where the WS dies during an idle gap
    so the next user utterance doesn't fall into a black hole.

The reason strings are intentionally distinct so post-call analysis
can break down which path each fire took. Both reasons route to the
same RecoveryEngine cascade (the engine doesn't special-case them).

Design choices the original draft considered and rejected:

  * No ws.send_str monkey-patch. Tracking exact keepalive send
    timestamps would give a tighter signal but couples this code to
    LiveKit's WS internals — a brittle dependency that breaks
    silently on any plugin upgrade. The two-tier logic above gives
    enough signal without that risk.

  * Don't gate on derived.audio_active(). That signal reads
    last_audio_ts which comes from STTMetrics — i.e. it goes silent
    exactly when the WS dies, which is the case we want to detect.
    Using it as a gate would prevent the watchdog from ever firing
    on the failure mode it exists to catch.
"""

from __future__ import annotations

from typing import Optional

from .base import RateLimitedWatchdog, WatchdogContext


class KeepaliveTimeoutWatchdog(RateLimitedWatchdog):
    name = "keepalive_timeout"

    def __init__(
        self,
        *,
        # Fast path thresholds — VAD confirms audio is flowing.
        fast_stt_silence_s: float = 15.0,
        fast_epoch_age_s: float = 30.0,
        vad_recent_s: float = 10.0,
        # Slow path thresholds — VAD signal stale, time-only judgement.
        slow_stt_silence_s: float = 30.0,
        slow_epoch_age_s: float = 60.0,
        cooldown_s: float = 20.0,
    ) -> None:
        super().__init__(cooldown_s=cooldown_s)
        self.fast_stt_silence_s = fast_stt_silence_s
        self.fast_epoch_age_s = fast_epoch_age_s
        self.vad_recent_s = vad_recent_s
        self.slow_stt_silence_s = slow_stt_silence_s
        self.slow_epoch_age_s = slow_epoch_age_s

    def evaluate(self, ctx: WatchdogContext) -> Optional[str]:
        # Don't fire while the agent is talking — soft-resetting the
        # STT mid-TTS would interrupt the agent's reply for no reason.
        # The COOLDOWN window covers AEC tail after TTS playback ends.
        state_value = getattr(ctx.state, "value", str(ctx.state))
        if state_value in ("SPEAKING", "COOLDOWN"):
            return None

        # Don't fire while the user is mid-utterance — the
        # STTNoFinalWatchdog owns "speech ended without a final" and
        # AudioFlowWatchdog owns "speaking but no transcripts". Both
        # have their own tuned thresholds.
        if ctx.derived.user_active(ctx.now):
            return None

        raw = ctx.raw
        epoch_advance_ts = float(getattr(raw, "last_stt_epoch_advance_ts", 0.0) or 0.0)
        if epoch_advance_ts <= 0.0:
            return None  # WS hasn't connected yet — cold-start, not our job
        epoch_age = ctx.now - epoch_advance_ts

        last_stt_event_ts = float(getattr(raw, "last_stt_event_ts", 0.0) or 0.0)
        if last_stt_event_ts <= 0.0:
            return None  # never seen any STT event yet — also cold-start
        stt_silence = ctx.now - last_stt_event_ts

        # VAD freshness — last transition either way. If both speaking
        # and quiet timestamps are old, VAD is silent (user idle, or
        # degraded audio capture). max() picks whichever is fresher.
        vad_speaking_ts = float(getattr(raw, "last_vad_speaking_ts", 0.0) or 0.0)
        vad_quiet_ts = float(getattr(raw, "last_vad_quiet_ts", 0.0) or 0.0)
        last_vad_ts = max(vad_speaking_ts, vad_quiet_ts)
        vad_age = (ctx.now - last_vad_ts) if last_vad_ts > 0 else float("inf")

        # Fast path — VAD confirms audio is flowing locally; STT side
        # is wedged. Reliable signal, tighter thresholds.
        if (
            vad_age < self.vad_recent_s
            and stt_silence > self.fast_stt_silence_s
            and epoch_age > self.fast_epoch_age_s
        ):
            return "keepalive_timeout_audio_confirmed"

        # Slow path — VAD signal stale or absent. Loose thresholds so
        # we don't false-fire during long legitimate idle stretches,
        # but still catch a WS that dies during user silence.
        if (
            stt_silence > self.slow_stt_silence_s
            and epoch_age > self.slow_epoch_age_s
        ):
            return "keepalive_timeout_time_only"

        return None
