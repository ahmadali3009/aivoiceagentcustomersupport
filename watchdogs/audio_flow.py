"""
AudioFlowWatchdog — detects "audio reaches Deepgram but no transcripts come back".

This is the production silent-stall failure class. STT metrics keep
ticking (audio_duration > 0 every ~5 seconds) but no interim or final
transcript event has fired in a long time. The existing VAD-anchored
watchdog misses this because VAD never armed; without VAD the
_stt_user_speaking_since field stays at 0 and _stt_watchdog_loop
short-circuits.

Trigger condition (logical AND):
  * turn_state NOT in {SPEAKING, COOLDOWN}       — never during agent reply
                                                   or its AEC-tail window
  * derived.audio_active(now) is True            — audio truly reaching Deepgram
  * (now - last_final_ts) > hard_timeout_s       — no finals within window
  * (now - last_interim_ts) > hard_timeout_s     — no interims either

Plus one of two scenario-specific gates:

  Scenario A — prior transcripts exist on this call (final_ts > 0 OR
    interim_ts > 0). After the 2026-05-06 follow-up the meaning is
    "confirmed speech (sustained VAD arm) + transcription absent or
    near-absent past hard_timeout_s" — NOT the looser "audio flowing
    but no transcripts." Three gates:
      (1) derived.user_active(now)                       — VAD currently armed
      (2) (now - last_vad_speaking_ts) >= sustained_speech_s
                                                         — VAD arm is sustained
                                                           (blocks 1 s noise
                                                           bursts that briefly
                                                           tripped VAD)
      (3) derived.interim_rate_per_10s(now) <= interim_rate_threshold
                                                         — Deepgram is silent
                                                           or only producing
                                                           garbage interims;
                                                           if rate > threshold,
                                                           defer to STTFreeze
    The threshold (default 0.1) is intentionally aligned with
    STTFreezeWatchdog.rate_threshold so the two watchdogs share one
    definition of "Deepgram alive enough to defer." Comparison is `<=`
    not `<` so float jitter at the boundary doesn't flip behavior on
    adjacent ticks. (Original 2026-05-06 evidence: 14 s post-turn-1
    pause was being treated as a stall; downstream evidence: VAD
    bouncing speaking↔quiet on a 1 s cadence with rate=0.0 was still
    sneaking through.)

  Scenario B — no prior transcripts on this call AND the agent has
    been quiet for >= post_greeting_silence_s. AEC/BVC may be silently
    eating the caller's voice so VAD never arms; without a VAD gate
    here we still catch this AEC-suppression failure mode (the original
    motivation for this watchdog). The post-greeting-silence floor
    keeps us from firing on a caller who simply hasn't started talking
    yet right after the greeting.

The state guard prevents false fires during legitimate SPEAKING /
COOLDOWN. PROCESSING is allowed because the LLM/TTS pipeline can be
in flight while we still expect Deepgram to be sending interims for
the next user turn.
"""

from __future__ import annotations

from typing import Optional

from .base import RateLimitedWatchdog, WatchdogContext


class AudioFlowWatchdog(RateLimitedWatchdog):
    name = "audio_flow"

    def __init__(
        self,
        *,
        hard_timeout_s: float = 5.0,
        cooldown_s: float = 10.0,
        post_greeting_silence_s: float = 20.0,
        sustained_speech_s: float = 1.5,
        interim_rate_threshold: float = 0.1,
    ) -> None:
        super().__init__(cooldown_s=cooldown_s)
        self.hard_timeout_s = hard_timeout_s
        # Why: gates scenario (B) (post-greeting silence with no prior
        # transcripts). 20 s is long enough that a thinking caller is
        # unlikely to be midway through a real reply, short enough that
        # an AEC-suppressed caller doesn't sit confused on a dead call.
        self.post_greeting_silence_s = post_greeting_silence_s
        # Why: scenario A gate against VAD bounces (a 0.3 s noise spike
        # that briefly arms VAD must not trip recovery). 1.5 s covers
        # the observed ~1.3 s bounce window with margin; short real
        # utterances ("yes"/"no") below this threshold are caught by
        # STTFreezeWatchdog instead — see the startup coupling guard
        # in agent.py.
        self.sustained_speech_s = sustained_speech_s
        # Why: scenario A defers to STTFreezeWatchdog whenever Deepgram
        # is producing interims at any meaningful rate. Aligned with
        # STTFreezeWatchdog.rate_threshold (default 0.1) so the two
        # share one "alive enough to defer" definition. Comparison in
        # evaluate() is `<=` not `<` so float jitter around the
        # boundary doesn't flip fire/no-fire on adjacent ticks.
        self.interim_rate_threshold = interim_rate_threshold

    def evaluate(self, ctx: WatchdogContext) -> Optional[str]:
        # Local-attribute access on duck-typed objects keeps this module
        # decoupled from agent.py; we never import TurnState / RawSignals
        # / DerivedSignals here.
        state_value = getattr(ctx.state, "value", str(ctx.state))
        if state_value in ("SPEAKING", "COOLDOWN"):
            return None

        derived = ctx.derived
        # audio_active is necessary but not sufficient — the per-scenario
        # gates below decide whether "audio with no transcripts" is real
        # stall vs. a normal thinking pause.
        if not derived.audio_active(ctx.now):
            return None

        raw = ctx.raw
        final_ts = getattr(raw, "last_final_ts", 0.0) or 0.0
        interim_ts = getattr(raw, "last_interim_ts", 0.0) or 0.0
        has_priors = final_ts > 0 or interim_ts > 0

        # last_tts_played_ts is set the moment the agent leaves the
        # "speaking" state (i.e., TTS playback done). 0 means the agent
        # has never spoken yet — in that case there's no greeting to
        # have followed, so scenario (B) cannot apply.
        tts_played_ts = getattr(raw, "last_tts_played_ts", 0.0) or 0.0
        agent_quiet_age = (
            ctx.now - tts_played_ts if tts_played_ts > 0 else 0.0
        )
        post_greeting_silence_ok = (
            tts_played_ts > 0 and agent_quiet_age >= self.post_greeting_silence_s
        )

        if has_priors:
            # Scenario A — prior transcripts on this call prove STT was
            # alive earlier. Three gates: (1) VAD currently armed,
            # (2) VAD arm has lasted >= sustained_speech_s (blocks
            # noise bounces), (3) Deepgram interim rate <= threshold
            # (defers to STTFreezeWatchdog when rate is meaningful).
            user_active_fn = getattr(derived, "user_active", None)
            user_active = bool(user_active_fn(ctx.now)) if callable(user_active_fn) else False
            if not user_active:
                return None

            # Gate (2) — sustained speech. Only meaningful when we are
            # in the speaking phase (last_vad_speaking_ts >
            # last_vad_quiet_ts). When user_active is True this should
            # already hold via DerivedSignals.user_active(); we
            # recompute defensively because the duck-typed contract
            # does not require user_active() to imply this ordering.
            last_vad_speaking_ts = getattr(raw, "last_vad_speaking_ts", 0.0) or 0.0
            last_vad_quiet_ts    = getattr(raw, "last_vad_quiet_ts",    0.0) or 0.0
            if last_vad_speaking_ts <= last_vad_quiet_ts:
                return None
            speaking_age = ctx.now - last_vad_speaking_ts
            if speaking_age < self.sustained_speech_s:
                return None

            # Gate (3) — sub-threshold interim rate. `<=` chosen over
            # `<` so jitter around 0.1 doesn't flip behavior tick to
            # tick. If the derived layer doesn't expose the method
            # (older test stubs), fall back to "0.0" — strictest
            # behavior, preserves the prior fire pattern.
            rate_fn = getattr(derived, "interim_rate_per_10s", None)
            interim_rate = float(rate_fn(ctx.now)) if callable(rate_fn) else 0.0
            if interim_rate > self.interim_rate_threshold:
                return None
        else:
            # Scenario B — no priors at all. Keep the un-gated path so
            # AEC/BVC suppression (caller speaking softly, VAD never
            # arms, Deepgram emits nothing) is still caught. The
            # post-greeting-silence floor keeps us from firing while a
            # caller is just collecting their thoughts after the greeting.
            if not post_greeting_silence_ok:
                return None

        final_age = (ctx.now - final_ts) if final_ts > 0 else float("inf")
        interim_age = (ctx.now - interim_ts) if interim_ts > 0 else float("inf")

        if final_age > self.hard_timeout_s and interim_age > self.hard_timeout_s:
            return "audio_flowing_no_transcripts"
        return None
