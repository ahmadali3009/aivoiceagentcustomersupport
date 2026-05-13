"""
STTNoFinalWatchdog — detector for the "speech ended without a final" class.

Filling a coverage gap that the existing trio missed:

  * `audio_flow`   covers: audio reaching Deepgram but no transcripts at all.
  * `stt_freeze`   covers: user is currently speaking, interim stream froze.
                   Gates on user_active=True (VAD).
  * `vad_mismatch` covers: VAD ↔ STT desync.

  None of them fire when the failure shape is:
    user spoke briefly → VAD went quiet → Deepgram dropped the final.

  After VAD goes quiet, `stt_freeze` disengages; the agent sits in LISTENING
  with no event ever arriving to advance the turn. Real call data (2026-05-06)
  showed 104 s of silence in this exact pattern before the caller hung up.

Trigger invariant (single AND-chain — directly expresses the bug):

  * state == LISTENING                          (between speech-end and routing)
  * speaking_end_ts > 0                         (a real speech segment occurred)
  * last_final_ts <= speaking_end_ts            (no final landed during/after
                                                 this segment — guards the
                                                 async race where final fires
                                                 just before VAD speaking_end)
  * (now - speaking_end_ts) >= timeout_s        (grace window elapsed)
  * AND one of:
      A) last_interim > speaking_end AND last_interim > last_final
         (interim from THIS segment, never finalised)
      B) last_interim <= speaking_end AND last_final <= speaking_end
         (NEITHER interim nor final emitted — utterance fully dropped)

  Case A is the most common Deepgram failure (final packet dropped).
  Case B happens on packet loss at utterance start, WS hiccup, or aggressive
  VAD clipping — and would be silently missed without the explicit branch.

Cooldown: standard `RateLimitedWatchdog` global cooldown PLUS a per-speech
override — when `last_speaking_start_ts` advances past the previous fire's
timestamp, the cooldown is bypassed so back-to-back legitimate drops are
not silently swallowed.

Recovery: the `RecoveryEngine.recover()` cascade reorders to prompt-first
when reason == "stt_no_final" (see watchdogs/recovery.py). The user hears
"Sorry, I didn't catch that. I'm still here." within ~9 s of speech end
instead of waiting 100+ s.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from .base import RateLimitedWatchdog, WatchdogContext

logger = logging.getLogger("voice-agent")


class STTNoFinalWatchdog(RateLimitedWatchdog):
    name = "stt_no_final"

    def __init__(
        self,
        *,
        timeout_s: float = 8.0,
        cooldown_s: float = 10.0,
        agent_ref: Any = None,
        metrics: Optional[Callable[..., None]] = None,
        # 3-axis VAD plausibility guard (added 2026-05-09 after temporal-
        # desync diagnosis). Suppresses fires caused by AEC-bleed-induced
        # ghost VAD speech windows: implausibly long "speaking" stretches
        # that have zero STT transcripts and overlap (or immediately
        # follow) recent TTS playback. Default thresholds tuned from
        # real laptop-loopback traces. Set max_plausible_speech_s = 0
        # to disable the guard entirely (back to pre-2026-05-09 behavior).
        max_plausible_speech_s: float = 8.0,
        tts_tail_window_s: float = 1.5,
        # During-TTS short-burst gate (added 2026-05-11). A short VAD speech
        # segment that overlapped the agent's most recent TTS interval is
        # structurally a barge-in candidate, not a stuck STT. First N=2
        # bursts within the same conversational phase → suppress; 3rd →
        # let case_a/b fire (suspect dead STT). Streak resets on routing
        # advance OR window expiry — see evaluate() for details.
        barge_in_short_burst_s: float = 2.5,
        barge_in_streak_window_s: float = 60.0,
        barge_in_streak_max: int = 2,
        barge_in_suppression_enabled: bool = True,
    ) -> None:
        super().__init__(cooldown_s=cooldown_s)
        self.timeout_s = timeout_s
        self.max_plausible_speech_s = max_plausible_speech_s
        self.tts_tail_window_s = tts_tail_window_s
        self.barge_in_short_burst_s = barge_in_short_burst_s
        self.barge_in_streak_window_s = barge_in_streak_window_s
        self.barge_in_streak_max = barge_in_streak_max
        self.barge_in_suppression_enabled = barge_in_suppression_enabled
        self._agent = agent_ref
        # Optional metrics sink. Expected interface:
        #   metrics.increment(name: str)                   — counter bump
        #   metrics.histogram(name: str, value: float)     — distribution
        # Pass None in tests to skip emission entirely.
        self._metrics = metrics
        # Timestamp of the speaking_start observed at our last fire. Used
        # by the per-speech cooldown override below.
        self._last_fire_speaking_start_ts: float = 0.0
        # STT-epoch input validation. Tracks the last epoch this watchdog
        # observed; on epoch advance (Deepgram WS reconnect) we skip one
        # tick to let the agent's reset of ctx.raw fields take effect, then
        # resume normally. See VoiceAgent._advance_stt_epoch for the
        # boundary-clearing handler this pairs with.
        self._observed_epoch_id: int = 0
        # Barge-in streak state — context-scoped (not watchdog-global).
        # Resets when _turn_routing_started_ts advances OR when the time
        # window expires, whichever comes first.
        self._barge_in_streak_count: int = 0
        self._barge_in_streak_first_ts: float = 0.0
        self._barge_in_streak_last_ts: float = 0.0
        self._barge_in_streak_last_routing_ts: float = 0.0
        # Per-burst dedup: a single VAD burst has one speaking_end value
        # that doesn't change across ticks until the user speaks again.
        # Without this dedup, the watchdog ticks (every ~1 s) would count
        # the same burst N times and escalate falsely (observed 2026-05-11
        # on a 1.66 s burst that drove the streak from 1→3 in 2 seconds).
        self._barge_in_last_seen_speaking_end_ts: float = 0.0

    def evaluate(self, ctx: WatchdogContext) -> Optional[str]:
        # Input validation — STT session boundary. Signals from a prior
        # epoch describe a WS connection that no longer exists; the
        # corresponding RawSignals fields will already have been zeroed
        # by VoiceAgent._advance_stt_epoch, but a tick that lands mid-
        # transition could still see stale values. Skipping the tick on
        # epoch change is the safety net.
        epoch = int(getattr(ctx.raw, "epoch_id", 0) or 0)
        if epoch != self._observed_epoch_id:
            self._observed_epoch_id = epoch
            return None

        state_value = getattr(ctx.state, "value", str(ctx.state))
        if state_value != "LISTENING":
            return None

        last_interim = float(getattr(ctx.raw, "last_interim_ts", 0.0) or 0.0)
        last_final   = float(getattr(ctx.raw, "last_final_ts",   0.0) or 0.0)
        speaking_end = float(getattr(ctx.raw, "last_speaking_end_ts", 0.0) or 0.0)

        if speaking_end <= 0:
            return None  # never had a speech-end event

        # VAD epoch ownership check. last_speaking_end_ts is written by a VAD
        # callback that stamps vad_epoch_id = epoch_id at write time. If they
        # don't match, this speaking_end belongs to a prior STT session and must
        # not be evaluated in the current epoch. Eliminates the async VAD callback
        # race where _advance_stt_epoch clears speaking_end but a buffered callback
        # fires afterward and re-writes it with a stale value from the dead session.
        vad_epoch = int(getattr(ctx.raw, "vad_epoch_id", 0) or 0)
        if vad_epoch != epoch:
            return None  # speaking_end is from a prior epoch

        # Completion window: covers Deepgram's ~15ms early-final artifact (final
        # arrives just before VAD silence) AND rare network reorder (~200ms late).
        # delta < -0.05 or delta > 0.2 means the final is genuinely missing.
        delta = last_final - speaking_end
        if -0.05 <= delta <= 0.2:
            return None  # final arrived within normal jitter window — turn completed

        if (ctx.now - speaking_end) < self.timeout_s:
            return None  # still inside grace window

        # Segment coherence guard. speaking_end is the END of a specific VAD
        # segment. If a NEW VAD speaking edge has fired after speaking_end,
        # the user is mid-utterance on a fresh segment — last_interim/final
        # belong to that new segment, not the one that ended. Evaluating
        # case A/B against a stale speaking_end misclassifies live speech as
        # a stuck STT and escalates to forced session_close (observed
        # 2026-05-10). Mirrors the same-segment lineage pattern used by
        # stt_freeze.py.
        last_vad_speaking_ts = float(getattr(ctx.raw, "last_vad_speaking_ts", 0.0) or 0.0)
        same_segment = last_vad_speaking_ts <= speaking_end
        if not same_segment:
            return None  # new speech segment in progress; speaking_end is stale

        # During-TTS short-burst gate (2026-05-11).
        #
        # Context-blindness fix: a short VAD speech segment whose extent
        # overlapped the agent's most recent speaking interval is
        # structurally a barge-in candidate, not a stuck STT. Real
        # barge-ins are typically 0.5-2.0 s; ghost AEC bleed is typically
        # multi-second-continuous.
        #
        # Streak limiter — AEC-swallow and real-STT-outage produce the
        # same observable shape (VAD speech, no STT). Unconditionally
        # suppressing every occurrence would make a genuine STT pipeline
        # failure invisible. Soft-suppress for the first N=2 bursts within
        # the SAME conversational phase, then let case_a/b fire.
        #
        # Streak resets when EITHER:
        #   (a) `_turn_routing_started_ts` advances → a healthy turn
        #       dispatched between bursts → prior bursts belong to a
        #       different conversational phase, OR
        #   (b) `barge_in_streak_window_s` (60 s) elapses since last burst
        #       → time-based safety net for sessions with no routing
        #       activity (e.g. permanently wedged session).
        if self.barge_in_suppression_enabled and last_vad_speaking_ts > 0:
            speaking_duration = speaking_end - last_vad_speaking_ts
            if 0.0 < speaking_duration <= self.barge_in_short_burst_s:
                # Interval-overlap test: did the VAD speech segment overlap
                # the agent's most recent speaking interval?
                agent_spk = float(getattr(ctx.raw, "last_agent_speaking_ts", 0.0) or 0.0)
                agent_qt  = float(getattr(ctx.raw, "last_agent_quiet_ts",   0.0) or 0.0)
                agent_interval_end = agent_qt if agent_qt > agent_spk else float("inf")
                during_tts = (
                    agent_spk > 0
                    and last_vad_speaking_ts < agent_interval_end
                    and speaking_end > agent_spk
                )

                if during_tts:
                    # Per-burst dedup: only count a NEW burst (new
                    # speaking_end). Same speaking_end across consecutive
                    # ticks = the shadow watchdog re-evaluating the same
                    # burst, NOT a new user attempt. Without this, the 1 s
                    # tick cadence would drive the streak 1→3 in 2 seconds
                    # for a single 1.66 s burst (observed 2026-05-11).
                    is_new_burst = (speaking_end != self._barge_in_last_seen_speaking_end_ts)
                    self._barge_in_last_seen_speaking_end_ts = speaking_end

                    # Read agent's current routing-started timestamp for
                    # phase-boundary detection. Falls back to 0.0 if
                    # agent_ref is None (test environments).
                    agent_routing_ts = 0.0
                    if self._agent is not None:
                        try:
                            agent_routing_ts = float(
                                getattr(self._agent, "_turn_routing_started_ts", 0.0) or 0.0
                            )
                        except Exception:
                            agent_routing_ts = 0.0

                    if is_new_burst:
                        # Streak reset (whichever trigger fires first).
                        if self._barge_in_streak_count > 0:
                            routing_advanced = (
                                self._barge_in_streak_last_routing_ts > 0.0
                                and agent_routing_ts > self._barge_in_streak_last_routing_ts
                            )
                            window_expired = (
                                (ctx.now - self._barge_in_streak_last_ts)
                                > self.barge_in_streak_window_s
                            )
                            if routing_advanced or window_expired:
                                reset_reason = "routing_advanced" if routing_advanced else "window_expired"
                                logger.debug(
                                    "stt_no_final barge_in_streak_reset | reason=%s "
                                    "prior_count=%d",
                                    reset_reason, self._barge_in_streak_count,
                                )
                                self._barge_in_streak_count = 0
                                self._barge_in_streak_first_ts = 0.0

                        # Increment streak (only on new burst).
                        if self._barge_in_streak_count == 0:
                            self._barge_in_streak_first_ts = ctx.now
                        self._barge_in_streak_count += 1
                        self._barge_in_streak_last_ts = ctx.now
                        self._barge_in_streak_last_routing_ts = agent_routing_ts

                    if self._barge_in_streak_count > self.barge_in_streak_max:
                        # Escalate: too many short during-TTS bursts within
                        # a single conversational phase — likely a real STT
                        # pipeline issue, not benign barge-ins. Let
                        # case_a/b fire below.
                        #
                        # Log/metric only on new-burst transitions to avoid
                        # 1 Hz spam from same-burst re-evaluations after the
                        # escalation threshold is crossed.
                        if is_new_burst:
                            logger.warning(
                                "stt_no_final BARGE_IN_STREAK_EXCEEDED | "
                                "streak=%d in %.1fs phase_routing_ts=%.3f — "
                                "letting case_a/b evaluate (suspect dead STT)",
                                self._barge_in_streak_count,
                                ctx.now - self._barge_in_streak_first_ts,
                                agent_routing_ts,
                            )
                            if self._metrics is not None:
                                try:
                                    self._metrics.increment("stt_no_final_barge_in_streak_exceeded")
                                except Exception:
                                    pass
                        # Fall through to case_a/b evaluation (every tick;
                        # watchdog cooldown will gate the actual fire).
                    else:
                        # Log/metric only on new bursts — same dedup
                        # rationale as the escalation branch above.
                        if is_new_burst:
                            logger.info(
                                "stt_no_final SUPPRESSED | barge_in_short_burst_during_tts "
                                "speaking_duration=%.2fs streak=%d/%d "
                                "agent_speaking_age=%.2fs agent_quiet_age=%.2fs",
                                speaking_duration,
                                self._barge_in_streak_count,
                                self.barge_in_streak_max,
                                (ctx.now - agent_spk) if agent_spk > 0 else float("inf"),
                                (ctx.now - agent_qt)  if agent_qt  > 0 else float("inf"),
                            )
                            if self._metrics is not None:
                                try:
                                    self._metrics.increment("stt_no_final_barge_in_suppressed")
                                except Exception:
                                    pass
                        return None  # barge-in candidate; do not fire recovery

        # Two failure shapes both qualify as "speech ended without a final":
        #   A) interim from this segment, no final  (Deepgram dropped final)
        #   B) NEITHER interim nor final emitted    (utterance fully dropped)
        case_a = (last_interim > last_final and last_interim > speaking_end)
        case_b = (last_interim <= speaking_end and last_final <= speaking_end)
        if not (case_a or case_b):
            return None  # final caught up, or interim is from prior segment

        # 3-axis VAD plausibility guard (2026-05-09).
        #
        # Failure mode this catches: TTS plays through speakers, leaks into
        # mic via partial AEC, Silero VAD interprets the leakage as
        # continuous user speech for the entire TTS playback (sometimes
        # with a tail extending 1-2 s after TTS ends due to AEC residue).
        # The result is a "speaking" segment of 30-40 s with zero
        # transcripts — physically impossible for a human, structurally
        # bias-fired by case=B logic if not blocked.
        #
        # Suppression conditions (all three must hold):
        #   1. speaking_duration > max_plausible_speech_s (default 8 s).
        #      Real human utterances are short.
        #   2. No interim and no final emitted at any point inside the
        #      VAD speech window. Deepgram correctly says "no transcribable
        #      speech here" — confirming there was none, contra VAD.
        #   3. TTS overlapped the VAD window OR ended within
        #      tts_tail_window_s before speech started (covers AEC tail).
        #
        # Only suppresses when (1) AND (2) AND (3). Real wedges (short
        # utterance, no overlap, real interim missing) still fire normally.
        if self.max_plausible_speech_s > 0:
            last_vad_speaking_ts = float(getattr(ctx.raw, "last_vad_speaking_ts", 0.0) or 0.0)
            last_tts_played_ts = float(getattr(ctx.raw, "last_tts_played_ts", 0.0) or 0.0)
            if last_vad_speaking_ts > 0:
                speaking_duration = speaking_end - last_vad_speaking_ts
                # Axis 1 — implausible duration
                axis1_long_speech = speaking_duration > self.max_plausible_speech_s
                # Axis 2 — no STT transcripts inside the VAD speech window
                axis2_no_stt_in_window = (
                    last_interim < last_vad_speaking_ts
                    and last_final < last_vad_speaking_ts
                )
                # Axis 3 — TTS contamination: TTS overlapped the window,
                # OR TTS ended just before speech started (AEC tail).
                tts_overlapped = (
                    last_tts_played_ts > last_vad_speaking_ts
                    and last_tts_played_ts < speaking_end
                )
                tts_tail_into_speech = (
                    last_tts_played_ts > 0
                    and last_vad_speaking_ts > last_tts_played_ts
                    and (last_vad_speaking_ts - last_tts_played_ts) <= self.tts_tail_window_s
                )
                axis3_tts_contamination = tts_overlapped or tts_tail_into_speech

                if axis1_long_speech and axis2_no_stt_in_window and axis3_tts_contamination:
                    logger.info(
                        "stt_no_final SUPPRESSED | suspect_echo_contaminated_vad "
                        "speaking_duration=%.1fs no_stt_in_window=true "
                        "tts_overlapped=%s tts_tail_into_speech=%s "
                        "tts_end_age=%.2fs",
                        speaking_duration,
                        tts_overlapped,
                        tts_tail_into_speech,
                        (ctx.now - last_tts_played_ts) if last_tts_played_ts > 0 else float("inf"),
                    )
                    return None  # ghost VAD speech — do not fire recovery

        # Observability — log + metric BEFORE returning so every fire is
        # debuggable without re-instrumenting.
        delay_s = ctx.now - speaking_end
        # 2026-05-08 instrumentation — enriched fire log includes every
        # timestamp needed to bisect VAD-lag vs STT-silence vs clock-drift
        # without parsing JSONL. Fields requested explicitly during the
        # post-TTS-desync diagnosis.
        last_stt_event = float(getattr(ctx.raw, "last_stt_event_ts", 0.0) or 0.0)
        last_vad_speaking = float(getattr(ctx.raw, "last_vad_speaking_ts", 0.0) or 0.0)
        last_tts_played = float(getattr(ctx.raw, "last_tts_played_ts", 0.0) or 0.0)
        # Ages relative to now — easier to read than absolute monotonic ts.
        stt_event_age_s = (ctx.now - last_stt_event) if last_stt_event > 0 else float("inf")
        vad_speaking_age_s = (ctx.now - last_vad_speaking) if last_vad_speaking > 0 else float("inf")
        tts_played_age_s = (ctx.now - last_tts_played) if last_tts_played > 0 else float("inf")
        logger.info(
            "stt_no_final trigger | case=%s delay=%.1fs "
            "vad_speech_end_age=%.2fs vad_speech_start_age=%.2fs "
            "stt_event_age=%.2fs tts_end_age=%.2fs "
            "last_interim=%.3f last_final=%.3f speaking_end=%.3f "
            "watchdog_now=%.3f",
            "A" if case_a else "B", delay_s,
            delay_s, vad_speaking_age_s,
            stt_event_age_s, tts_played_age_s,
            last_interim, last_final, speaking_end, ctx.now,
        )
        if self._metrics is not None:
            try:
                self._metrics.increment("stt_no_final_fires")
                self._metrics.histogram(
                    "stt_no_final_delay_ms", delay_s * 1000.0,
                )
            except Exception:
                logger.debug("stt_no_final metrics emit failed", exc_info=True)

        # Mark the agent so the next normal turn can increment the
        # `stt_no_final_recovered` counter (success-rate observability).
        if self._agent is not None:
            try:
                self._agent._stt_no_final_pending = True
            except Exception:
                pass

        # Remember the speaking_start timestamp at fire time, so the
        # per-speech cooldown override knows when a *new* speech segment
        # has begun and the global cooldown should be bypassed.
        speaking_start = float(
            getattr(ctx.raw, "last_vad_speaking_ts", 0.0) or 0.0
        )
        self._last_fire_speaking_start_ts = speaking_start
        return "stt_no_final"

    # ------------------------------------------------------------------
    # Per-speech cooldown override.
    #
    # Problem with the global RateLimitedWatchdog cooldown: a busy network
    # with bursty drops produces "first fire recovered, second fire silently
    # swallowed → silence again". The per-segment cooldown override clears
    # the cooldown when a new speech segment begins (last_vad_speaking_ts
    # advances past the timestamp captured at the last fire), so the second
    # legitimate drop is not gated by the first one.
    # ------------------------------------------------------------------
    def should_fire_with_speech_check(self, *, now: float, raw: Any) -> bool:
        """Combines the parent's `should_fire` with a per-speech override.
        Caller passes the current RawSignals so we can read
        `last_vad_speaking_ts`."""
        if self.should_fire(now):
            return True
        # Global cooldown says no — but if a fresh speech segment has
        # started since our last fire, bypass it.
        speaking_start_now = float(
            getattr(raw, "last_vad_speaking_ts", 0.0) or 0.0
        )
        if (
            speaking_start_now > 0.0
            and speaking_start_now > self._last_fire_speaking_start_ts
        ):
            return True
        return False
