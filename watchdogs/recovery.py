"""
Phase 4 RecoveryEngine — single orchestration entry point for active
STT recovery driven by the shadow watchdog evaluators.

Three-stage cascade (soft → medium → hard):
  Stage 1: soft_reset      — call _stt_soft_reset(...) and probe for
                              fresh STT activity within probe_s.
  Stage 2: prompt_probe    — speak a short recovery prompt (bilingual
                              based on caller language hint), wait for
                              probe_s for STT activity. Also has the
                              side effect of forcing TTS → AEC re-warmup.
  Stage 3: session_close   — session.aclose(); frontend reconnects.

Cascade is gated by `mode`:
  "shadow"   — recover() is a no-op (returns immediately, no trace)
  "log_only" — emits per-stage traces with extra.dry_run=true but
                does NOT call _stt_soft_reset / say / aclose
  "soft"     — runs Stages 1+2; skips Stage 3
  "active"   — runs all three stages

Storm guard: sliding-window cap. At most `max_per_window` recoveries
are allowed within any `window_s` seconds. The (N+1)th recovery within
a full window is rejected — emits trigger="recovery_storm",
final_status="aborted". The cap resets as old timestamps fall out of
the window, so a long call with well-spaced stalls remains covered.
The legacy `max_per_call` parameter is accepted as an alias for
backward compatibility.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Deque, Optional

from .validation import RecoveryEvent

logger = logging.getLogger("voice-agent")


# Modes recognised by the engine. Anything else is treated as "shadow".
_MODES = ("shadow", "log_only", "soft", "active")

# Grace sleep used by `_run_soft_reset_with_resume_guard` before checking
# whether the caller has resumed speaking. 0.3 s gives VAD/STT writers time
# to update their respective timestamps if the user is just-about-to-speak
# at scheduling time. Shorter risks the user's onset edge not landing yet;
# longer pointlessly delays the WS reset for genuinely-silent users.
_RESUME_GUARD_SLEEP_S = 0.3


def _session_is_running(session) -> bool:
    """Lifecycle guard — True iff the AgentSession is in a state where
    it will accept new say()/aclose() calls without raising.

    LiveKit's AgentSession.say() raises RuntimeError("AgentSession isn't
    running") when `_activity is None` (session not started or already
    closed). `_closing` flips True during shutdown. Conservative reading:
    must have an activity AND not be closing.

    Returns True on inspection failure so the caller still attempts
    the call — losing recovery is worse than a noisy traceback.
    """
    if session is None:
        return False
    try:
        if getattr(session, "_closing", False):
            return False
        if getattr(session, "_activity", "missing") is None:
            return False
    except Exception:
        return True
    return True


@dataclass(frozen=True)
class RecoveryOutcome:
    reason: str
    source: str                         # the watchdog name
    succeeded_at_stage: Optional[str]   # "soft_reset" | "prompt_probe" | "session_close" | None
    duration_ms: int
    final_status: str                   # "recovered" | "escalated" | "aborted" | "skipped"
    stages_attempted: tuple             # tuple of stage names attempted (no Stage 3 in soft mode)
    stt_event_advanced_by_ms: Optional[int]
    extra: dict = field(default_factory=dict)


class RecoveryEngine:
    """One-call instance shared across all active watchdogs.

    Constructed in agent.py at the start of each call and passed into
    the active runner. Stateless except for the sliding-window timestamp
    deque that drives the storm guard.
    """

    def __init__(
        self,
        *,
        session,
        agent_ref,
        deepgram_kwargs: dict,
        emit_voice_trace: Callable[..., None],
        room_name: Optional[str],
        soft_reset_probe_s: float = 8.0,
        prompt_probe_s: float = 8.0,
        prompt_text_en: str = "Sorry, I didn't catch that. I'm still here.",
        prompt_text_ar: str = "آسف، ما سمعتك. أنا هنا.",
        max_per_window: int = 3,
        window_s: float = 60.0,
        mode: str = "shadow",
        # Injected so tests can replace _stt_soft_reset without monkey-patching
        # the agent module.
        soft_reset_callable: Optional[Callable[..., Awaitable[bool]]] = None,
        clock: Callable[[], float] = time.monotonic,
        # Backward-compat alias — older callers pass max_per_call.
        # When set, it overrides max_per_window so existing wiring keeps
        # working unchanged. Remove once all call sites have migrated.
        max_per_call: Optional[int] = None,
        # Force-close escape — promote to Stage 3 (session_close) even
        # in mode=soft after N consecutive recoveries with
        # final_status="escalated". Why: in soft mode the cascade
        # stops before session_close, so a string of failed recoveries
        # leaves the user talking into a wedged WS forever. After N
        # back-to-back escalations the WS is clearly not coming back
        # via soft means; closing the session lets the frontend
        # reconnect on a fresh TCP path.
        # Default 2 — one escalation may be transient, two in a row
        # is a real wedge that warrants the harder action. Set to 0
        # to disable (preserves pre-escape behavior).
        force_close_after_n_escalated: int = 2,
    ) -> None:
        self._session = session
        self._agent = agent_ref
        self._deepgram_kwargs = deepgram_kwargs
        self._emit = emit_voice_trace
        self._room_name = room_name
        self._soft_probe_s = soft_reset_probe_s
        self._prompt_probe_s = prompt_probe_s
        self._prompt_en = prompt_text_en
        self._prompt_ar = prompt_text_ar
        self._max_per_window = max_per_call if max_per_call is not None else max_per_window
        self._window_s = window_s
        self._mode = mode if mode in _MODES else "shadow"
        self._soft_reset_callable = soft_reset_callable
        self._clock = clock
        # Sliding-window timestamps — appended at the START of each
        # recover() that is allowed to run, pruned of entries older than
        # window_s on every call. The storm guard fires when the deque
        # already holds max_per_window entries within the live window.
        self._recovery_timestamps: Deque[float] = deque()
        # Concurrency guard. Set True at the start of recover(), cleared
        # in finally. Two triggers firing within the same ~100 ms window
        # (e.g. the keepalive log handler and the audio_flow watchdog
        # both reacting to the same WS death) would otherwise both run
        # the cascade concurrently — functionally idempotent because
        # _reconnect_event.set() is, but we'd duplicate every recovery
        # trace in the ledger. The guard keeps observability clean.
        # Also exposed to shadow_runner: while _in_progress is True the
        # runner suppresses watchdog evaluation, so a watchdog cannot
        # fire on the symptoms a still-running recovery is trying to fix.
        self._in_progress: bool = False
        # Counter of consecutive recoveries that ended final_status=
        # "escalated". Reset to 0 on any "recovered" outcome (one
        # success means we're back on track). When this exceeds
        # _force_close_after_n the next recovery promotes to Stage 3
        # (session_close) even in soft mode.
        self._consecutive_escalated: int = 0
        self._force_close_after_n: int = force_close_after_n_escalated

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def in_progress(self) -> bool:
        return self._in_progress

    async def recover(self, *, reason: str, source: str) -> RecoveryOutcome:
        """Run the cascade per the configured mode.

        Returns an outcome dict-equivalent dataclass. The runner uses
        the outcome's final_status to decide what telemetry to emit
        and whether to advance.
        """
        start_ts = self._clock()
        stages_attempted: list = []

        # Mode short-circuit: shadow = no-op
        if self._mode == "shadow":
            return RecoveryOutcome(
                reason=reason, source=source, succeeded_at_stage=None,
                duration_ms=0, final_status="skipped",
                stages_attempted=tuple(), stt_event_advanced_by_ms=None,
                extra={"mode": "shadow"},
            )

        # Concurrency guard — another recover() is already running on
        # this engine. Idempotent at the WS layer (_reconnect_event.set()
        # is a no-op the second time), but we suppress the duplicate
        # cascade so it doesn't pollute the ledger / probe race against
        # the first one's results. The first trigger wins and owns the
        # observability.
        if self._in_progress:
            self._emit(
                trigger="recovery",
                event_name=None,
                raw=getattr(self._agent, "_raw", None),
                derived=getattr(self._agent, "_derived", None),
                room=self._room_name,
                turn_id=getattr(self._agent, "_turn_id", None),
                extra={
                    "reason": reason,
                    "source": source,
                    "mode": self._mode,
                    "final_status": "skipped",
                    "stages_attempted": [],
                    "skipped_reason": "concurrent_recovery_in_progress",
                },
            )
            return RecoveryOutcome(
                reason=reason, source=source, succeeded_at_stage=None,
                duration_ms=0, final_status="skipped",
                stages_attempted=tuple(),
                stt_event_advanced_by_ms=None,
                extra={"mode": self._mode, "skipped_reason": "concurrent"},
            )
        self._in_progress = True
        try:
            outcome = await self._recover_impl(
                reason=reason, source=source,
                start_ts=start_ts, stages_attempted=stages_attempted,
            )

            # Force-close escape. The cascade has resolved; based on its
            # final_status we either reset or increment the consecutive-
            # escalated counter, then decide whether the threshold has
            # been hit and Stage 3 should be promoted into soft mode.
            if outcome.final_status == "recovered":
                # Any single successful recovery proves the path is
                # back on track — flush the streak.
                self._consecutive_escalated = 0
            elif outcome.final_status == "escalated":
                self._consecutive_escalated += 1
                should_force_close = (
                    self._force_close_after_n > 0
                    and self._consecutive_escalated >= self._force_close_after_n
                    and self._mode == "soft"
                    and _session_is_running(self._session)
                )
                if should_force_close:
                    logger.warning(
                        "RecoveryEngine: %d consecutive escalated recoveries — "
                        "promoting to session_close in soft mode "
                        "(force_close_after_n=%d). Frontend will reconnect.",
                        self._consecutive_escalated, self._force_close_after_n,
                    )
                    await self._run_session_close(reason=reason, source=source)
                    forced = RecoveryOutcome(
                        reason=reason, source=source,
                        succeeded_at_stage="session_close",
                        duration_ms=int((self._clock() - start_ts) * 1000),
                        final_status="force_closed",
                        stages_attempted=tuple(list(outcome.stages_attempted) + ["session_close"]),
                        stt_event_advanced_by_ms=None,
                        extra={
                            **outcome.extra,
                            "force_close": True,
                            "consecutive_escalated": self._consecutive_escalated,
                            "force_close_after_n": self._force_close_after_n,
                        },
                    )
                    self._emit_overall(forced)
                    # Counter reset after taking the harder action so the
                    # NEXT call's failures aren't pre-counted into another
                    # immediate force-close on top.
                    self._consecutive_escalated = 0
                    return forced
            # "skipped" / "aborted" — neither increment nor reset.
            return outcome
        finally:
            self._in_progress = False

    async def _recover_impl(
        self, *, reason: str, source: str,
        start_ts: float, stages_attempted: list,
    ) -> RecoveryOutcome:
        """The real cascade body. Split out so the public recover()
        can wrap it in the _in_progress try/finally without drowning
        the existing logic in indentation."""

        # Storm guard — sliding window. Prune timestamps older than
        # window_s, then check whether the live window is already full.
        cutoff = start_ts - self._window_s
        while self._recovery_timestamps and self._recovery_timestamps[0] < cutoff:
            self._recovery_timestamps.popleft()
        if len(self._recovery_timestamps) >= self._max_per_window:
            self._emit_storm(reason=reason, source=source)
            return RecoveryOutcome(
                reason=reason, source=source, succeeded_at_stage=None,
                duration_ms=int((self._clock() - start_ts) * 1000),
                final_status="aborted",
                stages_attempted=tuple(),
                stt_event_advanced_by_ms=None,
                extra={"mode": self._mode, "reason_aborted": "storm_guard"},
            )
        self._recovery_timestamps.append(start_ts)

        # Capture pre-cascade STT staleness so the trace records
        # how stale the inference path was when we acted.
        pre_stt_event_age_ms = self._stt_event_age_ms()

        # Record this as a RecoveryEvent on the agent ledger for the
        # Phase 3.5 validation report. The source is the watchdog name
        # so post-Phase-4 reports can break down recoveries by which
        # evaluator triggered them.
        self._record_recovery_event(source=source)

        # Tier-3 follow-up — prompt-first cascade for stt_no_final.
        #
        # The default ordering is soft_reset (silent ~6-8 s probe) →
        # prompt_probe → session_close. For stt_no_final fires that's
        # an extra 6-8 s of dead air on top of the 8 s watchdog timeout
        # the caller already endured — patching 100 s of silence into
        # 14-16 s of silence is not the UX we want. For this ONE reason,
        # play the prompt FIRST (caller hears acknowledgement within
        # ~1 s) and run the soft_reset in the background.
        #
        # Other reasons (stt_freeze, audio_flow, vad_mismatch) keep the
        # default soft-first ordering — they're already tuned and
        # stable in production, no need to risk a regression.
        if reason == "stt_no_final":
            return await self._recover_prompt_first(
                reason=reason, source=source, start_ts=start_ts,
                pre_stt_event_age_ms=pre_stt_event_age_ms,
            )

        try:
            # Stage 1 — soft reset
            stages_attempted.append("soft_reset")
            soft_ok = await self._run_soft_reset(reason=reason, source=source)
            if soft_ok:
                advanced = self._stt_event_advanced_by_ms_since(pre_stt_event_age_ms)
                outcome = RecoveryOutcome(
                    reason=reason, source=source,
                    succeeded_at_stage="soft_reset",
                    duration_ms=int((self._clock() - start_ts) * 1000),
                    final_status="recovered",
                    stages_attempted=tuple(stages_attempted),
                    stt_event_advanced_by_ms=advanced,
                    extra={"mode": self._mode},
                )
                self._emit_overall(outcome)
                return outcome

            # Stage 2 — recovery prompt + probe
            stages_attempted.append("prompt_probe")
            prompt_ok = await self._run_prompt_probe(reason=reason, source=source)
            if prompt_ok:
                advanced = self._stt_event_advanced_by_ms_since(pre_stt_event_age_ms)
                outcome = RecoveryOutcome(
                    reason=reason, source=source,
                    succeeded_at_stage="prompt_probe",
                    duration_ms=int((self._clock() - start_ts) * 1000),
                    final_status="recovered",
                    stages_attempted=tuple(stages_attempted),
                    stt_event_advanced_by_ms=advanced,
                    extra={"mode": self._mode},
                )
                self._emit_overall(outcome)
                return outcome

            # Stage 3 — session close (only in "active" mode)
            if self._mode == "active":
                stages_attempted.append("session_close")
                await self._run_session_close(reason=reason, source=source)
                outcome = RecoveryOutcome(
                    reason=reason, source=source,
                    succeeded_at_stage="session_close",
                    duration_ms=int((self._clock() - start_ts) * 1000),
                    final_status="escalated",
                    stages_attempted=tuple(stages_attempted),
                    stt_event_advanced_by_ms=None,
                    extra={"mode": self._mode},
                )
                self._emit_overall(outcome)
                return outcome

            # soft mode: cascade exhausted without escalating to close
            outcome = RecoveryOutcome(
                reason=reason, source=source, succeeded_at_stage=None,
                duration_ms=int((self._clock() - start_ts) * 1000),
                final_status="escalated",
                stages_attempted=tuple(stages_attempted),
                stt_event_advanced_by_ms=None,
                extra={"mode": self._mode, "stage3_skipped": True},
            )
            self._emit_overall(outcome)
            return outcome

        except Exception as e:
            logger.debug("RecoveryEngine.recover raised: %s", e, exc_info=True)
            outcome = RecoveryOutcome(
                reason=reason, source=source, succeeded_at_stage=None,
                duration_ms=int((self._clock() - start_ts) * 1000),
                final_status="aborted",
                stages_attempted=tuple(stages_attempted),
                stt_event_advanced_by_ms=None,
                extra={"mode": self._mode, "exception": type(e).__name__},
            )
            self._emit_overall(outcome)
            return outcome

    # ------------------------------------------------------------------
    # Tier-3 follow-up — prompt-first cascade for stt_no_final
    # ------------------------------------------------------------------

    async def _recover_prompt_first(
        self,
        *,
        reason: str,
        source: str,
        start_ts: float,
        pre_stt_event_age_ms: Optional[int],
    ) -> RecoveryOutcome:
        """Reordered cascade: prompt_probe (sync) → background soft_reset.

        Used only for ``reason == "stt_no_final"``. The caller has already
        endured an 8 s grace window before we got here; running the silent
        soft_reset first would add another 6-8 s of dead air. Instead we
        play the recovery prompt immediately (caller hears acknowledgement
        within ~1 s) and run the soft_reset in the background.

        The background soft_reset includes a **skip-if-user-resumed**
        guard: if VAD has fired a fresh speaking_start since we scheduled
        the task, skip the WS reset — resetting it now would interrupt
        the caller's repeat utterance and cascade into a second
        stt_no_final ~8 s later.
        """
        # Bounded agent-quiet gate (2026-05-11). Wait briefly for the agent
        # to finish speaking before injecting the recovery prompt. Prevents
        # the "ghost interruption" where the prompt overlaps in-flight TTS
        # and trips _SegmentSynchronizerImpl.on_playback_started called
        # after start_fut is set. Bounded at 3 s so recovery isn't stalled
        # if the quiet edge never fires.
        gate_deadline = self._clock() + 3.0
        while self._clock() < gate_deadline:
            raw = getattr(self._agent, "_raw", None)
            if raw is None:
                break
            if raw.last_agent_quiet_ts >= raw.last_agent_speaking_ts:
                break  # agent is quiet (or never spoke since last quiet edge)
            await asyncio.sleep(0.2)

        # Anchor recovery_started_at HERE, BEFORE the prompt audio plays
        # (2026-05-12 fix). Previously this was captured AFTER
        # `_run_prompt_probe` returned, ~10 s later — any user reply to the
        # prompt had a speaking_start timestamp from BEFORE this anchor, so
        # the resume guard misclassified them as "not resumed" and proceeded
        # with the soft_reset that killed their in-flight interim (observed
        # 2026-05-12 with an 'Okay' reply lost). The gate above is dead
        # time; the user can't reasonably reply until the prompt actually
        # plays. Anchor here = correct semantic moment.
        recovery_started_at = self._clock()

        stages_attempted: list = ["prompt_probe"]

        prompt_ok = await self._run_prompt_probe(reason=reason, source=source)

        if prompt_ok:
            # Prompt reached the caller; schedule a background WS cleanup
            # with the resume guard so we don't interrupt their reply.
            # recovery_started_at was captured BEFORE _run_prompt_probe
            # above (see comment near the anchor capture).
            asyncio.create_task(
                self._run_soft_reset_with_resume_guard(
                    reason=reason,
                    source=source,
                    recovery_started_at=recovery_started_at,
                )
            )
            stages_attempted.append("soft_reset_background")
            advanced = self._stt_event_advanced_by_ms_since(pre_stt_event_age_ms)
            outcome = RecoveryOutcome(
                reason=reason, source=source,
                succeeded_at_stage="prompt_probe",
                duration_ms=int((self._clock() - start_ts) * 1000),
                final_status="recovered",
                stages_attempted=tuple(stages_attempted),
                stt_event_advanced_by_ms=advanced,
                extra={"mode": self._mode, "cascade": "prompt_first"},
            )
        else:
            # Probe timed out — STT is deeply frozen. The caller has already
            # waited 8s (grace) + 8-11s (probe) = ~19s. Skip the resume guard
            # and do a synchronous hard WS reconnect. This mirrors exactly what
            # the audio_flow watchdog does and recovers in ~1.25s when it fires.
            stages_attempted.append("hard_reset")
            hard_ok = await self._run_soft_reset(reason=reason, source=source)
            advanced = self._stt_event_advanced_by_ms_since(pre_stt_event_age_ms)
            outcome = RecoveryOutcome(
                reason=reason, source=source,
                succeeded_at_stage="hard_reset" if hard_ok else None,
                duration_ms=int((self._clock() - start_ts) * 1000),
                final_status="recovered" if hard_ok else "escalated",
                stages_attempted=tuple(stages_attempted),
                stt_event_advanced_by_ms=advanced if hard_ok else None,
                extra={"mode": self._mode, "cascade": "prompt_first"},
            )
        self._emit_overall(outcome)
        return outcome

    async def _run_soft_reset_with_resume_guard(
        self,
        *,
        reason: str,
        source: str,
        recovery_started_at: float,
    ) -> None:
        """Background soft_reset that skips if the caller has resumed speaking.

        Three skip triggers (ANY one defers the reset):
          1. VAD onset POST-recovery:
             `_stt_last_speaking_start_ts > recovery_started_at`
             Catches "user started speaking after the prompt".
          2. Interim arrived POST-recovery:
             `last_interim_ts > recovery_started_at`
             Catches "Deepgram already produced text in this window" (the
             'Okay' case from 2026-05-12). An interim in flight implies
             mid-utterance; killing the WS now orphans the final.
          3. Epoch advanced during our sleep:
             `epoch_id_after != epoch_id_before`
             Some concurrent code path already reset the WS. Our reset
             would clobber the fresh WS — skip.

        Both (1) and (2) use the MAX of pre-sleep and post-sleep snapshots.
        `last_interim_ts` is zeroed on epoch advance (agent.py:2258), so a
        value that was evidence pre-sleep can disappear post-sleep —
        taking max preserves the evidence across that boundary.

        `recovery_started_at` MUST be captured BEFORE the prompt audio
        plays (see `_recover_prompt_first`). If captured later, the
        comparisons can appear stale even though the user is mid-reply.

        The `_raw` reference is re-fetched after the sleep (not cached).
        Current code constructs `_raw` once at agent.py:1610 and mutates
        fields in-place, so the re-fetch returns the same instance. If a
        future refactor ever swaps `_raw` on reconnect (e.g., per-session
        RawSignals), this pattern stays correct without modification.
        Defensive, zero-cost.
        """
        # PRE-SLEEP snapshot from the pre-sleep _raw reference.
        raw_before = getattr(self._agent, "_raw", None)
        pre_speaking_start = float(
            getattr(self._agent, "_stt_last_speaking_start_ts", 0.0) or 0.0
        )
        pre_interim_ts = (
            float(getattr(raw_before, "last_interim_ts", 0.0) or 0.0)
            if raw_before is not None else 0.0
        )
        pre_epoch_id = (
            int(getattr(raw_before, "epoch_id", 0) or 0)
            if raw_before is not None else 0
        )

        # Grace sleep — gives VAD/STT writers time to update their
        # respective timestamps if the user is just about to speak.
        try:
            await asyncio.sleep(_RESUME_GUARD_SLEEP_S)
        except asyncio.CancelledError:
            return

        # POST-SLEEP snapshot. RE-FETCH `_raw` to avoid comparing against
        # a captured stale reference if the instance is ever swapped.
        raw_after = getattr(self._agent, "_raw", None)
        post_speaking_start = float(
            getattr(self._agent, "_stt_last_speaking_start_ts", 0.0) or 0.0
        )
        post_interim_ts = (
            float(getattr(raw_after, "last_interim_ts", 0.0) or 0.0)
            if raw_after is not None else 0.0
        )
        post_epoch_id = (
            int(getattr(raw_after, "epoch_id", 0) or 0)
            if raw_after is not None else 0
        )

        # _stt_last_speaking_start_ts is NEVER cleared (agent.py:3951-3953
        # comment — "non-clearing mirror"), so post is reliable; pre is
        # the same value or older. Use post directly.
        speaking_start = post_speaking_start

        # last_interim_ts IS cleared on epoch advance — use max so a value
        # captured pre-sleep isn't lost when the epoch advances mid-sleep.
        last_interim_ts = max(pre_interim_ts, post_interim_ts)

        user_resumed_vad = speaking_start > recovery_started_at
        user_resumed_stt = last_interim_ts > recovery_started_at
        epoch_advanced_in_sleep = post_epoch_id != pre_epoch_id

        if user_resumed_vad or user_resumed_stt or epoch_advanced_in_sleep:
            if epoch_advanced_in_sleep:
                outcome = "skipped_epoch_advanced"
            elif user_resumed_vad and user_resumed_stt:
                outcome = "skipped_user_resumed_both"
            elif user_resumed_stt:
                outcome = "skipped_user_resumed_stt"
            else:
                outcome = "skipped_user_resumed_vad"
            logger.info(
                "stt_no_final background soft_reset skipped — %s "
                "(vad_resumed=%s stt_resumed=%s epoch_advanced=%s "
                "speaking_start=%.3f last_interim_ts=%.3f "
                "recovery_started_at=%.3f pre_epoch=%d post_epoch=%d)",
                outcome,
                user_resumed_vad, user_resumed_stt, epoch_advanced_in_sleep,
                speaking_start, last_interim_ts, recovery_started_at,
                pre_epoch_id, post_epoch_id,
            )
            self._emit_stage(
                stage="soft_reset", reason=reason, source=source,
                dry_run=False, outcome=outcome,
                duration_ms=int((self._clock() - recovery_started_at) * 1000),
            )
            return

        # Caller is still silent and no concurrent reset happened —
        # safe to reset the WS.
        try:
            await self._run_soft_reset(reason=reason, source=source)
        except Exception:
            logger.debug(
                "background soft_reset raised", exc_info=True,
            )

    # ------------------------------------------------------------------
    # Stage runners
    # ------------------------------------------------------------------

    async def _run_soft_reset(self, *, reason: str, source: str) -> bool:
        """Stage 1. Returns True iff STT activity was observed within probe_s."""
        if self._mode == "log_only":
            self._emit_stage(stage="soft_reset", reason=reason, source=source,
                             dry_run=True, outcome="dry_run")
            return False  # dry-run never claims success; cascade continues
        # Real soft reset
        stage_start = self._clock()
        ok = False
        try:
            if self._soft_reset_callable is not None:
                ok = await self._soft_reset_callable(self._session, self._deepgram_kwargs)
            else:
                # Default to the agent.py implementation. Imported lazily
                # so this module has no top-level coupling to agent.py.
                from agent import _stt_soft_reset as _default_soft_reset  # type: ignore
                ok = await _default_soft_reset(self._session, self._deepgram_kwargs)
        except Exception:
            logger.debug("soft_reset call raised", exc_info=True)
            ok = False
        if not ok:
            self._emit_stage(stage="soft_reset", reason=reason, source=source,
                             dry_run=False, outcome="failed",
                             duration_ms=int((self._clock() - stage_start) * 1000))
            return False

        recovered = await self._probe_stt(self._soft_probe_s)
        self._emit_stage(stage="soft_reset", reason=reason, source=source,
                         dry_run=False,
                         outcome="recovered" if recovered else "no_activity",
                         duration_ms=int((self._clock() - stage_start) * 1000))
        return recovered

    async def _run_prompt_probe(self, *, reason: str, source: str) -> bool:
        """Stage 2. Speaks the recovery prompt and probes for STT activity."""
        stage_start = self._clock()
        if self._mode == "log_only":
            self._emit_stage(stage="prompt_probe", reason=reason, source=source,
                             dry_run=True, outcome="dry_run")
            return False
        # Pick prompt language from the agent's last-seen state if
        # available; default to English.
        prompt_text = self._prompt_en
        try:
            last_user_text = getattr(self._agent, "_last_user_text", "") or ""
            if any("؀" <= ch <= "ۿ" for ch in last_user_text):
                prompt_text = self._prompt_ar
        except Exception:
            pass

        # Lifecycle guard — the AgentSession may have entered shutdown
        # between Stage 1 and here (e.g. Stage 1 escalated, or the user
        # disconnected mid-recovery). Calling session.say on a stopped
        # session raises RuntimeError("AgentSession isn't running") and
        # surfaces in logs as a noisy traceback. Treat shutdown as
        # "skip Stage 2" — recovery never escalates from here, by design.
        if not _session_is_running(self._session):
            self._emit_stage(stage="prompt_probe", reason=reason, source=source,
                             dry_run=False, outcome="session_not_running",
                             duration_ms=int((self._clock() - stage_start) * 1000))
            return False

        # Tier-1 long-call stability — clear the agent's cross-turn buffers
        # before playing the recovery prompt. The prompt explicitly tells
        # the user to re-attempt; any held fragment (`_last_user_text`) or
        # orphaned RAG block (`_pending_rag_block`) would otherwise merge
        # into the fresh utterance and produce garbage like
        # "Tell me about <fresh post-recovery sentence>". Stage 1 (soft_reset)
        # stays untouched — that path is silent and may legitimately recover
        # mid-utterance, where fragment merge IS the desired behavior.
        try:
            reset_fn = getattr(self._agent, "_reset_pending_buffers", None)
            if reset_fn is not None:
                reset_fn(reason="recovery_prompt_probe")
        except Exception:
            logger.debug("agent._reset_pending_buffers raised (ignored)", exc_info=True)

        try:
            handle = self._session.say(prompt_text, allow_interruptions=True)
            wait_for_playout = getattr(handle, "wait_for_playout", None)
            if wait_for_playout is not None:
                try:
                    await wait_for_playout()
                except Exception:
                    logger.debug("recovery prompt wait_for_playout raised", exc_info=True)
        except Exception:
            logger.debug("recovery prompt session.say raised", exc_info=True)
            self._emit_stage(stage="prompt_probe", reason=reason, source=source,
                             dry_run=False, outcome="say_failed",
                             duration_ms=int((self._clock() - stage_start) * 1000))
            return False

        recovered = await self._probe_stt(self._prompt_probe_s)
        self._emit_stage(stage="prompt_probe", reason=reason, source=source,
                         dry_run=False,
                         outcome="recovered" if recovered else "no_activity",
                         duration_ms=int((self._clock() - stage_start) * 1000))
        return recovered

    async def _run_session_close(self, *, reason: str, source: str) -> None:
        stage_start = self._clock()
        if self._mode == "log_only":
            self._emit_stage(stage="session_close", reason=reason, source=source,
                             dry_run=True, outcome="dry_run")
            return
        # Lifecycle guard — if the session is already shutting down /
        # closed, calling aclose again is a no-op at best and may raise.
        if not _session_is_running(self._session):
            self._emit_stage(stage="session_close", reason=reason, source=source,
                             dry_run=False, outcome="session_not_running",
                             duration_ms=int((self._clock() - stage_start) * 1000))
            return
        try:
            await self._session.aclose()
            outcome = "closed"
        except Exception:
            logger.debug("session.aclose raised", exc_info=True)
            outcome = "close_failed"
        self._emit_stage(stage="session_close", reason=reason, source=source,
                         dry_run=False, outcome=outcome,
                         duration_ms=int((self._clock() - stage_start) * 1000))

    # ------------------------------------------------------------------
    # STT activity probing
    # ------------------------------------------------------------------

    async def _probe_stt(self, probe_s: float) -> bool:
        """Wait up to probe_s for a fresh interim/final transcript.

        Why interim/final and NOT last_stt_event_ts: the latter is bumped
        by STTMetrics every 5 s on any audio_duration > 0 row — which
        keeps advancing during a stall (audio flowing, recognizer mute).
        Probing on last_stt_event_ts therefore returns True after a
        soft-reset even when no transcript actually came through, so
        the cascade never escalates to Stage 2 (recovery prompt) and
        the user stays unrecovered. The transcript timestamps only
        advance on real Deepgram interim/final messages, which is the
        behaviour we actually care about.
        """
        if self._agent is None:
            return False
        raw = self._agent._raw
        baseline_interim = float(getattr(raw, "last_interim_ts", 0.0) or 0.0)
        baseline_final = float(getattr(raw, "last_final_ts", 0.0) or 0.0)
        deadline = self._clock() + probe_s
        interval = 0.25
        while self._clock() < deadline:
            try:
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                return False
            current_interim = float(getattr(raw, "last_interim_ts", 0.0) or 0.0)
            current_final = float(getattr(raw, "last_final_ts", 0.0) or 0.0)
            if current_interim > baseline_interim or current_final > baseline_final:
                return True
        return False

    def _stt_event_age_ms(self) -> Optional[int]:
        if self._agent is None:
            return None
        ts = float(getattr(self._agent._raw, "last_stt_event_ts", 0.0) or 0.0)
        if ts <= 0:
            return None
        return int((self._clock() - ts) * 1000)

    def _stt_event_advanced_by_ms_since(self, prior_age_ms: Optional[int]) -> Optional[int]:
        """How much fresher is the STT event timestamp now vs. when we
        captured `prior_age_ms`? Positive means fresher (good)."""
        if prior_age_ms is None:
            return None
        current_age = self._stt_event_age_ms()
        if current_age is None:
            return None
        delta = prior_age_ms - current_age
        return delta

    # ------------------------------------------------------------------
    # Telemetry helpers
    # ------------------------------------------------------------------

    def _record_recovery_event(self, *, source: str) -> None:
        if self._agent is None:
            return
        ledger = getattr(self._agent, "_recovery_events", None)
        if ledger is None:
            return
        try:
            ledger.append(RecoveryEvent(ts=self._clock(), source=source))
        except Exception:
            logger.debug("RecoveryEngine: ledger append failed", exc_info=True)

    def _emit_stage(
        self,
        *,
        stage: str,
        reason: str,
        source: str,
        dry_run: bool,
        outcome: str,
        duration_ms: int = 0,
    ) -> None:
        try:
            self._emit(
                trigger="recovery_stage",
                event_name=None,
                raw=getattr(self._agent, "_raw", None),
                derived=getattr(self._agent, "_derived", None),
                room=self._room_name,
                turn_id=getattr(self._agent, "_turn_id", None),
                extra={
                    "stage": stage,
                    "reason": reason,
                    "source": source,
                    "mode": self._mode,
                    "dry_run": dry_run,
                    "outcome": outcome,
                    "duration_ms": duration_ms,
                },
            )
        except Exception:
            logger.debug("RecoveryEngine: emit_stage failed", exc_info=True)

    def _emit_overall(self, outcome: RecoveryOutcome) -> None:
        try:
            self._emit(
                trigger="recovery",
                event_name=None,
                raw=getattr(self._agent, "_raw", None),
                derived=getattr(self._agent, "_derived", None),
                room=self._room_name,
                turn_id=getattr(self._agent, "_turn_id", None),
                extra={
                    "reason": outcome.reason,
                    "source": outcome.source,
                    "succeeded_at_stage": outcome.succeeded_at_stage,
                    "duration_ms": outcome.duration_ms,
                    "final_status": outcome.final_status,
                    "stages_attempted": list(outcome.stages_attempted),
                    "stt_event_advanced_by_ms": outcome.stt_event_advanced_by_ms,
                    "mode": self._mode,
                    **outcome.extra,
                },
            )
        except Exception:
            logger.debug("RecoveryEngine: emit_overall failed", exc_info=True)

    def _emit_storm(self, *, reason: str, source: str) -> None:
        try:
            self._emit(
                trigger="recovery_storm",
                event_name=None,
                raw=getattr(self._agent, "_raw", None),
                derived=getattr(self._agent, "_derived", None),
                room=self._room_name,
                turn_id=getattr(self._agent, "_turn_id", None),
                extra={
                    "reason": reason,
                    "source": source,
                    "mode": self._mode,
                    "max_per_window": self._max_per_window,
                    "window_s": self._window_s,
                    "recoveries_in_window": len(self._recovery_timestamps),
                    # Backward-compat keys for dashboards reading the old
                    # per-call names. Remove once dashboards migrate.
                    "max_per_call": self._max_per_window,
                    "recoveries_attempted": len(self._recovery_timestamps),
                    "final_status": "aborted",
                },
            )
        except Exception:
            logger.debug("RecoveryEngine: emit_storm failed", exc_info=True)
