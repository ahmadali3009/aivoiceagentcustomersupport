"""
Shadow runner — drives the three Phase 3 watchdogs on a fixed tick and
emits voice_trace events when any of them would have fired. Never
triggers recovery; the existing _stt_watchdog_loop in agent.py owns
that path during Phase 3.

The runner deliberately takes `emit_voice_trace` as a callable
parameter so this module has no import dependency on agent.py. That
makes the whole watchdogs/ package easy to unit-test, easy to replay
against captured RawSignals fixtures, and easy to swap in Phase 4.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Callable, Optional

from .base import WatchdogContext
from .validation import ShadowFireEvent, compile_report

logger = logging.getLogger("voice-agent")


async def shadow_watchdog_loop(
    *,
    agent_ref,                              # VoiceAgent instance
    room_name: Optional[str],
    watchdogs: list,
    emit_voice_trace: Callable[..., None],
    tick_s: float = 2.0,
    # Phase 4 — optional active recovery hookup. When recovery_engine is
    # provided AND a watchdog's name appears in active_watchdog_names,
    # the runner calls recovery_engine.recover(...) after a fire instead
    # of just emitting the trace. Watchdogs not in the active set keep
    # their Phase 3 shadow-only behaviour.
    recovery_engine=None,
    active_watchdog_names: Optional[set] = None,
) -> None:
    """Tick loop for the shadow watchdog system.

    Logic per tick:
      1. Sleep tick_s.
      2. Snapshot now / raw / derived / state from agent_ref.
      3. For each watchdog, call evaluate(); if it returns a reason
         AND the rate-limit allows, emit a `watchdog_shadow` trace.
      4. On every transition out of USER_SPEAKING / SPEAKING /
         PROCESSING / COOLDOWN back into LISTENING, reset each
         watchdog's rate-limit so consecutive failures across separate
         turns are still recorded.
    """
    prev_state_value: Optional[str] = None
    while True:
        try:
            await asyncio.sleep(tick_s)
        except asyncio.CancelledError:
            return
        try:
            if agent_ref is None:
                continue
            if getattr(agent_ref, "_session_closed", False):
                return  # session ended — exit the tick loop entirely
            now = time.monotonic()
            current_state = getattr(agent_ref, "_turn_state", None)
            current_state_value = getattr(current_state, "value", None)

            # Cross-turn rate-limit reset — when we re-enter LISTENING
            # from any non-LISTENING state, give each watchdog a fresh
            # cooldown so a new failure on a new turn is logged.
            if (
                prev_state_value is not None
                and prev_state_value != "LISTENING"
                and current_state_value == "LISTENING"
            ):
                for w in watchdogs:
                    if hasattr(w, "reset_on_state_change"):
                        w.reset_on_state_change()
            prev_state_value = current_state_value

            # If a recovery is already running on the engine, suppress
            # all watchdog evaluation for this tick. Otherwise a watchdog
            # whose trigger condition is exactly what the in-flight
            # recovery is trying to fix would re-fire and stack a second
            # cascade onto the first. The engine has its own concurrency
            # guard inside recover(), so the second cascade would emit a
            # "skipped_concurrent" trace — correct, but noisy. Suppressing
            # here keeps the ledger clean.
            if (
                recovery_engine is not None
                and getattr(recovery_engine, "in_progress", False)
            ):
                continue

            ctx = WatchdogContext(
                now=now,
                raw=agent_ref._raw,
                derived=agent_ref._derived,
                state=current_state,
            )

            for w in watchdogs:
                try:
                    reason = w.evaluate(ctx)
                except Exception:
                    logger.debug(
                        "shadow_watchdog_loop: %s.evaluate raised",
                        getattr(w, "name", "<unknown>"),
                        exc_info=True,
                    )
                    continue
                if reason is None:
                    continue

                # Rate-limit check (RateLimitedWatchdog mixin).
                allow_emit = True
                if hasattr(w, "should_fire"):
                    allow_emit = w.should_fire(now)
                if not allow_emit:
                    continue
                if hasattr(w, "mark_fired"):
                    w.mark_fired(now)

                # Phase 3.5 — append the fire as a structured event on
                # the agent's ledger so the shadow_summary emitter can
                # match it against real recoveries at session end.
                shadow_events = getattr(agent_ref, "_shadow_events", None)
                if shadow_events is not None:
                    try:
                        shadow_events.append(ShadowFireEvent(
                            ts=now,
                            watchdog=w.name,
                            reason=reason,
                            state=current_state_value,
                        ))
                    except Exception:
                        logger.debug(
                            "shadow_watchdog_loop: ledger append failed",
                            exc_info=True,
                        )

                # Phase 4 — decide whether this watchdog drives active
                # recovery on this fire. Active iff (a) we have a recovery
                # engine and (b) the watchdog's name is in the active set.
                # Otherwise stay in Phase 3 shadow behaviour.
                will_actively_recover = (
                    recovery_engine is not None
                    and active_watchdog_names is not None
                    and w.name in active_watchdog_names
                )

                try:
                    emit_voice_trace(
                        trigger="watchdog_shadow",
                        event_name=None,
                        raw=agent_ref._raw,
                        derived=agent_ref._derived,
                        room=room_name,
                        turn_id=getattr(agent_ref, "_turn_id", None),
                        extra={
                            "watchdog": w.name,
                            "trigger_reason": reason,
                            "would_recover": True,
                            "actually_recovered": will_actively_recover,
                            "state": current_state_value,
                        },
                    )
                except Exception:
                    logger.debug(
                        "shadow_watchdog_loop: emit_voice_trace failed",
                        exc_info=True,
                    )

                if will_actively_recover:
                    try:
                        await recovery_engine.recover(reason=reason, source=w.name)
                    except Exception:
                        logger.debug(
                            "shadow_watchdog_loop: recovery_engine.recover raised",
                            exc_info=True,
                        )
        except Exception:
            logger.debug("shadow_watchdog_loop: tick failed", exc_info=True)


def emit_shadow_summary(
    *,
    agent_ref,
    room_name: Optional[str],
    watchdogs: list,
    emit_voice_trace: Callable[..., None],
    match_window_s: float = 30.0,
    min_recall: float = 0.80,
    max_false_positive_rate: float = 0.10,
) -> None:
    """One-shot per-call summary trace, emitted from on_shutdown.

    Phase 3 fields (kept for backwards-compat on existing log queries):
      shadow_fires       — dict[name -> int] of rate-limited fire counts
      actual_recoveries  — total recoveries this call

    Phase 3.5 added fields (under the same trigger="shadow_summary"):
      shadow_summary     — full validation report from compile_report(...)
                           with per-watchdog precision/recall/miss-rate
                           and the watchdog_ready_for_phase4 boolean.
    """
    if agent_ref is None:
        return
    try:
        # Phase 3 backwards-compat counts.
        shadow_fires = {
            getattr(w, "name", f"watchdog_{i}"): int(getattr(w, "shadow_fire_count", 0))
            for i, w in enumerate(watchdogs)
        }
        actual_recoveries = int(getattr(agent_ref, "_actual_recovery_count", 0))

        # Phase 3.5 validation report.
        watchdog_names = [getattr(w, "name", f"watchdog_{i}") for i, w in enumerate(watchdogs)]
        shadow_events = list(getattr(agent_ref, "_shadow_events", []) or [])
        recovery_events = list(getattr(agent_ref, "_recovery_events", []) or [])
        report: dict
        try:
            report = compile_report(
                watchdog_names=watchdog_names,
                shadow_events=shadow_events,
                recovery_events=recovery_events,
                match_window_s=match_window_s,
                min_recall=min_recall,
                max_false_positive_rate=max_false_positive_rate,
            )
        except Exception:
            logger.debug("emit_shadow_summary: compile_report failed", exc_info=True)
            report = {}

        emit_voice_trace(
            trigger="shadow_summary",
            event_name=None,
            raw=agent_ref._raw,
            derived=agent_ref._derived,
            room=room_name,
            turn_id=getattr(agent_ref, "_turn_id", None),
            extra={
                # Phase 3 (unchanged shape)
                "shadow_fires": shadow_fires,
                "actual_recoveries": actual_recoveries,
                # Phase 3.5 (new)
                "shadow_summary": report,
            },
        )
    except Exception:
        logger.debug("emit_shadow_summary: failed", exc_info=True)
