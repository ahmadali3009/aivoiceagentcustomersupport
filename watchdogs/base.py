"""
Shared scaffolding for the Phase 3 shadow watchdog system.

Phase 3 introduces three independent watchdog evaluators that detect
distinct STT-failure classes:

  * AudioFlowWatchdog    — audio is reaching Deepgram but transcripts are not
  * STTFreezeWatchdog    — interim stream froze while user is talking
  * VADMismatchWatchdog  — user marked speaking by VAD but no STT output

Each evaluator is a small class with one method, evaluate(...), that
returns either a recovery-reason string or None. The shadow runner
(see shadow_runner.py) calls them on a fixed tick and emits trace
events, but never triggers recovery — the existing _stt_watchdog_loop
in agent.py remains the only safety net during Phase 3.

This file contains the shared protocol, a small dataclass that bundles
the evaluator inputs, the rate-limit mixin (so a sustained failure
does not produce a trace line on every tick), and a factory that
constructs the default trio from env-configured thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol


@dataclass
class WatchdogContext:
    """Single bundle of inputs each evaluator reads.

    Bundled so the runner does not have to thread four positional args
    through every evaluate() call, and so future signal additions stay
    backwards-compatible.
    """
    now: float
    raw: object        # RawSignals from agent.py (kept as object to avoid an import cycle)
    derived: object    # DerivedSignals from agent.py
    state: object      # TurnState enum from agent.py


class Watchdog(Protocol):
    """Phase 3 shadow watchdog interface.

    Implementors must expose a `name` attribute (used in trace events)
    and an `evaluate(ctx)` method that returns a reason string when
    the failure class is detected, or None otherwise.
    """
    name: str

    def evaluate(self, ctx: WatchdogContext) -> Optional[str]: ...


class RateLimitedWatchdog:
    """Mixin that throttles re-emission of the same failure reason.

    Without this, a 30-second stall would produce a trace line on every
    2-second tick. The runner asks `should_fire(now)` before emitting;
    if False, the evaluation result is suppressed for trace purposes
    only (the underlying call is still made so logic stays simple).

    `reset_on_state_change()` is called by the runner when the agent
    transitions back to LISTENING after a USER_SPEAKING / PROCESSING /
    SPEAKING / COOLDOWN cycle, so a *new* failure on a *new* turn is
    still recorded even if the previous fire was within the cooldown.
    """

    def __init__(self, *, cooldown_s: float = 10.0) -> None:
        self._cooldown_s: float = cooldown_s
        self._last_fired_ts: float = 0.0
        # Counter of how many times this watchdog *would have* fired
        # (post-rate-limit). Read by the per-call shadow_summary emitter.
        self.shadow_fire_count: int = 0

    def should_fire(self, now: float) -> bool:
        if self._last_fired_ts == 0.0:
            return True
        return (now - self._last_fired_ts) >= self._cooldown_s

    def mark_fired(self, now: float) -> None:
        self._last_fired_ts = now
        self.shadow_fire_count += 1

    def reset_on_state_change(self) -> None:
        self._last_fired_ts = 0.0


def build_default_watchdogs(
    *,
    hard_timeout_s: float,
    warning_timeout_s: float,
    vad_mismatch_s: float,
    partial_freeze_rate: float,
    cooldown_s: float,
    freeze_sustained_speech_s: float = 2.0,
    freeze_sustained_low_rate_s: float = 2.0,
) -> list:
    """Construct the default trio of evaluators with the given thresholds.

    Imports each evaluator class lazily (inside the function) so the
    package's top-level import graph is flat — a unit test for one
    evaluator never has to load the others.

    The two `freeze_*` params control the STTFreezeWatchdog tightening
    added 2026-05-08: warmup before evaluation and a sustained-low-rate
    requirement before firing. Defaults pinned at 2.0 s each. Overrides
    are wired from agent.py via WATCHDOG_FREEZE_SUSTAINED_*_S env vars
    so production can be tuned without code changes.
    """
    from .audio_flow import AudioFlowWatchdog
    from .stt_freeze import STTFreezeWatchdog
    from .vad_mismatch import VADMismatchWatchdog

    return [
        AudioFlowWatchdog(hard_timeout_s=hard_timeout_s, cooldown_s=cooldown_s),
        STTFreezeWatchdog(
            warning_timeout_s=warning_timeout_s,
            rate_threshold=partial_freeze_rate,
            cooldown_s=cooldown_s,
            sustained_speech_s=freeze_sustained_speech_s,
            sustained_low_rate_s=freeze_sustained_low_rate_s,
        ),
        VADMismatchWatchdog(vad_mismatch_s=vad_mismatch_s, cooldown_s=cooldown_s),
    ]
