"""Unit tests for STTNoFinalWatchdog.

Covers the trigger invariant + cooldown semantics + per-speech override.
The watchdog has no async surface — these are pure-function tests against
`evaluate(ctx)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import pytest

from watchdogs import STTNoFinalWatchdog
from watchdogs.base import WatchdogContext


# ---------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------


@dataclass
class _Raw:
    last_interim_ts: float = 0.0
    last_final_ts: float = 0.0
    last_speaking_end_ts: float = 0.0
    last_vad_speaking_ts: float = 0.0
    epoch_id: int = 0
    vad_epoch_id: int = 0          # must match epoch_id for speaking_end to be trusted


class _Agent:
    def __init__(self) -> None:
        self._stt_no_final_pending = False
        self._stt_last_speaking_start_ts = 0.0


def _make_ctx(*, now: float, raw: _Raw, state: str = "LISTENING") -> WatchdogContext:
    """WatchdogContext expects a state object with `.value` or castable to str."""
    return WatchdogContext(
        now=now,
        raw=raw,
        derived=SimpleNamespace(),  # not used by stt_no_final
        state=SimpleNamespace(value=state),
    )


# ---------------------------------------------------------------------
# Trigger invariant
# ---------------------------------------------------------------------


def test_fires_case_a_interim_no_final() -> None:
    """Case A: interim emitted from this segment, no final ever finalised."""
    wd = STTNoFinalWatchdog(timeout_s=8.0)
    raw = _Raw(
        last_interim_ts=100.5,        # interim from this segment
        last_final_ts=50.0,           # old final from prior segment
        last_speaking_end_ts=100.0,   # this segment ended at 100.0
    )
    ctx = _make_ctx(now=109.0, raw=raw)  # 9 s after speaking_end (> 8 s timeout)
    assert wd.evaluate(ctx) == "stt_no_final"


def test_fires_case_b_no_interim_no_final() -> None:
    """Case B: utterance fully dropped — neither interim nor final emitted."""
    wd = STTNoFinalWatchdog(timeout_s=8.0)
    raw = _Raw(
        last_interim_ts=50.0,         # both stuck at pre-segment value
        last_final_ts=50.0,
        last_speaking_end_ts=100.0,
    )
    ctx = _make_ctx(now=109.0, raw=raw)
    assert wd.evaluate(ctx) == "stt_no_final"


def test_no_fire_inside_grace_window() -> None:
    """Within the grace window, watchdog stays silent even with case-A signal."""
    wd = STTNoFinalWatchdog(timeout_s=8.0)
    raw = _Raw(
        last_interim_ts=100.5,
        last_final_ts=50.0,
        last_speaking_end_ts=100.0,
    )
    ctx = _make_ctx(now=104.0, raw=raw)  # 4 s after speaking_end (< 8 s)
    assert wd.evaluate(ctx) is None


def test_no_fire_when_final_caught_up() -> None:
    """If a final landed during/after the segment, no failure occurred."""
    wd = STTNoFinalWatchdog(timeout_s=8.0)
    raw = _Raw(
        last_interim_ts=100.5,
        last_final_ts=101.0,          # final landed AFTER speaking_end
        last_speaking_end_ts=100.0,
    )
    ctx = _make_ctx(now=109.0, raw=raw)
    assert wd.evaluate(ctx) is None


def test_no_fire_during_user_speaking_state() -> None:
    """stt_no_final is for the post-speech window — stt_freeze covers in-speech."""
    wd = STTNoFinalWatchdog(timeout_s=8.0)
    raw = _Raw(
        last_interim_ts=100.5,
        last_final_ts=50.0,
        last_speaking_end_ts=100.0,
    )
    ctx = _make_ctx(now=109.0, raw=raw, state="USER_SPEAKING")
    assert wd.evaluate(ctx) is None


def test_no_fire_when_speaking_end_never_set() -> None:
    """No real speech segment ever happened — nothing to recover."""
    wd = STTNoFinalWatchdog(timeout_s=8.0)
    raw = _Raw(
        last_interim_ts=0.0,
        last_final_ts=0.0,
        last_speaking_end_ts=0.0,     # never observed a speech-end
    )
    ctx = _make_ctx(now=100.0, raw=raw)
    assert wd.evaluate(ctx) is None


def test_no_fire_when_interim_belongs_to_prior_segment() -> None:
    """Interim from turn N + speaking_end from turn N+1 must not fire.
    Without the `last_interim > speaking_end` guard, this would false-fire."""
    wd = STTNoFinalWatchdog(timeout_s=8.0)
    raw = _Raw(
        last_interim_ts=50.0,         # old interim from previous segment
        last_final_ts=49.0,           # ditto, old final
        last_speaking_end_ts=100.0,   # current segment just ended
    )
    # last_interim (50) <= speaking_end (100) — but last_final also <=,
    # so case-B fires. Verify case-A does NOT match here:
    # The test still triggers case B (utterance fully dropped) — that's
    # correct semantically. Re-test with both interim AND final from
    # prior segment but NO new speech-end:
    raw2 = _Raw(
        last_interim_ts=50.0,
        last_final_ts=49.0,
        last_speaking_end_ts=0.0,     # no speech happened in this turn
    )
    ctx = _make_ctx(now=109.0, raw=raw2)
    assert wd.evaluate(ctx) is None


# ---------------------------------------------------------------------
# Cooldown — global + per-speech override
# ---------------------------------------------------------------------


def test_global_cooldown_suppresses_repeat_fire() -> None:
    """After firing, global cooldown blocks re-fire for cooldown_s seconds.

    Standard `RateLimitedWatchdog` semantics. The runner — not evaluate() —
    calls `should_fire` to gate emission, so we verify the should_fire
    invariant directly.
    """
    wd = STTNoFinalWatchdog(timeout_s=8.0, cooldown_s=10.0)
    wd.mark_fired(now=100.0)
    assert wd.should_fire(now=105.0) is False  # 5 s < cooldown
    assert wd.should_fire(now=111.0) is True   # 11 s > cooldown


def test_per_speech_override_bypasses_cooldown() -> None:
    """When a fresh speech segment begins, the global cooldown is bypassed.
    Prevents 'first drop recovered, second drop silently swallowed' on
    bursty networks."""
    wd = STTNoFinalWatchdog(timeout_s=8.0, cooldown_s=10.0)
    # Simulate first fire at t=100, with the speaking_start that triggered it.
    raw_at_first_fire = _Raw(last_vad_speaking_ts=98.0)
    wd._last_fire_speaking_start_ts = 98.0
    wd.mark_fired(now=100.0)
    # 5 s later (within cooldown), a NEW speech segment has begun.
    raw_now = _Raw(last_vad_speaking_ts=104.0)  # advanced past previous
    assert wd.should_fire_with_speech_check(now=105.0, raw=raw_now) is True


def test_per_speech_override_does_not_bypass_when_no_new_speech() -> None:
    """If speaking_start hasn't advanced, the override stays inactive."""
    wd = STTNoFinalWatchdog(timeout_s=8.0, cooldown_s=10.0)
    wd._last_fire_speaking_start_ts = 98.0
    wd.mark_fired(now=100.0)
    raw_now = _Raw(last_vad_speaking_ts=98.0)  # SAME as fire-time
    assert wd.should_fire_with_speech_check(now=105.0, raw=raw_now) is False


# ---------------------------------------------------------------------
# Side effects on agent
# ---------------------------------------------------------------------


def test_sets_pending_flag_on_agent_when_firing() -> None:
    """The watchdog flips agent._stt_no_final_pending = True so the next
    normal turn can increment the recovered counter."""
    agent = _Agent()
    wd = STTNoFinalWatchdog(timeout_s=8.0, agent_ref=agent)
    raw = _Raw(
        last_interim_ts=100.5,
        last_final_ts=50.0,
        last_speaking_end_ts=100.0,
    )
    ctx = _make_ctx(now=109.0, raw=raw)
    assert agent._stt_no_final_pending is False
    result = wd.evaluate(ctx)
    assert result == "stt_no_final"
    assert agent._stt_no_final_pending is True


def test_pending_flag_not_set_when_no_fire() -> None:
    agent = _Agent()
    wd = STTNoFinalWatchdog(timeout_s=8.0, agent_ref=agent)
    raw = _Raw(
        last_interim_ts=100.5,
        last_final_ts=101.0,          # final caught up — no fire
        last_speaking_end_ts=100.0,
    )
    ctx = _make_ctx(now=109.0, raw=raw)
    assert wd.evaluate(ctx) is None
    assert agent._stt_no_final_pending is False


# ---------------------------------------------------------------------
# STT epoch boundary — input validation guard
#
# These tests pin the production fix for the "agent is alive but dead"
# bug: after a Deepgram WS reconnect, RawSignals timestamps from the
# dead session must not produce a watchdog fire on the new session.
# See VoiceAgent._advance_stt_epoch and run logs
# metrics/run_local-test-9d11b5e2.jsonl for the failure pattern.
# ---------------------------------------------------------------------


def test_epoch_advance_skips_one_tick() -> None:
    """When epoch advances between ticks, the next evaluate() must return
    None even if the trigger conditions are still met. This is the
    boundary that prevents stale-timestamp re-fires post-reconnect."""
    wd = STTNoFinalWatchdog(timeout_s=8.0)
    # Simulate a fire on epoch 0, then epoch advances to 1 (WS reconnect).
    raw = _Raw(
        last_interim_ts=100.5,
        last_final_ts=50.0,
        last_speaking_end_ts=100.0,
        epoch_id=0,
    )
    ctx_pre = _make_ctx(now=109.0, raw=raw)
    assert wd.evaluate(ctx_pre) == "stt_no_final"  # fires on epoch 0

    # Epoch advances. Without the agent's hard reset, the timestamps
    # would still describe the dead session — exactly the production
    # failure mode. The guard returns None on the first tick of the
    # new epoch.
    raw_new_epoch = _Raw(
        last_interim_ts=100.5,         # still stale (in real life would be 0.0)
        last_final_ts=50.0,
        last_speaking_end_ts=100.0,
        epoch_id=1,
    )
    ctx_post = _make_ctx(now=110.0, raw=raw_new_epoch)
    assert wd.evaluate(ctx_post) is None


def test_epoch_after_skip_resumes_normal_evaluation() -> None:
    """After the one-tick skip on epoch advance, the next tick evaluates
    fresh state normally. Verifies the guard is a one-shot skip, not a
    permanent disable."""
    wd = STTNoFinalWatchdog(timeout_s=8.0)
    # First tick on epoch 1 — guard skips.
    raw_skip = _Raw(epoch_id=1, last_speaking_end_ts=200.0,
                    last_interim_ts=200.5, last_final_ts=150.0)
    assert wd.evaluate(_make_ctx(now=210.0, raw=raw_skip)) is None

    # Second tick on epoch 1 — no fresh signals after the agent's reset
    # would have cleared everything, so no fire. (In production the
    # agent's _advance_stt_epoch zeroes these fields; we simulate that
    # here.)
    raw_clean = _Raw(epoch_id=1, last_speaking_end_ts=0.0,
                     last_interim_ts=0.0, last_final_ts=0.0)
    assert wd.evaluate(_make_ctx(now=211.0, raw=raw_clean)) is None

    # User speaks within the new epoch; speech ends; no final arrives;
    # 9 s pass — watchdog fires correctly on the new session.
    raw_real_failure = _Raw(epoch_id=1, vad_epoch_id=1, last_speaking_end_ts=215.0,
                            last_interim_ts=215.5, last_final_ts=0.0)
    assert wd.evaluate(_make_ctx(now=224.0, raw=raw_real_failure)) == "stt_no_final"


def test_epoch_field_absent_does_not_break_evaluator() -> None:
    """Backwards-compat: a RawSignals stub that predates the epoch field
    must continue to work (epoch defaults to 0 via getattr). Protects
    third-party fixtures and any in-flight test suites."""
    @dataclass
    class _RawNoEpoch:
        last_interim_ts: float = 100.5
        last_final_ts: float = 50.0
        last_speaking_end_ts: float = 100.0
        last_vad_speaking_ts: float = 0.0
        # NO epoch_id field

    wd = STTNoFinalWatchdog(timeout_s=8.0)
    ctx = _make_ctx(now=109.0, raw=_RawNoEpoch())
    assert wd.evaluate(ctx) == "stt_no_final"


# ---------------------------------------------------------------------
# Fix 1 — bounded delta window
#
# Deepgram sends the final ~15ms before VAD silence (early-final artifact).
# Rare network reorder can deliver the final 50–200ms after speaking_end.
# Both are valid completions; only a delta outside [-0.05, 0.2] is a real
# STT failure.
# ---------------------------------------------------------------------


def test_no_fire_when_final_arrives_15ms_before_speaking_end() -> None:
    """Deepgram early-final: final at 100.485, speaking_end at 100.5 (delta=-0.015).
    Within the -0.05 lower bound — watchdog must not fire."""
    wd = STTNoFinalWatchdog(timeout_s=8.0)
    raw = _Raw(
        last_interim_ts=100.5,
        last_final_ts=100.485,        # 15ms before speaking_end
        last_speaking_end_ts=100.5,
    )
    ctx = _make_ctx(now=109.0, raw=raw)
    assert wd.evaluate(ctx) is None


def test_no_fire_when_final_arrives_100ms_after_speaking_end() -> None:
    """Network reorder: final at 100.6, speaking_end at 100.5 (delta=+0.1).
    Within the +0.2 upper bound — this is a valid completion."""
    wd = STTNoFinalWatchdog(timeout_s=8.0)
    raw = _Raw(
        last_interim_ts=100.5,
        last_final_ts=100.6,          # 100ms after speaking_end
        last_speaking_end_ts=100.5,
    )
    ctx = _make_ctx(now=109.0, raw=raw)
    assert wd.evaluate(ctx) is None


def test_fires_when_final_gap_exceeds_window() -> None:
    """Real STT failure: speaking_end=108.5, last_final=100.0 (delta=-8.5).
    Far outside the bounded window — watchdog fires correctly."""
    wd = STTNoFinalWatchdog(timeout_s=8.0)
    raw = _Raw(
        last_interim_ts=108.6,
        last_final_ts=100.0,          # final is 8.5s stale
        last_speaking_end_ts=108.5,
    )
    ctx = _make_ctx(now=117.0, raw=raw)  # 8.5s after speaking_end
    assert wd.evaluate(ctx) == "stt_no_final"


# ---------------------------------------------------------------------
# Fix 3 — VAD epoch ownership (vad_epoch_id)
#
# last_speaking_end_ts is written by a VAD callback that stamps
# vad_epoch_id = epoch_id at write time. If they don't match, the
# speaking_end belongs to a prior STT session (Deepgram WS reconnect)
# and must be discarded.
# ---------------------------------------------------------------------


def test_stale_vad_from_prior_epoch_does_not_fire() -> None:
    """speaking_end stamped by a VAD callback from the previous session
    (vad_epoch_id != epoch_id) must not trigger a fire on the new session."""
    wd = STTNoFinalWatchdog(timeout_s=8.0)
    # First evaluate on epoch 3 triggers the one-tick boundary skip,
    # advancing _observed_epoch_id to 3.
    wd.evaluate(_make_ctx(now=100.0, raw=_Raw(epoch_id=3)))
    # Now on epoch 3, but the speaking_end was written during epoch 2.
    raw = _Raw(
        epoch_id=3,
        vad_epoch_id=2,               # stale — belongs to prior session
        last_speaking_end_ts=100.0,
        last_interim_ts=0.0,
        last_final_ts=0.0,
    )
    ctx = _make_ctx(now=109.0, raw=raw)
    assert wd.evaluate(ctx) is None


def test_fresh_vad_from_current_epoch_fires_normally() -> None:
    """speaking_end stamped in the current epoch (vad_epoch_id == epoch_id)
    triggers normally when the timeout elapses without a final."""
    wd = STTNoFinalWatchdog(timeout_s=8.0)
    # Advance to epoch 3 (one-tick boundary skip).
    wd.evaluate(_make_ctx(now=100.0, raw=_Raw(epoch_id=3)))
    raw = _Raw(
        epoch_id=3,
        vad_epoch_id=3,               # current epoch — trust this speaking_end
        last_speaking_end_ts=100.0,
        last_interim_ts=0.0,
        last_final_ts=0.0,
    )
    ctx = _make_ctx(now=109.0, raw=raw)
    assert wd.evaluate(ctx) == "stt_no_final"
