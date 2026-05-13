"""Unit tests for RecoveryEngine cascade behaviour.

Each test stubs the session, agent, and soft-reset callable so we can
drive a specific branch of the cascade deterministically. The
RecoveryEngine itself never imports agent.py because we always pass
in a `soft_reset_callable`.

Tests use plain `asyncio.run(...)` to avoid adding pytest-asyncio as a
new test dependency.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from watchdogs import RecoveryEngine


# ---------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------


@dataclass
class _Raw:
    last_stt_event_ts: float = 0.0
    # Fields read by _run_soft_reset_with_resume_guard (added 2026-05-12
    # for the resume-guard skip-path tests) and by the agent-quiet gate
    # at the top of `_recover_prompt_first`.
    last_interim_ts: float = 0.0
    last_final_ts: float = 0.0
    epoch_id: int = 0
    last_agent_speaking_ts: float = 0.0
    last_agent_quiet_ts: float = 0.0


class _Agent:
    def __init__(self) -> None:
        self._raw = _Raw()
        self._derived = SimpleNamespace()
        self._turn_id = 1
        self._recovery_events: list = []
        self._last_user_text = ""
        # Read by _run_soft_reset_with_resume_guard. Defaults to 0.0 — the
        # tests set it explicitly to drive each skip path.
        self._stt_last_speaking_start_ts: float = 0.0


class _SayHandle:
    async def wait_for_playout(self) -> None:
        return None


class _Session:
    def __init__(self) -> None:
        self.aclose_called = False
        self.say_called_with: list = []

    def say(self, text: str, allow_interruptions: bool = True) -> _SayHandle:
        self.say_called_with.append(text)
        return _SayHandle()

    async def aclose(self) -> None:
        self.aclose_called = True


class _Trace:
    def __init__(self) -> None:
        self.events: list[dict] = []

    def __call__(self, **kwargs: Any) -> None:
        self.events.append(kwargs)


def _make_engine(
    *,
    mode: str,
    soft_reset_returns: bool = False,
    advances_stt_after_soft: bool = False,
    advances_stt_after_prompt: bool = False,
    max_per_call: int = 3,
    max_per_window: int | None = None,
    window_s: float = 60.0,
    clock_override: Any = None,
) -> tuple[RecoveryEngine, _Session, _Agent, _Trace]:
    """Construct an engine with a fake clock that advances 0.1s per
    monotonic() call. Side effects on the agent's last_stt_event_ts
    simulate what real STT recovery would do.
    """
    agent = _Agent()
    session = _Session()
    tracer = _Trace()

    state = {"t": 1000.0}

    def clock() -> float:
        state["t"] += 0.1
        return state["t"]
    if clock_override is not None:
        clock = clock_override

    async def _bump_stt_soon() -> None:
        # Real STT recovery surfaces a fresh event AFTER the recovery
        # action returns and the WS reconnects. Schedule the bump to
        # happen during the probe loop, not before it captures baseline.
        #
        # IMPORTANT: `_probe_stt` watches `last_interim_ts` and
        # `last_final_ts` (NOT `last_stt_event_ts` — see docstring at
        # watchdogs/recovery.py:768-779). Bump those fields too so the
        # probe correctly detects "STT activity resumed" in tests.
        # Without this, the probe times out → cascade escalates →
        # test assertions about successful recovery fail.
        await asyncio.sleep(0.05)
        agent._raw.last_stt_event_ts = state["t"] + 100.0
        agent._raw.last_interim_ts = state["t"] + 100.0
        agent._raw.last_final_ts = state["t"] + 100.0

    async def fake_soft_reset(_session, _kwargs):
        if advances_stt_after_soft:
            asyncio.create_task(_bump_stt_soon())
        return soft_reset_returns

    real_say = session.say

    def _say_with_advance(text: str, allow_interruptions: bool = True):
        if advances_stt_after_prompt:
            asyncio.create_task(_bump_stt_soon())
        return real_say(text, allow_interruptions)

    session.say = _say_with_advance  # type: ignore

    engine_kwargs: dict[str, Any] = dict(
        session=session,
        agent_ref=agent,
        deepgram_kwargs={},
        emit_voice_trace=tracer,
        room_name="test_room",
        soft_reset_probe_s=0.5,
        prompt_probe_s=0.5,
        mode=mode,
        soft_reset_callable=fake_soft_reset,
        clock=clock,
        window_s=window_s,
    )
    # Prefer the new sliding-window param when explicitly given; fall back
    # to the legacy max_per_call alias for backward-compat coverage.
    if max_per_window is not None:
        engine_kwargs["max_per_window"] = max_per_window
    else:
        engine_kwargs["max_per_call"] = max_per_call
    engine = RecoveryEngine(**engine_kwargs)
    return engine, session, agent, tracer


def _run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------


def test_shadow_mode_is_no_op() -> None:
    engine, session, agent, tracer = _make_engine(mode="shadow")
    outcome = _run(engine.recover(reason="x", source="audio_flow"))
    assert outcome.final_status == "skipped"
    assert outcome.stages_attempted == tuple()
    assert tracer.events == []
    assert session.aclose_called is False
    assert len(agent._recovery_events) == 0


def test_log_only_emits_dry_run_traces_no_side_effects() -> None:
    engine, session, agent, tracer = _make_engine(mode="log_only")
    outcome = _run(engine.recover(reason="x", source="audio_flow"))
    # log_only never claims success — cascade runs all stages but each
    # is dry-run. In log_only there's no Stage 3 (only "active" runs it).
    assert outcome.final_status == "escalated"
    assert "soft_reset" in outcome.stages_attempted
    assert "prompt_probe" in outcome.stages_attempted
    assert session.aclose_called is False
    # The session.say should NOT have been called in log_only
    assert session.say_called_with == []
    stage_events = [e for e in tracer.events if e.get("trigger") == "recovery_stage"]
    assert len(stage_events) >= 2
    for ev in stage_events:
        assert ev["extra"]["dry_run"] is True


def test_soft_mode_skips_stage_3() -> None:
    engine, session, agent, tracer = _make_engine(
        mode="soft", soft_reset_returns=False,
    )
    outcome = _run(engine.recover(reason="x", source="audio_flow"))
    assert outcome.final_status == "escalated"
    assert "session_close" not in outcome.stages_attempted
    assert session.aclose_called is False


def test_active_mode_runs_all_three_stages_when_nothing_recovers() -> None:
    engine, session, agent, tracer = _make_engine(
        mode="active", soft_reset_returns=False,
    )
    outcome = _run(engine.recover(reason="x", source="audio_flow"))
    assert outcome.final_status == "escalated"
    assert outcome.succeeded_at_stage == "session_close"
    assert outcome.stages_attempted == ("soft_reset", "prompt_probe", "session_close")
    assert session.aclose_called is True


def test_soft_reset_succeeds_short_circuits_cascade() -> None:
    engine, session, agent, tracer = _make_engine(
        mode="active",
        soft_reset_returns=True,
        advances_stt_after_soft=True,
    )
    outcome = _run(engine.recover(reason="x", source="audio_flow"))
    assert outcome.final_status == "recovered"
    assert outcome.succeeded_at_stage == "soft_reset"
    assert outcome.stages_attempted == ("soft_reset",)
    assert session.aclose_called is False
    assert session.say_called_with == []


def test_prompt_probe_recovers_after_soft_reset_failed() -> None:
    engine, session, agent, tracer = _make_engine(
        mode="active",
        soft_reset_returns=False,
        advances_stt_after_prompt=True,
    )
    outcome = _run(engine.recover(reason="x", source="audio_flow"))
    assert outcome.final_status == "recovered"
    assert outcome.succeeded_at_stage == "prompt_probe"
    assert outcome.stages_attempted == ("soft_reset", "prompt_probe")
    assert session.aclose_called is False
    assert len(session.say_called_with) == 1


def test_storm_guard_aborts_when_window_full() -> None:
    """Sliding-window cap: with max_per_window=2 and successive recoveries
    inside the default 60 s window, the 3rd recovery is rejected with a
    storm event. Backward compatibility: passing the legacy `max_per_call`
    kwarg routes through the same alias path.

    The cascade may escalate within each `recover()` call (the fixture's
    fake STT bump touches `last_stt_event_ts`, not the `last_interim_ts`
    that `_probe_stt` watches), so we assert on the storm-guard accept/
    reject decision (`!= "aborted"` for allowed, `== "aborted"` for
    rejected) rather than on cascade outcome."""
    engine, session, agent, tracer = _make_engine(
        mode="active", soft_reset_returns=True, advances_stt_after_soft=True,
        max_per_call=2,
    )
    for _ in range(2):
        out = _run(engine.recover(reason="x", source="audio_flow"))
        assert out.final_status != "aborted"
    out = _run(engine.recover(reason="x", source="audio_flow"))
    assert out.final_status == "aborted"
    assert out.extra.get("reason_aborted") == "storm_guard"
    storm_events = [e for e in tracer.events if e.get("trigger") == "recovery_storm"]
    assert len(storm_events) == 1
    # Storm telemetry carries both new and backward-compat keys.
    storm_extra = storm_events[0]["extra"]
    assert storm_extra["max_per_window"] == 2
    assert storm_extra["max_per_call"] == 2  # backward-compat alias
    assert storm_extra["window_s"] == 60.0


def test_storm_guard_resets_after_window_expires() -> None:
    """Sliding-window: 2 recoveries within the window count toward the
    cap, but once they fall out (clock jumps past window_s) a fresh
    recovery is allowed again.

    This is the long-call coverage that the prior per-call hard cap
    silently lost — a 5-min call with 4 well-spaced stalls should see
    each one recovered, not the first 3 only.

    Clock pattern: auto-advance 0.1 s per read (so _probe_stt's deadline
    loop can complete) plus a `jump_offset` we add between recoveries to
    simulate the gap between stalls without running a real timer.
    """
    base = [1000.0]
    jump_offset = [0.0]

    def jumpable_clock() -> float:
        base[0] += 0.1
        return base[0] + jump_offset[0]

    engine, session, agent, tracer = _make_engine(
        mode="active", soft_reset_returns=False,
        max_per_window=2, window_s=10.0, clock_override=jumpable_clock,
    )

    # Two recoveries within the window — both allowed (each escalates
    # since soft_reset returns False, but the storm-guard accept/reject
    # decision is what we're testing here, not the cascade outcome).
    out1 = _run(engine.recover(reason="x", source="audio_flow"))
    assert out1.final_status != "aborted"
    out2 = _run(engine.recover(reason="x", source="audio_flow"))
    assert out2.final_status != "aborted"

    # 3rd recovery still inside the 10 s window — storm aborts it.
    out3 = _run(engine.recover(reason="x", source="audio_flow"))
    assert out3.final_status == "aborted"
    assert out3.extra.get("reason_aborted") == "storm_guard"

    # Jump past window_s — prior timestamps fall out, fresh recovery is
    # allowed again. Offset of +30 s easily covers the 10 s window.
    jump_offset[0] = 30.0
    out4 = _run(engine.recover(reason="x", source="audio_flow"))
    assert out4.final_status != "aborted", (
        "after window expires, sliding-window cap should reset and allow recovery"
    )


def test_recovery_event_appended_to_agent_ledger() -> None:
    engine, session, agent, tracer = _make_engine(
        mode="active", soft_reset_returns=True, advances_stt_after_soft=True,
    )
    assert len(agent._recovery_events) == 0
    _run(engine.recover(reason="x", source="audio_flow"))
    assert len(agent._recovery_events) == 1
    assert agent._recovery_events[0].source == "audio_flow"


def test_overall_trace_event_contains_outcome_fields() -> None:
    engine, session, agent, tracer = _make_engine(
        mode="active", soft_reset_returns=True, advances_stt_after_soft=True,
    )
    _run(engine.recover(reason="audio_flowing_no_transcripts", source="audio_flow"))
    overall = [e for e in tracer.events if e.get("trigger") == "recovery"]
    assert len(overall) == 1
    extra = overall[0]["extra"]
    assert extra["reason"] == "audio_flowing_no_transcripts"
    assert extra["source"] == "audio_flow"
    assert extra["final_status"] == "recovered"
    assert extra["succeeded_at_stage"] == "soft_reset"
    assert extra["mode"] == "active"


# ---------------------------------------------------------------------
# Tier-3 follow-up — prompt-first cascade for stt_no_final
# ---------------------------------------------------------------------


def test_prompt_first_cascade_runs_prompt_before_soft_reset() -> None:
    """For reason='stt_no_final', the prompt must play synchronously BEFORE
    soft_reset is scheduled. Without this ordering the caller waits 6-8 s
    of silence (soft_reset probe) before hearing any acknowledgement.

    The recover() and the background-task wait must run in the same event
    loop, otherwise the asyncio task scheduled via create_task is orphaned
    when _run() tears down its loop.
    """
    call_order: list = []

    engine, session, agent, tracer = _make_engine(
        mode="active",
        soft_reset_returns=True,
        advances_stt_after_soft=True,
    )

    real_say = session.say
    real_soft_reset = engine._soft_reset_callable

    def _say_recording(text: str, allow_interruptions: bool = True):
        call_order.append("prompt")
        return real_say(text, allow_interruptions)

    async def _soft_reset_recording(_session, _kwargs):
        call_order.append("soft_reset")
        return await real_soft_reset(_session, _kwargs)

    session.say = _say_recording  # type: ignore
    engine._soft_reset_callable = _soft_reset_recording

    async def _scenario():
        await engine.recover(reason="stt_no_final", source="stt_no_final")
        # Give the background task time to clear its 0.3 s grace sleep
        # and call soft_reset_callable. Same event loop as recover().
        import asyncio as _asyncio
        await _asyncio.sleep(0.6)

    _run(_scenario())

    # Prompt must be called before soft_reset.
    assert "prompt" in call_order, "prompt was never played"
    assert "soft_reset" in call_order, (
        "background soft_reset never ran (or skip-if-user-resumed fired "
        "incorrectly with no resumption)"
    )
    assert call_order.index("prompt") < call_order.index("soft_reset")


def test_prompt_first_cascade_uses_prompt_first_marker() -> None:
    """Outcome.extra.cascade should be 'prompt_first' on stt_no_final fires."""
    engine, session, agent, tracer = _make_engine(
        mode="active",
        soft_reset_returns=True,
        advances_stt_after_soft=True,
    )
    out = _run(engine.recover(reason="stt_no_final", source="stt_no_final"))
    assert out.extra.get("cascade") == "prompt_first"


def test_prompt_first_skip_soft_reset_when_user_resumes() -> None:
    """If the caller resumes speaking during the prompt, the background
    soft_reset must skip the WS reset to avoid interrupting fresh audio.

    Requires `advances_stt_after_prompt=True` so the prompt_probe stage
    detects STT activity and returns True — only then does the cascade
    schedule the background soft_reset (the path that runs the resume
    guard). Without that flag, prompt_probe times out, the cascade falls
    through to the synchronous hard_reset branch, and the guard is
    bypassed entirely.
    """
    soft_reset_calls: list = []

    engine, session, agent, tracer = _make_engine(
        mode="active",
        soft_reset_returns=True,
        advances_stt_after_soft=False,
        advances_stt_after_prompt=True,
    )

    async def _soft_reset_recording(_session, _kwargs):
        soft_reset_calls.append("called")
        return True

    engine._soft_reset_callable = _soft_reset_recording

    real_say = session.say
    def _say_then_resume(text: str, allow_interruptions: bool = True):
        # Simulate VAD detecting the caller resuming during the prompt.
        # The watchdog reads `_stt_last_speaking_start_ts` against
        # `recovery_started_at` (captured AFTER prompt_probe finishes),
        # so push the start ts well into the future to ensure it wins.
        import time as _time
        agent._stt_last_speaking_start_ts = _time.monotonic() + 1000.0
        return real_say(text, allow_interruptions)
    session.say = _say_then_resume  # type: ignore

    async def _scenario():
        await engine.recover(reason="stt_no_final", source="stt_no_final")
        # Wait past the 0.3 s grace + a margin, in the SAME event loop.
        import asyncio as _asyncio
        await _asyncio.sleep(0.6)

    _run(_scenario())

    assert soft_reset_calls == [], (
        "soft_reset ran despite caller resuming speech — "
        "skip-if-user-resumed guard failed"
    )


def test_other_reasons_keep_soft_first_cascade() -> None:
    """The prompt-first reorder must be scoped to stt_no_final only.
    Other reasons keep the existing soft-first cascade for backward compat.
    We assert only on the ORDER (soft_reset called first), not on the
    cascade short-circuiting — the fixture's _bump_stt_soon writes to
    last_stt_event_ts but _probe_stt watches last_interim_ts, so soft_ok
    returns False and the cascade falls through to prompt_probe. That's a
    pre-existing fixture limitation; what this test covers is that the
    REORDER is not happening."""
    call_order: list = []

    engine, session, agent, tracer = _make_engine(
        mode="active",
        soft_reset_returns=True,
        advances_stt_after_soft=True,
    )

    real_say = session.say
    real_soft_reset = engine._soft_reset_callable

    def _say_recording(text: str, allow_interruptions: bool = True):
        call_order.append("prompt")
        return real_say(text, allow_interruptions)

    async def _soft_reset_recording(_session, _kwargs):
        call_order.append("soft_reset")
        return await real_soft_reset(_session, _kwargs)

    session.say = _say_recording  # type: ignore
    engine._soft_reset_callable = _soft_reset_recording

    _run(engine.recover(reason="stt_partial_freeze", source="stt_freeze"))

    # Soft reset MUST be called first. If prompt-first reorder leaked into
    # this reason, prompt would appear first — that's the regression we
    # guard against.
    assert "soft_reset" in call_order, "soft_reset never ran"
    assert call_order[0] == "soft_reset", (
        f"prompt-first reorder leaked into non-stt_no_final reason: {call_order}"
    )


# ---------------------------------------------------------------------
# _run_soft_reset_with_resume_guard decision-matrix tests (2026-05-12)
#
# These exercise the guard in isolation by calling it directly. The
# guard's job: if the caller has resumed speaking after the recovery
# anchor (or if a concurrent code path already advanced the STT epoch),
# SKIP the background soft_reset that would otherwise kill the
# in-flight interim.
#
# Skip paths covered:
#   1) skipped_user_resumed_stt   — interim arrived AFTER anchor (observed 'Okay' case)
#   2) skipped_user_resumed_vad   — VAD edge AFTER anchor, no interim
#   3) skipped_user_resumed_both  — both signals concur
#   4) skipped_epoch_advanced     — epoch_id changed during sleep
#   5) mid-sleep interim zeroing  — pre/post max preserves evidence
#   6) proceed path               — silent user → _run_soft_reset is called
# ---------------------------------------------------------------------


def _make_guard_engine() -> tuple[RecoveryEngine, _Session, _Agent, _Trace, list[bool]]:
    """Build an engine and instrument `_run_soft_reset` to record calls
    so each test can assert whether the reset actually fired.
    """
    engine, session, agent, tracer = _make_engine(mode="soft")
    soft_reset_called: list[bool] = []
    original_run_soft_reset = engine._run_soft_reset

    async def _recording_run_soft_reset(*, reason: str, source: str) -> bool:
        soft_reset_called.append(True)
        return await original_run_soft_reset(reason=reason, source=source)

    engine._run_soft_reset = _recording_run_soft_reset  # type: ignore[assignment]
    return engine, session, agent, tracer, soft_reset_called


def _find_outcome(tracer: _Trace) -> str | None:
    """Extract the outcome string from the most recent recovery_stage event."""
    stage_events = [e for e in tracer.events if e.get("trigger") == "recovery_stage"]
    if not stage_events:
        return None
    extra = stage_events[-1].get("extra") or {}
    return extra.get("outcome")


def test_guard_skips_when_interim_arrives_after_anchor() -> None:
    """STT-arrival skip — the observed 'Okay' case from 2026-05-12.

    User's VAD onset is BEFORE the recovery anchor (could be from a prior
    utterance), but Deepgram has emitted a fresh interim AFTER the anchor.
    That interim is the user mid-reply — killing the WS would orphan its
    final.
    """
    engine, _session, agent, tracer, soft_reset_called = _make_guard_engine()

    agent._stt_last_speaking_start_ts = 50.0   # BEFORE anchor
    agent._raw.last_interim_ts = 150.0          # AFTER anchor
    agent._raw.epoch_id = 1                     # same pre/post

    _run(engine._run_soft_reset_with_resume_guard(
        reason="stt_no_final",
        source="stt_no_final",
        recovery_started_at=100.0,
    ))

    assert soft_reset_called == [], "guard should have SKIPPED; reset was called"
    assert _find_outcome(tracer) == "skipped_user_resumed_stt"


def test_guard_skips_when_vad_onset_after_anchor() -> None:
    """VAD-only skip — user started speaking after the prompt; STT hasn't
    produced text yet (e.g., they just opened their mouth).
    """
    engine, _session, agent, tracer, soft_reset_called = _make_guard_engine()

    agent._stt_last_speaking_start_ts = 150.0  # AFTER anchor
    agent._raw.last_interim_ts = 0.0            # never produced an interim
    agent._raw.epoch_id = 1                     # same pre/post

    _run(engine._run_soft_reset_with_resume_guard(
        reason="stt_no_final",
        source="stt_no_final",
        recovery_started_at=100.0,
    ))

    assert soft_reset_called == [], "guard should have SKIPPED; reset was called"
    assert _find_outcome(tracer) == "skipped_user_resumed_vad"


def test_guard_skips_when_both_signals_concur() -> None:
    """Both VAD and STT signals fire post-anchor. Distinct outcome string
    so we can measure in production whether both layers are active."""
    engine, _session, agent, tracer, soft_reset_called = _make_guard_engine()

    agent._stt_last_speaking_start_ts = 130.0  # AFTER anchor
    agent._raw.last_interim_ts = 150.0          # AFTER anchor
    agent._raw.epoch_id = 1                     # same pre/post

    _run(engine._run_soft_reset_with_resume_guard(
        reason="stt_no_final",
        source="stt_no_final",
        recovery_started_at=100.0,
    ))

    assert soft_reset_called == [], "guard should have SKIPPED; reset was called"
    assert _find_outcome(tracer) == "skipped_user_resumed_both"


def test_guard_skips_when_epoch_advances_during_sleep() -> None:
    """Concurrent code path already reset the WS during our 0.3 s sleep.
    Our reset would clobber the fresh WS — skip.
    """
    engine, _session, agent, tracer, soft_reset_called = _make_guard_engine()

    # Both onset signals BEFORE anchor — only the epoch change should
    # trigger the skip.
    agent._stt_last_speaking_start_ts = 50.0
    agent._raw.last_interim_ts = 50.0
    agent._raw.epoch_id = 1  # pre-sleep value

    async def _advance_epoch_during_sleep() -> None:
        await asyncio.sleep(0.05)  # well inside the 0.3 s guard sleep
        agent._raw.epoch_id = 2

    async def _drive() -> None:
        # Schedule the epoch advance, then run the guard. The guard's
        # pre-sleep snapshot will see epoch_id=1; post-sleep will see 2.
        asyncio.create_task(_advance_epoch_during_sleep())
        await engine._run_soft_reset_with_resume_guard(
            reason="stt_no_final",
            source="stt_no_final",
            recovery_started_at=100.0,
        )

    _run(_drive())

    assert soft_reset_called == [], (
        "guard should have SKIPPED due to mid-sleep epoch advance; "
        "reset was called instead"
    )
    assert _find_outcome(tracer) == "skipped_epoch_advanced"


def test_guard_skips_when_pre_sleep_interim_survives_mid_sleep_zeroing() -> None:
    """The race the reviewer flagged: pre-sleep `last_interim_ts > anchor`,
    then mid-sleep an `_advance_stt_epoch` zeros it to 0.0. Post-sleep
    snapshot sees 0.0. The guard's max(pre, post) preserves the pre-sleep
    evidence so the skip path still fires.

    We separately verify the `skipped_user_resumed_stt` outcome (NOT
    `skipped_epoch_advanced`) by keeping epoch_id constant — this isolates
    the max(pre, post) behavior from the epoch-escape behavior.
    """
    engine, _session, agent, tracer, soft_reset_called = _make_guard_engine()

    agent._stt_last_speaking_start_ts = 50.0   # BEFORE anchor
    agent._raw.last_interim_ts = 150.0          # pre-sleep: AFTER anchor
    agent._raw.epoch_id = 5

    async def _zero_interim_during_sleep() -> None:
        await asyncio.sleep(0.05)
        # Simulate _advance_stt_epoch zeroing the field WITHOUT advancing
        # epoch_id — this isolates the max(pre, post) protection from the
        # epoch-escape protection. (In production both would fire, but
        # this test pins the max-protection behavior.)
        agent._raw.last_interim_ts = 0.0

    async def _drive() -> None:
        asyncio.create_task(_zero_interim_during_sleep())
        await engine._run_soft_reset_with_resume_guard(
            reason="stt_no_final",
            source="stt_no_final",
            recovery_started_at=100.0,
        )

    _run(_drive())

    assert soft_reset_called == [], (
        "guard should have SKIPPED via max(pre, post) preserving the "
        "pre-sleep interim evidence; reset was called instead"
    )
    assert _find_outcome(tracer) == "skipped_user_resumed_stt"


def test_guard_proceeds_when_user_is_silent() -> None:
    """Legitimate-reset path: no resume signals, no epoch change.
    The reset must fire as before.
    """
    engine, _session, agent, tracer, soft_reset_called = _make_guard_engine()

    agent._stt_last_speaking_start_ts = 50.0   # BEFORE anchor (or never spoke)
    agent._raw.last_interim_ts = 50.0           # BEFORE anchor (or never)
    agent._raw.epoch_id = 1                     # same pre/post

    _run(engine._run_soft_reset_with_resume_guard(
        reason="stt_no_final",
        source="stt_no_final",
        recovery_started_at=100.0,
    ))

    assert soft_reset_called == [True], (
        "guard should have PROCEEDED with the reset for a silent user; "
        f"call list: {soft_reset_called}"
    )
    # No skip event was emitted — only the underlying soft_reset's own
    # telemetry (which we don't assert on here).
    assert _find_outcome(tracer) != "skipped_user_resumed_stt"
    assert _find_outcome(tracer) != "skipped_user_resumed_vad"
    assert _find_outcome(tracer) != "skipped_user_resumed_both"
    assert _find_outcome(tracer) != "skipped_epoch_advanced"
