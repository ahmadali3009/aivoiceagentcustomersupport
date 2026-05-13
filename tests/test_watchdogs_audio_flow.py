"""Unit tests for AudioFlowWatchdog.

The watchdog evaluates against duck-typed RawSignals / DerivedSignals
/ TurnState objects. Stubs here mirror the real shapes well enough to
exercise the trigger conditions without importing agent.py (which
would pull in the full LiveKit + Deepgram + OpenAI stack).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from watchdogs import AudioFlowWatchdog, WatchdogContext


class _TurnState(str, Enum):
    LISTENING = "LISTENING"
    USER_SPEAKING = "USER_SPEAKING"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"
    COOLDOWN = "COOLDOWN"


@dataclass
class _Raw:
    last_audio_ts: float = 0.0
    last_interim_ts: float = 0.0
    last_final_ts: float = 0.0
    last_tts_played_ts: float = 0.0
    last_vad_speaking_ts: float = 0.0
    last_vad_quiet_ts: float = 0.0


class _Derived:
    """Just enough of DerivedSignals' surface area for AudioFlowWatchdog."""

    def __init__(
        self,
        raw: _Raw,
        audio_active: bool = True,
        user_active: bool = True,
        interim_rate: float = 0.0,
    ) -> None:
        self._raw = raw
        self._audio_active = audio_active
        self._user_active = user_active
        self._interim_rate = interim_rate

    def audio_active(self, now: float) -> bool:
        return self._audio_active

    def user_active(self, now: float) -> bool:
        return self._user_active

    def interim_rate_per_10s(self, now: float) -> float:
        return self._interim_rate


def _ctx(
    now: float,
    raw: _Raw,
    state: _TurnState,
    audio_active: bool = True,
    user_active: bool = True,
    interim_rate: float = 0.0,
) -> WatchdogContext:
    return WatchdogContext(
        now=now,
        raw=raw,
        derived=_Derived(raw, audio_active, user_active, interim_rate),
        state=state,
    )


def test_no_fire_when_state_is_speaking() -> None:
    raw = _Raw(last_audio_ts=100.0, last_interim_ts=10.0, last_final_ts=10.0)
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert w.evaluate(_ctx(now=200.0, raw=raw, state=_TurnState.SPEAKING)) is None


def test_no_fire_when_audio_not_active() -> None:
    raw = _Raw(last_audio_ts=100.0, last_interim_ts=10.0, last_final_ts=10.0)
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert w.evaluate(_ctx(now=200.0, raw=raw, state=_TurnState.LISTENING, audio_active=False)) is None


def test_no_fire_when_interim_recent() -> None:
    raw = _Raw(last_audio_ts=200.0, last_interim_ts=199.0, last_final_ts=10.0)
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert w.evaluate(_ctx(now=200.0, raw=raw, state=_TurnState.LISTENING)) is None


def test_no_fire_when_final_recent() -> None:
    raw = _Raw(last_audio_ts=200.0, last_interim_ts=10.0, last_final_ts=199.0)
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert w.evaluate(_ctx(now=200.0, raw=raw, state=_TurnState.LISTENING)) is None


def test_fires_on_audio_flowing_no_transcripts() -> None:
    # Scenario A — prior transcripts (final/interim at 10), VAD currently
    # armed AND sustained for 2 s, interim rate 0. Audio at 200, hard
    # timeout 20. Should fire.
    raw = _Raw(
        last_audio_ts=200.0,
        last_interim_ts=10.0,
        last_final_ts=10.0,
        last_vad_speaking_ts=198.0,
        last_vad_quiet_ts=190.0,
    )
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert (
        w.evaluate(_ctx(now=200.0, raw=raw, state=_TurnState.LISTENING, user_active=True))
        == "audio_flowing_no_transcripts"
    )


def test_fires_in_user_speaking_state_too() -> None:
    raw = _Raw(
        last_audio_ts=200.0,
        last_interim_ts=10.0,
        last_final_ts=10.0,
        last_vad_speaking_ts=198.0,
        last_vad_quiet_ts=190.0,
    )
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert (
        w.evaluate(_ctx(now=200.0, raw=raw, state=_TurnState.USER_SPEAKING, user_active=True))
        == "audio_flowing_no_transcripts"
    )


def test_no_fire_on_thinking_pause_with_priors() -> None:
    # Scenario A — prior transcripts (turn 1 already happened) but VAD is
    # not currently armed: the caller is silent, formulating their next
    # question. Must NOT fire — this is the false-positive class the
    # 2026-05-06 change targets.
    raw = _Raw(last_audio_ts=200.0, last_interim_ts=10.0, last_final_ts=10.0)
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert (
        w.evaluate(_ctx(now=200.0, raw=raw, state=_TurnState.LISTENING, user_active=False))
        is None
    )


def test_no_fire_on_brief_vad_burst_with_priors() -> None:
    # Scenario A — prior transcripts, VAD currently armed, but the arm
    # has only lasted 0.3 s (a noise bounce, not real speech). The
    # sustained_speech_s default is 1.5 s, so this must NOT fire.
    # Encodes the 2026-05-06 follow-up regression test.
    raw = _Raw(
        last_audio_ts=200.0,
        last_interim_ts=10.0,
        last_final_ts=10.0,
        last_vad_speaking_ts=199.7,   # armed 0.3 s ago — burst, not sustained
        last_vad_quiet_ts=199.0,
    )
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert (
        w.evaluate(_ctx(now=200.0, raw=raw, state=_TurnState.LISTENING, user_active=True))
        is None
    )


def test_fires_at_interim_rate_threshold() -> None:
    # Scenario A boundary — interim_rate exactly at the 0.1 threshold
    # must FIRE under the `<=` semantics (boundary collapses into the
    # firing side for stability against float jitter).
    raw = _Raw(
        last_audio_ts=200.0,
        last_interim_ts=10.0,
        last_final_ts=10.0,
        last_vad_speaking_ts=198.0,
        last_vad_quiet_ts=190.0,
    )
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert (
        w.evaluate(_ctx(
            now=200.0, raw=raw, state=_TurnState.LISTENING,
            user_active=True, interim_rate=0.1,
        ))
        == "audio_flowing_no_transcripts"
    )


def test_no_fire_when_interim_rate_above_threshold() -> None:
    # Scenario A — strictly above 0.1 must NOT fire. Locks down the
    # boundary direction.
    raw = _Raw(
        last_audio_ts=200.0,
        last_interim_ts=10.0,
        last_final_ts=10.0,
        last_vad_speaking_ts=198.0,
        last_vad_quiet_ts=190.0,
    )
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert (
        w.evaluate(_ctx(
            now=200.0, raw=raw, state=_TurnState.LISTENING,
            user_active=True, interim_rate=0.11,
        ))
        is None
    )


def test_no_fire_when_interim_rate_well_above_threshold() -> None:
    # Scenario A — STTFreeze territory; AudioFlowWatchdog defers.
    raw = _Raw(
        last_audio_ts=200.0,
        last_interim_ts=10.0,
        last_final_ts=10.0,
        last_vad_speaking_ts=198.0,
        last_vad_quiet_ts=190.0,
    )
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert (
        w.evaluate(_ctx(
            now=200.0, raw=raw, state=_TurnState.LISTENING,
            user_active=True, interim_rate=0.4,
        ))
        is None
    )


def test_fires_when_interim_rate_below_threshold() -> None:
    # Scenario A — sub-threshold garbage interims (0.05) must NOT block
    # a fire. The threshold-0.1 design exists specifically so noisy
    # garbage interims don't leave the failing-call class uncovered.
    raw = _Raw(
        last_audio_ts=200.0,
        last_interim_ts=10.0,
        last_final_ts=10.0,
        last_vad_speaking_ts=198.0,
        last_vad_quiet_ts=190.0,
    )
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert (
        w.evaluate(_ctx(
            now=200.0, raw=raw, state=_TurnState.LISTENING,
            user_active=True, interim_rate=0.05,
        ))
        == "audio_flowing_no_transcripts"
    )


def test_scenario_b_unaffected_by_new_gates() -> None:
    # Scenario B — no priors, post-greeting silence satisfied, VAD never
    # armed (last_vad_speaking_ts=0.0), zero interim rate. The new
    # gates apply only inside `has_priors`; Scenario B must still fire
    # so the original AEC-suppression failure mode stays covered.
    raw = _Raw(
        last_audio_ts=200.0,
        last_interim_ts=0.0,
        last_final_ts=0.0,
        last_tts_played_ts=160.0,   # 40 s post-greeting > default 20 s floor
        last_vad_speaking_ts=0.0,
        last_vad_quiet_ts=0.0,
    )
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert (
        w.evaluate(_ctx(
            now=200.0, raw=raw, state=_TurnState.LISTENING,
            user_active=False, interim_rate=0.0,
        ))
        == "audio_flowing_no_transcripts"
    )


def test_fires_on_post_greeting_silence_without_priors() -> None:
    # Scenario B — no priors at all (zero finals/interims), agent finished
    # the greeting >= post_greeting_silence_s ago. AEC suppression is the
    # likely cause; VAD gate intentionally NOT applied. Must still fire.
    raw = _Raw(
        last_audio_ts=200.0,
        last_interim_ts=0.0,
        last_final_ts=0.0,
        last_tts_played_ts=160.0,  # agent quiet for 40 s, > default 20 s floor
    )
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert (
        w.evaluate(_ctx(now=200.0, raw=raw, state=_TurnState.LISTENING, user_active=False))
        == "audio_flowing_no_transcripts"
    )


def test_no_fire_when_no_priors_and_greeting_just_finished() -> None:
    # Scenario B floor — agent JUST finished greeting (5 s ago, below the
    # default 20 s post_greeting_silence floor). Caller is reasonably
    # still collecting thoughts; do not fire.
    raw = _Raw(
        last_audio_ts=200.0,
        last_interim_ts=0.0,
        last_final_ts=0.0,
        last_tts_played_ts=195.0,
    )
    w = AudioFlowWatchdog(hard_timeout_s=20.0)
    assert (
        w.evaluate(_ctx(now=200.0, raw=raw, state=_TurnState.LISTENING, user_active=False))
        is None
    )
