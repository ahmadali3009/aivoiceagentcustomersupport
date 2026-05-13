"""Unit tests for STTFreezeWatchdog."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from watchdogs import STTFreezeWatchdog, WatchdogContext


class _TurnState(str, Enum):
    LISTENING = "LISTENING"
    USER_SPEAKING = "USER_SPEAKING"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"
    COOLDOWN = "COOLDOWN"


@dataclass
class _Raw:
    last_interim_ts: float = 0.0


class _Derived:
    def __init__(
        self,
        *,
        audio_active: bool = True,
        user_active: bool = True,
        interim_rate: float = 0.0,
    ) -> None:
        self._audio_active = audio_active
        self._user_active = user_active
        self._interim_rate = interim_rate

    def audio_active(self, now: float) -> bool:
        return self._audio_active

    def user_active(self, now: float) -> bool:
        return self._user_active

    def interim_rate_per_10s(self, now: float) -> float:
        return self._interim_rate


def _ctx(*, now, raw, state, **derived_kwargs) -> WatchdogContext:
    return WatchdogContext(now=now, raw=raw, derived=_Derived(**derived_kwargs), state=state)


def test_no_fire_when_state_is_processing() -> None:
    w = STTFreezeWatchdog(warning_timeout_s=12.0, rate_threshold=0.1)
    assert w.evaluate(_ctx(now=200.0, raw=_Raw(last_interim_ts=10.0),
                           state=_TurnState.PROCESSING)) is None


def test_no_fire_when_user_not_active() -> None:
    w = STTFreezeWatchdog(warning_timeout_s=12.0, rate_threshold=0.1)
    assert w.evaluate(_ctx(now=200.0, raw=_Raw(last_interim_ts=10.0),
                           state=_TurnState.LISTENING, user_active=False)) is None


def test_no_fire_when_rate_above_threshold() -> None:
    w = STTFreezeWatchdog(warning_timeout_s=12.0, rate_threshold=0.1)
    assert w.evaluate(_ctx(now=200.0, raw=_Raw(last_interim_ts=10.0),
                           state=_TurnState.USER_SPEAKING, interim_rate=0.5)) is None


def test_no_fire_when_interim_recent_even_with_low_rate() -> None:
    # interim arrived 5s ago — below the 12s warning window
    w = STTFreezeWatchdog(warning_timeout_s=12.0, rate_threshold=0.1)
    assert w.evaluate(_ctx(now=200.0, raw=_Raw(last_interim_ts=195.0),
                           state=_TurnState.USER_SPEAKING, interim_rate=0.0)) is None


def test_fires_on_partial_freeze() -> None:
    # User active, audio active, rate well below threshold,
    # last interim 30s ago = well past the 12s warning window
    w = STTFreezeWatchdog(warning_timeout_s=12.0, rate_threshold=0.1)
    assert (
        w.evaluate(_ctx(now=200.0, raw=_Raw(last_interim_ts=170.0),
                        state=_TurnState.USER_SPEAKING, interim_rate=0.0))
        == "stt_partial_freeze"
    )
