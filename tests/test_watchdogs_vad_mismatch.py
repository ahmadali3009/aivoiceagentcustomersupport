"""Unit tests for VADMismatchWatchdog."""

from __future__ import annotations

from dataclasses import dataclass

from watchdogs import VADMismatchWatchdog, WatchdogContext


@dataclass
class _Raw:
    last_vad_speaking_ts: float = 0.0
    last_interim_ts: float = 0.0


class _Derived:
    def __init__(self, *, user_active: bool = True) -> None:
        self._user_active = user_active

    def user_active(self, now: float) -> bool:
        return self._user_active


def _ctx(*, now, raw, user_active=True) -> WatchdogContext:
    return WatchdogContext(now=now, raw=raw, derived=_Derived(user_active=user_active), state=None)


def test_no_fire_when_user_not_active() -> None:
    raw = _Raw(last_vad_speaking_ts=10.0, last_interim_ts=10.0)
    w = VADMismatchWatchdog(vad_mismatch_s=8.0)
    assert w.evaluate(_ctx(now=200.0, raw=raw, user_active=False)) is None


def test_no_fire_when_speaking_recent() -> None:
    # Speaking 3s ago, interim 30s ago — speaking_age below 8s threshold
    raw = _Raw(last_vad_speaking_ts=197.0, last_interim_ts=170.0)
    w = VADMismatchWatchdog(vad_mismatch_s=8.0)
    assert w.evaluate(_ctx(now=200.0, raw=raw)) is None


def test_no_fire_when_interim_recent() -> None:
    # Speaking 30s ago, interim 3s ago — interim_age below threshold
    raw = _Raw(last_vad_speaking_ts=170.0, last_interim_ts=197.0)
    w = VADMismatchWatchdog(vad_mismatch_s=8.0)
    assert w.evaluate(_ctx(now=200.0, raw=raw)) is None


def test_fires_when_speaking_long_and_no_interims() -> None:
    raw = _Raw(last_vad_speaking_ts=170.0, last_interim_ts=170.0)
    w = VADMismatchWatchdog(vad_mismatch_s=8.0)
    assert w.evaluate(_ctx(now=200.0, raw=raw)) == "vad_armed_no_transcripts"
