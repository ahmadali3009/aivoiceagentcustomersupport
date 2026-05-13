"""Unit tests for watchdogs.validation.match_events.

Greedy nearest-neighbor matching with a configurable time window.
Tests cover empty inputs, exact matches, near-misses, far-apart events,
and the multi-shadow / single-recovery case where matching must be
1-to-1.
"""

from __future__ import annotations

from watchdogs import RecoveryEvent, ShadowFireEvent, match_events


def _shadow(ts: float, name: str = "audio_flow", reason: str = "audio_flowing_no_transcripts") -> ShadowFireEvent:
    return ShadowFireEvent(ts=ts, watchdog=name, reason=reason, state="LISTENING")


def _recovery(ts: float, source: str = "live_watchdog") -> RecoveryEvent:
    return RecoveryEvent(ts=ts, source=source)


def test_match_empty_returns_three_empty_lists() -> None:
    matched, unmatched_s, unmatched_r = match_events([], [], window_s=30.0)
    assert matched == []
    assert unmatched_s == []
    assert unmatched_r == []


def test_match_exact_timestamp() -> None:
    s = _shadow(100.0)
    r = _recovery(100.0)
    matched, unmatched_s, unmatched_r = match_events([s], [r], window_s=30.0)
    assert len(matched) == 1
    assert matched[0] == (s, r)
    assert unmatched_s == []
    assert unmatched_r == []


def test_match_near_within_window() -> None:
    s = _shadow(100.0)
    r = _recovery(120.0)  # 20s apart, window 30
    matched, _, _ = match_events([s], [r], window_s=30.0)
    assert len(matched) == 1


def test_no_match_when_outside_window() -> None:
    s = _shadow(100.0)
    r = _recovery(200.0)  # 100s apart, window 30
    matched, unmatched_s, unmatched_r = match_events([s], [r], window_s=30.0)
    assert matched == []
    assert len(unmatched_s) == 1
    assert len(unmatched_r) == 1


def test_window_zero_disables_matching() -> None:
    s = _shadow(100.0)
    r = _recovery(100.0)
    matched, unmatched_s, unmatched_r = match_events([s], [r], window_s=0.0)
    assert matched == []
    assert len(unmatched_s) == 1
    assert len(unmatched_r) == 1


def test_recovery_claimed_by_only_one_shadow() -> None:
    # Two shadow fires near the same recovery — only the closer one wins.
    s_close = _shadow(100.0)
    s_far = _shadow(95.0)
    r = _recovery(101.0)
    matched, unmatched_s, _ = match_events([s_far, s_close], [r], window_s=30.0)
    assert len(matched) == 1
    assert matched[0][0] == s_close
    assert s_far in unmatched_s


def test_each_shadow_to_distinct_recovery() -> None:
    s1 = _shadow(100.0)
    s2 = _shadow(200.0)
    r1 = _recovery(101.0)
    r2 = _recovery(199.0)
    matched, unmatched_s, unmatched_r = match_events([s1, s2], [r1, r2], window_s=30.0)
    assert len(matched) == 2
    assert unmatched_s == []
    assert unmatched_r == []


def test_unmatched_recovery_when_no_shadow() -> None:
    r = _recovery(100.0)
    matched, unmatched_s, unmatched_r = match_events([], [r], window_s=30.0)
    assert matched == []
    assert unmatched_s == []
    assert len(unmatched_r) == 1
