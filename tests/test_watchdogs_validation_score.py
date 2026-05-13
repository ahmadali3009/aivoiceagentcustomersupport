"""Unit tests for watchdogs.validation.score_watchdog.

Per-watchdog precision/recall/miss-rate math and the `ready` flag at
threshold edges. The function takes already-filtered inputs (own_shadows
and own_matched_pairs) so the math is straightforward; we just verify
the cases where one or more counts are zero.
"""

from __future__ import annotations

from watchdogs import RecoveryEvent, ShadowFireEvent, score_watchdog


def _shadow(ts: float = 100.0) -> ShadowFireEvent:
    return ShadowFireEvent(ts=ts, watchdog="audio_flow",
                           reason="audio_flowing_no_transcripts", state="LISTENING")


def _recovery(ts: float = 100.0) -> RecoveryEvent:
    return RecoveryEvent(ts=ts, source="live_watchdog")


def test_no_fires_no_misses_is_ready() -> None:
    out = score_watchdog(
        "audio_flow",
        own_shadows=[],
        matched_pairs=[],
        attributed_false_negatives=0,
        min_recall=0.8,
        max_false_positive_rate=0.1,
    )
    assert out["ready"] is True
    assert out["precision"] is None
    assert out["recall"] is None


def test_no_fires_with_misses_is_not_ready() -> None:
    out = score_watchdog(
        "audio_flow",
        own_shadows=[],
        matched_pairs=[],
        attributed_false_negatives=2,
        min_recall=0.8,
        max_false_positive_rate=0.1,
    )
    assert out["ready"] is False
    assert out["recall"] == 0.0
    assert out["miss_rate"] == 1.0


def test_perfect_match_is_ready() -> None:
    s = _shadow()
    r = _recovery()
    out = score_watchdog(
        "audio_flow",
        own_shadows=[s],
        matched_pairs=[(s, r)],
        attributed_false_negatives=0,
        min_recall=0.8,
        max_false_positive_rate=0.1,
    )
    assert out["ready"] is True
    assert out["precision"] == 1.0
    assert out["recall"] == 1.0
    assert out["miss_rate"] == 0.0


def test_all_false_positives_is_not_ready() -> None:
    out = score_watchdog(
        "audio_flow",
        own_shadows=[_shadow(t) for t in (100.0, 200.0)],
        matched_pairs=[],
        attributed_false_negatives=0,
        min_recall=0.8,
        max_false_positive_rate=0.1,
    )
    assert out["ready"] is False
    assert out["precision"] == 0.0
    assert out["false_positive_rate"] == 1.0


def test_recall_just_below_threshold_is_not_ready() -> None:
    # 7 TP, 3 FN -> recall = 0.7 < 0.8
    s = [_shadow(100.0 + i) for i in range(7)]
    r = [_recovery(100.0 + i) for i in range(7)]
    pairs = list(zip(s, r))
    out = score_watchdog(
        "audio_flow",
        own_shadows=s,
        matched_pairs=pairs,
        attributed_false_negatives=3,
        min_recall=0.8,
        max_false_positive_rate=0.1,
    )
    assert out["recall"] == 0.7
    assert out["ready"] is False


def test_recall_at_threshold_is_ready() -> None:
    # 8 TP, 2 FN -> recall = 0.8, exactly at threshold
    s = [_shadow(100.0 + i) for i in range(8)]
    r = [_recovery(100.0 + i) for i in range(8)]
    pairs = list(zip(s, r))
    out = score_watchdog(
        "audio_flow",
        own_shadows=s,
        matched_pairs=pairs,
        attributed_false_negatives=2,
        min_recall=0.8,
        max_false_positive_rate=0.1,
    )
    assert out["recall"] == 0.8
    assert out["ready"] is True


def test_fpr_just_above_threshold_is_not_ready() -> None:
    # 5 fires, 4 TP, 1 FP -> FPR = 0.2 > 0.1
    s = [_shadow(100.0 + i) for i in range(5)]
    r = [_recovery(100.0 + i) for i in range(4)]
    pairs = list(zip(s[:4], r))
    out = score_watchdog(
        "audio_flow",
        own_shadows=s,
        matched_pairs=pairs,
        attributed_false_negatives=0,
        min_recall=0.8,
        max_false_positive_rate=0.1,
    )
    assert out["false_positive_rate"] == 0.2
    assert out["ready"] is False
