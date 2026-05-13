"""Unit tests for watchdogs.validation.compile_report.

End-to-end on synthetic event sets — verifies the dict shape, the
attribution rule for unmatched recoveries, and the aggregate
watchdog_ready_for_phase4 flag.
"""

from __future__ import annotations

from watchdogs import RecoveryEvent, ShadowFireEvent, compile_report

WATCHDOG_NAMES = ["audio_flow", "stt_freeze", "vad_mismatch"]


def _s(ts: float, name: str, reason: str) -> ShadowFireEvent:
    return ShadowFireEvent(ts=ts, watchdog=name, reason=reason, state="LISTENING")


def _r(ts: float, source: str = "live_watchdog") -> RecoveryEvent:
    return RecoveryEvent(ts=ts, source=source)


def test_empty_report_shape() -> None:
    report = compile_report(
        watchdog_names=WATCHDOG_NAMES,
        shadow_events=[],
        recovery_events=[],
        match_window_s=30.0,
        min_recall=0.8,
        max_false_positive_rate=0.1,
    )
    assert report["actual_recoveries"] == 0
    assert report["shadow_fires_total"] == 0
    assert report["unmatched_recoveries"] == 0
    assert report["unmatched_shadows"] == 0
    # Vacuously ready when no events.
    assert report["watchdog_ready_for_phase4"] is True
    assert set(report["by_watchdog"].keys()) == set(WATCHDOG_NAMES)
    assert report["thresholds"]["match_window_s"] == 30.0


def test_perfect_match_one_watchdog() -> None:
    s = _s(100.0, "audio_flow", "audio_flowing_no_transcripts")
    r = _r(100.0)
    report = compile_report(
        watchdog_names=WATCHDOG_NAMES,
        shadow_events=[s],
        recovery_events=[r],
        match_window_s=30.0,
        min_recall=0.8,
        max_false_positive_rate=0.1,
    )
    af = report["by_watchdog"]["audio_flow"]
    assert af["fires"] == 1
    assert af["true_positives"] == 1
    assert af["precision"] == 1.0
    assert af["recall"] == 1.0
    assert af["ready"] is True
    # Other watchdogs had no events — vacuously ready.
    assert report["by_watchdog"]["stt_freeze"]["ready"] is True
    assert report["by_watchdog"]["vad_mismatch"]["ready"] is True
    assert report["watchdog_ready_for_phase4"] is True


def test_unmatched_recovery_attributed_to_vad_mismatch_only() -> None:
    # No shadow fires, but a real recovery happened — by the
    # _attribute_unmatched_recovery rule, this counts as a miss only
    # for vad_mismatch (the legacy oracle's natural domain).
    r = _r(100.0)
    report = compile_report(
        watchdog_names=WATCHDOG_NAMES,
        shadow_events=[],
        recovery_events=[r],
        match_window_s=30.0,
        min_recall=0.8,
        max_false_positive_rate=0.1,
    )
    assert report["unmatched_recoveries"] == 1
    assert report["by_watchdog"]["vad_mismatch"]["false_negatives_attributed"] == 1
    assert report["by_watchdog"]["audio_flow"]["false_negatives_attributed"] == 0
    assert report["by_watchdog"]["stt_freeze"]["false_negatives_attributed"] == 0
    assert report["by_watchdog"]["vad_mismatch"]["ready"] is False
    assert report["watchdog_ready_for_phase4"] is False


def test_false_positive_makes_one_watchdog_not_ready() -> None:
    # audio_flow fires alone (FPR = 1.0), other watchdogs vacuous,
    # no recoveries. audio_flow is not ready, so aggregate is False.
    s = _s(100.0, "audio_flow", "audio_flowing_no_transcripts")
    report = compile_report(
        watchdog_names=WATCHDOG_NAMES,
        shadow_events=[s],
        recovery_events=[],
        match_window_s=30.0,
        min_recall=0.8,
        max_false_positive_rate=0.1,
    )
    assert report["by_watchdog"]["audio_flow"]["ready"] is False
    assert report["watchdog_ready_for_phase4"] is False


def test_thresholds_are_echoed_back() -> None:
    report = compile_report(
        watchdog_names=WATCHDOG_NAMES,
        shadow_events=[],
        recovery_events=[],
        match_window_s=45.0,
        min_recall=0.9,
        max_false_positive_rate=0.05,
    )
    assert report["thresholds"] == {
        "match_window_s": 45.0,
        "min_recall": 0.9,
        "max_false_positive_rate": 0.05,
    }


def test_per_watchdog_filtering_in_compile_report() -> None:
    # Three fires from three different watchdogs; one recovery near
    # the audio_flow fire. audio_flow should be TP; stt_freeze and
    # vad_mismatch should be FP (no recovery near them).
    s_af = _s(100.0, "audio_flow",   "audio_flowing_no_transcripts")
    s_sf = _s(200.0, "stt_freeze",   "stt_partial_freeze")
    s_vm = _s(300.0, "vad_mismatch", "vad_armed_no_transcripts")
    r = _r(101.0)
    report = compile_report(
        watchdog_names=WATCHDOG_NAMES,
        shadow_events=[s_af, s_sf, s_vm],
        recovery_events=[r],
        match_window_s=30.0,
        min_recall=0.8,
        max_false_positive_rate=0.1,
    )
    assert report["by_watchdog"]["audio_flow"]["true_positives"] == 1
    assert report["by_watchdog"]["audio_flow"]["false_positives"] == 0
    assert report["by_watchdog"]["stt_freeze"]["false_positives"] == 1
    assert report["by_watchdog"]["vad_mismatch"]["false_positives"] == 1
