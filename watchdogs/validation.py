"""
Phase 3.5 validation layer.

Pure-function module — no asyncio, no LiveKit, no agent.py imports.
Easy to unit-test on synthetic event sets and easy to replay against
recorded `metrics/run_*.jsonl` data.

Inputs:
  * Per-call sequence of ShadowFireEvent (one per shadow watchdog fire,
    after rate-limiting) — recorded by shadow_runner.py.
  * Per-call sequence of RecoveryEvent (one per real recovery from the
    existing recovery cascade) — recorded at the two existing recovery
    sites in agent.py.

Output:
  * compile_report(...) returns a dict shaped for direct inclusion in a
    voice_trace shadow_summary event. See the docstring on that function
    for the field layout.

Why we score per-watchdog instead of system-wide:
  Each evaluator has a different trigger condition, so a "miss" against
  the existing recovery oracle should only count against an evaluator
  whose declared condition could plausibly cover the recovered failure.
  See `_attribute_unmatched_recovery` for the attribution rule.

Phase 3.5 readiness flag:
  A watchdog is `ready` for Phase 4 cutover when both:
    recall  >= min_recall                          (MIN_RECALL default 0.80)
    fp_rate <= max_false_positive_rate             (MAX_FPR    default 0.10)
  When recall is undefined (no recoveries to match against), the
  per-watchdog `ready` is True iff fp_rate is OK or has no shadow fires
  (vacuous truth — nothing to be wrong about). The aggregate flag
  `watchdog_ready_for_phase4` is True iff every per-watchdog `ready`
  is True. Aggregating one call's flag across many calls is left to
  the post-mortem analysis tooling — per-call flags are noisy by design.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional


# Recovery reasons that the existing _stt_watchdog_loop can detect.
# Used by _attribute_unmatched_recovery so we don't penalise an
# evaluator for "missing" a failure class the old watchdog also
# couldn't detect — only `vad_armed_no_transcripts` is in scope of
# the legacy oracle.
_LEGACY_DETECTABLE_REASONS: frozenset[str] = frozenset({"vad_armed_no_transcripts"})

# Map of recovery-reason → list of watchdog names whose declared
# trigger condition could plausibly cover it. Used by
# _attribute_unmatched_recovery for false-negative attribution.
_REASON_TO_WATCHDOGS: dict[str, list[str]] = {
    "vad_armed_no_transcripts": ["vad_mismatch"],
    # audio_flowing_no_transcripts and stt_partial_freeze are conditions
    # the legacy watchdog can't detect, so unmatched recoveries with no
    # reason context are attributed only to vad_mismatch (see below).
}


@dataclass(frozen=True)
class ShadowFireEvent:
    """One shadow watchdog fire after rate-limiting.

    `state` is the TurnState string at fire time, kept for analysis only
    (e.g. "did this fire while we were already in PROCESSING?"). Not used
    by the matching algorithm.
    """
    ts: float
    watchdog: str
    reason: str
    state: Optional[str] = None


@dataclass(frozen=True)
class RecoveryEvent:
    """One real recovery from the existing recovery cascade.

    `source` distinguishes the two existing call sites:
      "live_watchdog"               — _stt_watchdog_loop fired
      "stale_transcript_escalation" — _soft_reset_stt_after fired
    """
    ts: float
    source: str


def match_events(
    shadows: Iterable[ShadowFireEvent],
    recoveries: Iterable[RecoveryEvent],
    window_s: float,
) -> tuple[list[tuple[ShadowFireEvent, RecoveryEvent]],
           list[ShadowFireEvent],
           list[RecoveryEvent]]:
    """Globally-greedy nearest-pair match between shadows and recoveries.

    Algorithm: enumerate every (shadow, recovery) pair within ±window_s,
    sort by absolute time-distance, and claim greedily — the *closest
    overall pair* matches first, then the next closest of the still-
    unclaimed events, and so on. This guarantees the optimal pairing
    when one recovery sits between two shadows: the closer shadow wins.

    Each event participates in at most one match. Returned lists are
    disjoint and contain only the originals (no duplicates).

    `window_s == 0` short-circuits matching entirely (used as a rollback
    knob — set the env to disable scoring without removing the runner).
    """
    s_list = list(shadows)
    r_list = list(recoveries)
    if window_s <= 0:
        return ([], list(s_list), list(r_list))

    # Build the candidate-pairs list once. O(N*M) but N and M are small
    # per-call (deque maxlen=64 each), so this is comfortably fast.
    candidates: list[tuple[float, int, int]] = []
    for si, s in enumerate(s_list):
        for ri, r in enumerate(r_list):
            dt = abs(s.ts - r.ts)
            if dt <= window_s:
                candidates.append((dt, si, ri))
    # Sort by distance ascending; tie-break by shadow index then recovery
    # index for deterministic output across runs.
    candidates.sort()

    s_claimed = [False] * len(s_list)
    r_claimed = [False] * len(r_list)
    matched: list[tuple[ShadowFireEvent, RecoveryEvent]] = []
    for _dt, si, ri in candidates:
        if s_claimed[si] or r_claimed[ri]:
            continue
        s_claimed[si] = True
        r_claimed[ri] = True
        matched.append((s_list[si], r_list[ri]))

    unmatched_shadows = [s for i, s in enumerate(s_list) if not s_claimed[i]]
    unmatched_recoveries = [r for i, r in enumerate(r_list) if not r_claimed[i]]
    return (matched, unmatched_shadows, unmatched_recoveries)


def _attribute_unmatched_recovery(
    recovery: RecoveryEvent,
    watchdog_names: list[str],
) -> list[str]:
    """Decide which watchdog(s) to count an unmatched recovery against.

    Why: the old _stt_watchdog_loop is VAD-anchored, so every recovery
    it triggers corresponds to a `vad_armed_no_transcripts` condition.
    Penalising AudioFlowWatchdog or STTFreezeWatchdog for "missing" that
    case would be wrong — those evaluators detect different failure
    classes the legacy watchdog can't see.

    Conservative rule: attribute the miss to vad_mismatch only (when it
    exists in the configured watchdog set). Phase 4+ may broaden this
    once the legacy oracle is replaced.
    """
    if "vad_mismatch" in watchdog_names:
        return ["vad_mismatch"]
    # Fallback: if vad_mismatch isn't even configured, attribute to
    # all watchdogs so the miss is still visible somewhere.
    return list(watchdog_names)


def score_watchdog(
    name: str,
    *,
    own_shadows: list[ShadowFireEvent],
    matched_pairs: list[tuple[ShadowFireEvent, RecoveryEvent]],
    attributed_false_negatives: int,
    min_recall: float,
    max_false_positive_rate: float,
) -> dict:
    """Compute precision / recall / miss-rate / ready for one watchdog.

    Inputs already filtered to this watchdog's events. `matched_pairs`
    contains only pairs whose shadow.watchdog == name.

    Edge cases:
      * Zero shadow fires: precision is undefined (None). The watchdog
        is `ready` iff there are no attributed false negatives — i.e.
        nothing it should have caught.
      * Zero attributed false negatives AND zero true positives: recall
        is undefined (None). Treated as not-disqualifying — readiness
        depends on FP rate alone.
      * Any positive FP count with zero shadow fires is impossible by
        construction (FP requires a shadow fire).
    """
    fires = len(own_shadows)
    true_positives = len(matched_pairs)
    false_positives = fires - true_positives
    false_negatives = attributed_false_negatives

    precision: Optional[float]
    recall: Optional[float]
    miss_rate: Optional[float]
    fp_rate: Optional[float]

    if fires == 0:
        precision = None
        fp_rate = None
    else:
        precision = true_positives / fires
        fp_rate = false_positives / fires

    if true_positives + false_negatives == 0:
        recall = None
        miss_rate = None
    else:
        recall = true_positives / (true_positives + false_negatives)
        miss_rate = false_negatives / (true_positives + false_negatives)

    # Readiness rule:
    #   recall is OK    iff recall is None (vacuous) or recall >= min_recall
    #   fp_rate is OK   iff fp_rate is None (vacuous) or fp_rate <= max_false_positive_rate
    recall_ok = recall is None or recall >= min_recall
    fp_ok = fp_rate is None or fp_rate <= max_false_positive_rate
    ready = recall_ok and fp_ok

    return {
        "name": name,
        "fires": fires,
        "matched": true_positives,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives_attributed": false_negatives,
        "precision": _round_or_none(precision, 3),
        "recall": _round_or_none(recall, 3),
        "miss_rate": _round_or_none(miss_rate, 3),
        "false_positive_rate": _round_or_none(fp_rate, 3),
        "ready": ready,
    }


def compile_report(
    *,
    watchdog_names: list[str],
    shadow_events: Iterable[ShadowFireEvent],
    recovery_events: Iterable[RecoveryEvent],
    match_window_s: float,
    min_recall: float,
    max_false_positive_rate: float,
) -> dict:
    """Build the full validation report dict for the shadow_summary trace.

    Field layout:
      actual_recoveries          — int, total recovery events (all sources)
      shadow_fires_total         — int, total shadow fires (all watchdogs)
      by_watchdog                — dict[name, score_watchdog(...) dict]
      unmatched_recoveries       — int
      unmatched_shadows          — int
      watchdog_ready_for_phase4  — bool, AND of per-watchdog `ready`
      thresholds                 — dict, echoes the input thresholds for
                                   downstream interpretability
    """
    shadows_list = list(shadow_events)
    recoveries_list = list(recovery_events)

    matched, unmatched_shadows, unmatched_recoveries = match_events(
        shadows_list, recoveries_list, match_window_s,
    )

    # False-negative attribution: each unmatched recovery counts against
    # one or more watchdogs per _attribute_unmatched_recovery.
    fn_counts: dict[str, int] = {n: 0 for n in watchdog_names}
    for r in unmatched_recoveries:
        for n in _attribute_unmatched_recovery(r, watchdog_names):
            fn_counts[n] = fn_counts.get(n, 0) + 1

    # Per-watchdog scoring.
    by_watchdog: dict[str, dict] = {}
    for name in watchdog_names:
        own_shadows = [s for s in shadows_list if s.watchdog == name]
        own_matched = [(s, r) for (s, r) in matched if s.watchdog == name]
        by_watchdog[name] = score_watchdog(
            name,
            own_shadows=own_shadows,
            matched_pairs=own_matched,
            attributed_false_negatives=fn_counts.get(name, 0),
            min_recall=min_recall,
            max_false_positive_rate=max_false_positive_rate,
        )

    # Aggregate readiness — every configured watchdog must report ready.
    watchdog_ready = all(by_watchdog[n]["ready"] for n in watchdog_names) if watchdog_names else False

    return {
        "actual_recoveries": len(recoveries_list),
        "shadow_fires_total": len(shadows_list),
        "by_watchdog": by_watchdog,
        "unmatched_recoveries": len(unmatched_recoveries),
        "unmatched_shadows": len(unmatched_shadows),
        "watchdog_ready_for_phase4": watchdog_ready,
        "thresholds": {
            "match_window_s": match_window_s,
            "min_recall": min_recall,
            "max_false_positive_rate": max_false_positive_rate,
        },
    }


def _round_or_none(value: Optional[float], ndigits: int) -> Optional[float]:
    if value is None:
        return None
    return round(value, ndigits)
