"""Phase 3 shadow watchdog package.

Public API used by agent.py:
  build_default_watchdogs(...)    — factory for the AudioFlow / STTFreeze /
                                    VADMismatch trio
  shadow_watchdog_loop(...)       — async tick loop (run as a task)
  emit_shadow_summary(...)        — one-shot per-call summary

Watchdog evaluator classes are exported too for direct use in tests
or future replay tooling.
"""

from .base import (
    Watchdog,
    WatchdogContext,
    RateLimitedWatchdog,
    build_default_watchdogs,
)
from .audio_flow import AudioFlowWatchdog
from .stt_freeze import STTFreezeWatchdog
from .stt_no_final import STTNoFinalWatchdog
from .vad_mismatch import VADMismatchWatchdog
from .keepalive_timeout import KeepaliveTimeoutWatchdog
from .shadow_runner import shadow_watchdog_loop, emit_shadow_summary
from .validation import (
    ShadowFireEvent,
    RecoveryEvent,
    match_events,
    score_watchdog,
    compile_report,
)
from .recovery import RecoveryEngine, RecoveryOutcome

__all__ = [
    "Watchdog",
    "WatchdogContext",
    "RateLimitedWatchdog",
    "build_default_watchdogs",
    "AudioFlowWatchdog",
    "STTFreezeWatchdog",
    "STTNoFinalWatchdog",
    "VADMismatchWatchdog",
    "KeepaliveTimeoutWatchdog",
    "shadow_watchdog_loop",
    "emit_shadow_summary",
    # Phase 3.5
    "ShadowFireEvent",
    "RecoveryEvent",
    "match_events",
    "score_watchdog",
    "compile_report",
    # Phase 4
    "RecoveryEngine",
    "RecoveryOutcome",
]
