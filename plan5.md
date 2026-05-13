# MVP WS Stability Fix Set — Plan v4 (final, implemented 2026-05-07)

## Why this revision exists

The Deepgram WebSocket reconnects every ~5–6 turns due to the plugin's
keepalive_task dying silently and Deepgram's TCP timeout firing ~12 s
later, losing the in-flight transcript final.

This plan adds two failure-detection paths and tightens English
endpointing. v1 → v3 went through reviewer feedback (drop micro-
optimizations, drop monkey-patching, add recovery lock and trigger
attribution). v4 (this version) integrates those ideas with the
existing `RecoveryEngine` infrastructure rather than duplicating it,
which the earlier drafts did not yet account for.

## Existing infrastructure already in place (do not reinvent)

The `watchdogs.recovery.RecoveryEngine` ([watchdogs/recovery.py](watchdogs/recovery.py))
already provides:

- **Trigger attribution** — `recover(reason=, source=)` records both on
  the ledger and on every emitted trace.
- **Storm guard** — sliding-window cap (max N recoveries per window),
  emits `recovery_storm` traces.
- **Multi-stage cascade** — soft_reset → prompt_probe → session_close,
  mode-gated (`shadow|log_only|soft|active`).
- **Probe-based success detection** — watches for fresh interim/final
  transcripts after each stage to decide if recovery worked.
- **Telemetry** — `recovery_stage`, `recovery`, `recovery_storm` traces
  via `emit_voice_trace`.

The plan therefore *routes both new triggers through this engine*
rather than calling `_stt_soft_reset` directly. The engine already has
the observability and rate-limiting the earlier drafts added by hand.

## Final implementation

### Fix 2 — English endpointing 350 → 325 ms

[agent.py](agent.py) `endpointing_ms` line.

```python
endpointing_ms = 300 if stt_language == "ar" else 325
```

Smaller window means the speech_final packet has less time to be lost
to a wedged WS between the last interim and the final. 325 ms still
gives accented EN ~75 ms more breathing room than AR (300 ms).
Regression signal: if EN callers split mid-sentence, revert to 350.

### Fix 3 — `_DeepgramKeepaliveHandler` (primary, <1 s detection)

Logging handler attached to `livekit.plugins.deepgram` logger. Watches
for `"keepalive"` + `"exit"` tokens (loose match, case-insensitive).
When matched, schedules `engine.recover(reason="keepalive_failure",
source="keepalive_handler")` via the running event loop. Falls back to
`_stt_soft_reset` when no engine is configured (active recovery
disabled).

Lifecycle:
- Class defined in [agent.py](agent.py) right after `_stt_soft_reset`.
- Instantiated and attached to the plugin logger BEFORE
  `deepgram.STT(**deepgram_kwargs)` so the very first WS connection's
  keepalive failures are caught.
- First `configure()` call right after `AgentSession(...)` is
  constructed — engine=None, but session reference allows the soft-reset
  fallback to work.
- Second `configure()` call after `RecoveryEngine` is built, upgrading
  the handler to route through the cascade.
- `disarm()` + `removeHandler` in `on_shutdown` so any log line
  arriving during teardown is dropped and the handler doesn't outlive
  the call on the global logger registry.

### Fix 4 — `KeepaliveTimeoutWatchdog` (secondary, 15-30 s detection)

New file [watchdogs/keepalive_timeout.py](watchdogs/keepalive_timeout.py).
Two-tier evaluation, no WS monkey-patching:

| Path | Trigger condition | Reason string |
|---|---|---|
| Fast | VAD transition `< 10 s` ago AND STT silent `> 15 s` AND WS up `> 30 s` | `keepalive_timeout_audio_confirmed` |
| Slow | STT silent `> 30 s` AND WS up `> 60 s` (regardless of VAD) | `keepalive_timeout_time_only` |

VAD freshness via `max(last_vad_speaking_ts, last_vad_quiet_ts)` — both
already exist on RawSignals and update on every transition. No new
per-frame instrumentation needed.

Distinct reason strings so post-call analysis can split the two paths;
both route into the same engine cascade. Skips while the user is mid-
utterance (`derived.user_active`) and while the agent is talking
(`SPEAKING` / `COOLDOWN` states) — those windows belong to other
watchdogs (`STTNoFinalWatchdog`, `AudioFlowWatchdog`).

Wired in via `_shadow_watchdogs.append(...)` and added to
`_active_watchdog_names` when `WATCHDOG_ACTIVE_KEEPALIVE_TIMEOUT=1`
(default on). New env var added near the other `WATCHDOG_ACTIVE_*`
settings.

### Concurrency guard on `RecoveryEngine.recover()`

Refinement #1 from the reviewer (lock + epoch race). Solved by adding
an `_in_progress` flag on the engine itself, not by adding lock state
to `RawSignals` or to the session.

```python
async def recover(self, *, reason: str, source: str) -> RecoveryOutcome:
    ...
    if self._in_progress:
        # Emit "skipped_concurrent" trace, return immediately.
        return RecoveryOutcome(...final_status="skipped"...)
    self._in_progress = True
    try:
        return await self._recover_impl(...)
    finally:
        self._in_progress = False
```

Why this beats the v3 RawSignals-based lock:
- No epoch-race ambiguity — the flag is bound to `recover()`'s lifetime
  via try/finally, not to an external "epoch advance" event that may
  be late or skipped.
- No 20 s safety unlock needed — the engine's own probe timeouts cap
  how long the flag can be held (`soft_probe_s` + `prompt_probe_s` +
  close = ~16 s worst case; finally clears even on exception).
- Single source of truth — both the keepalive handler and the
  watchdogs go through `recover()`, so the guard covers all triggers.

### Watchdog-evaluation suppression during recovery

Refinement #2 (reset reason finalization). Without suppression, while
recovery is running the audio_flow / stt_freeze watchdogs would still
re-fire on the very symptoms recovery is trying to fix, get
"skipped_concurrent" from the engine, and pollute the ledger.

One-line addition in [watchdogs/shadow_runner.py](watchdogs/shadow_runner.py):

```python
if recovery_engine is not None and recovery_engine.in_progress:
    continue  # skip evaluation this tick
```

Per-cycle observability is then guaranteed: exactly one `recovery`
trace per real recovery (no duplicates), with `final_status` always
`recovered` / `escalated` / `aborted` / `skipped`. Every cycle
finalizes.

### Refinement #3 — VAD over-trust, addressed by two-tier design

The watchdog never depends on VAD as a sole gate. Fast path uses VAD
freshness as a *positive confirmation* of audio activity (tightens
thresholds when VAD says yes). Slow path fires regardless of VAD on
looser thresholds. Degraded VAD just shifts which path triggers; it
doesn't disable the watchdog.

### `last_stt_epoch_advance_ts` on RawSignals

New field; set to `time.monotonic()` at the start of
`VoiceAgent._advance_stt_epoch()`. Read by the new watchdog as
"the WS has been up for at least N seconds, so a current silent
stretch is not just cold-start."

## File changeset

| File | Net change |
|---|---|
| [agent.py](agent.py) | +1 RawSignals field, +1 line in `_advance_stt_epoch`; endpointing literal 350 → 325 + comment refresh; new `_DeepgramKeepaliveHandler` class (~80 lines); 1 install line, 1 initial-configure block, 1 upgrade-configure block, 1 teardown block; 1 watchdog append, 1 active-set add, 1 env var |
| [watchdogs/recovery.py](watchdogs/recovery.py) | +`_in_progress` field, +`in_progress` property, ~25-line concurrency-guard wrapper, body extracted to `_recover_impl` |
| [watchdogs/shadow_runner.py](watchdogs/shadow_runner.py) | +8 lines suppressing tick while engine is mid-recovery |
| [watchdogs/keepalive_timeout.py](watchdogs/keepalive_timeout.py) | New file (~115 lines) |
| [watchdogs/__init__.py](watchdogs/__init__.py) | +import, +`__all__` entry |

Net new code ~250 lines; net new logic ~120 lines (rest is comments
and module boilerplate).

## What did NOT make the final cut

| Originally proposed | Dropped | Reason |
|---|---|---|
| `await asyncio.sleep(0)` in embed path | Yes | Negligible impact, unrelated to the failure path |
| `ws.send_str` monkey-patch | Yes | Highest maintenance-risk piece in plan; replaced by VAD-fresh signal |
| `_recovery_started_ts` 20 s safety unlock | Yes | Engine's `_in_progress` is bound to `recover()` lifetime via finally — can't get stuck |
| `_recovery_trigger_source` field on session | Yes | `RecoveryEngine` already records source in every recovery trace |
| Trigger source attribution log line | Yes | Already in `recovery` / `recovery_stage` traces emitted by engine |
| Per-watchdog lock guard inside each `evaluate()` | Yes | Centralized in shadow_runner — one place, applies to all watchdogs |
| Custom metrics counters (`ws_reconnect_count`, etc.) | Yes | Same data already in existing trace events; deferred until stress-test reveals a need not covered |

## Validation

### Sanity-check results (run 2026-05-07)

```
agent.py OK
recovery.py OK
keepalive_timeout.py OK
shadow_runner.py OK
__init__.py OK

KeepaliveTimeoutWatchdog import + instantiate: OK
RecoveryEngine in_progress property + _recover_impl: OK

Watchdog evaluation paths:
  cold start (no fire): OK
  fast path (VAD-confirmed audio + STT silent): OK
  slow path (time-only): OK
  SPEAKING guard: OK
  user_active guard: OK
  sub-threshold: OK

RecoveryEngine concurrency guard:
  first recovery: final_status=escalated (probe failed in test stub — expected)
  second concurrent recovery: final_status=skipped, skipped_reason=concurrent
  exactly one skipped trace emitted
  _in_progress cleared after both complete
```

### Stress-test plan (run before declaring stable)

10–15 minute continuous call exercising:
- Idle gaps of 30–60 s — fast path AND slow path of the watchdog.
- Fast turn transitions — endpointing + epoch advance under churn.
- Sustained user speech 20–30 s — confirms `STTNoFinalWatchdog` still
  works and we don't false-fire.

Pass criteria:
- Every WS reconnect preceded by exactly one `recovery_stage` /
  `recovery` trace with a named `source`.
- No `skipped_concurrent` traces in normal operation (only acceptable
  during deliberate failure injection).
- No `recovery_storm` aborts in normal operation.
- p95 `recovery_duration_ms` < 2000 (handler path) or < 17000
  (watchdog path).
- No mid-word splits on EN finals at 325 ms (spot-check 10 utterances).

## What this plan delivers

- **Primary path (~1 s)**: log handler fires recovery before Deepgram's
  TCP close.
- **Backup path (15–30 s)**: idle-audio watchdog catches missed log
  events.
- **TCP-close fallback (~12 s)**: existing close handler still works.
- **No double cascades**: engine `_in_progress` flag plus runner-level
  evaluation suppression.
- **No `ws.send_str` monkey-patch**: lower maintenance risk than v1.
- **Single source of recovery telemetry**: every fire goes through
  `RecoveryEngine.recover()`, every cycle ends with one `recovery`
  trace.
