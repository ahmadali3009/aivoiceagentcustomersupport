"""
BioHealth Voice Agent
=====================
A self-hosted, bilingual (English + Arabic) inbound voice agent built on
LiveKit Agents 1.0+.  Callers reach this agent via a Twilio phone number;
the agent transcribes their speech with Deepgram, reasons with OpenAI, and
speaks back with ElevenLabs — all in real time.

The agent serves BioHealth, an industrial healthcare accelerator based in
Riyadh, Saudi Arabia, and must handle both English-speaking and
Arabic-speaking callers without any manual language selection.
"""

# ---------------------------------------------------------------------------
# Standard-library imports — built into Python, no installation needed
# ---------------------------------------------------------------------------
import asyncio
import copy
import hashlib
import json
import logging
import os
import statistics
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Third-party imports — installed via requirements.txt
# ---------------------------------------------------------------------------
import aiohttp                        # async HTTP client (used for Airtable calls)
from dotenv import load_dotenv        # reads our .env file into os.environ

# ---------------------------------------------------------------------------
# LiveKit core imports
# LiveKit Agents is the orchestration layer that connects STT → LLM → TTS.
# ---------------------------------------------------------------------------
from livekit import rtc              # low-level room/track primitives
from livekit.agents import (
    Agent,                           # base class for a conversational AI agent
    AgentSession,                    # manages the live session (STT→LLM→TTS loop)
    JobContext,                      # passed to entrypoint; holds room + participant info
    RoomInputOptions,                # controls which media tracks the agent listens to
    WorkerOptions,                   # tells the LiveKit worker which function to call
    cli,                             # CLI helper — handles `start`, `dev`, `connect` commands
    metrics,                         # built-in usage/cost telemetry
    MetricsCollectedEvent,           # fired whenever a metrics snapshot is ready
)

# ---------------------------------------------------------------------------
# LiveKit plugin imports — each plugin wraps an external AI service
# ---------------------------------------------------------------------------
from livekit.plugins import cartesia as lk_cartesia  # text-to-speech (sonic-3.5, native streaming)
from livekit.plugins import deepgram          # speech-to-text (supports Arabic + English)
from livekit.plugins import noise_cancellation  # removes background noise before STT
from livekit.plugins import openai as lk_openai # LLM reasoning (aliased to avoid shadowing stdlib)
from livekit.plugins import silero            # voice activity detection (knows when caller stops speaking)
# MultilingualModel turn-detector intentionally not imported — it is incompatible
# with Deepgram language="multi" (returns language=None per utterance).
from livekit.agents.llm import StopResponse, ChatMessage
from livekit.agents import tokenize as lk_tokenize
from livekit.agents.tts import StreamAdapter as TTSStreamAdapter
from livekit.agents.tts import FallbackAdapter as TTSFallbackAdapter
from rag.action_flow import ActionFlowManager, FlowResult
from rag.faq import FaqMatcher
from rag.intent import IntentClassifier, _is_arabic, _rules_match, normalize
from rag.tool import (
    get_faq_matcher,
    get_intent_classifier,
    get_recent_rag_timings,
    get_retriever,
    prewarm_background_async,
    prewarm_retriever,
    search_knowledge_base,
)
# Phase 3 — shadow watchdog package. Three independent evaluators
# observed in parallel with the existing _stt_watchdog_loop; trace-only
# during Phase 3, no behavior change.
# Phase 4 — adds RecoveryEngine for active recovery (canary-staged
# rollout via RECOVERY_MODE + per-watchdog flags).
from watchdogs import (
    build_default_watchdogs,
    shadow_watchdog_loop,
    emit_shadow_summary,
    RecoveryEngine,
)
import keyterms as _keyterms

# ---------------------------------------------------------------------------
# Bootstrap: load .env file first so every os.getenv() call below works
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# Logging setup
# A consistent format makes it easy to trace issues across a long call log.
# %(asctime)s  — timestamp so we can correlate logs with call recordings
# %(name)s     — logger name ("voice-agent") so we can filter in prod
# %(levelname)s / %(message)s — the actual log content
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
# Suppress Windows-specific IocpProactor "running after closing" debug spam
# that floods the log when LiveKit `dev` mode raises asyncio to DEBUG.
# Harmless cleanup messages — the worker is fine, the proactor just takes
# a few seconds to drain overlapped IO on shutdown.
logging.getLogger("asyncio").setLevel(logging.WARNING)
# Silence HTTP/2 wire-level chatter — hpack/h2/httpcore dump every decoded
# header byte at DEBUG level under `dev` mode and drown out agent logs.
for noisy in ("hpack", "hpack.hpack", "hpack.table", "h2", "httpcore", "httpx"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
# Root is WARNING (kills third-party noise) but keep our own loggers at INFO
# so call lifecycle, intent / FAQ / RAG decisions, and prewarm summaries
# remain visible. Per-turn spam inside these modules is demoted to DEBUG
# at the call site (see voice_trace, prefix-cache audit, fragment merge…).
logger = logging.getLogger("voice-agent")
logger.setLevel(logging.INFO)
logging.getLogger("rag").setLevel(logging.INFO)

# ---------------------------------------------------------------------------
# Module-level constants — read once at startup, reused throughout the file.
# Keeping them here (rather than inside functions) makes tuning straightforward:
# change the .env, restart the worker, done.
# ---------------------------------------------------------------------------

# Hard stop after this many seconds to prevent runaway API costs.
# The default (600 s = 10 min) is generous for a typical support call.
MAX_CALL_DURATION_SECONDS: int = int(os.getenv("MAX_CALL_DURATION_SECONDS", "600"))

# Airtable credentials — used to log call summaries after every session.
AIRTABLE_PAT: str        = os.getenv("AIRTABLE_PAT", "")
AIRTABLE_BASE_ID: str    = os.getenv("AIRTABLE_BASE_ID", "")
AIRTABLE_TABLE_NAME: str = os.getenv("AIRTABLE_TABLE_NAME", "call_logs")

# Iteration-3 P0-2 — RAG injection limits.
# RAG_MAX_TOTAL_TOKENS: total tiktoken-counted ceiling for the joined chunks
#   in the ephemeral injection block. 400 ≈ ~2 small chunks, keeps prompt
#   prefill small while still giving the LLM enough grounding.
# RAG_MIN_INJECT_SCORE: minimum `rerank_score` (cosine for in-memory path,
#   Cohere relevance for rerank path) on the TOP retrieved chunk for any
#   injection to happen at all. Below this threshold the LLM answers from
#   the static REFERENCE_BLOCK in the system prompt instead — cheaper and
#   avoids polluting the prompt with weakly-relevant context.
RAG_MAX_TOTAL_TOKENS: int  = int(os.getenv("RAG_MAX_TOTAL_TOKENS", "400"))
# Lowered 0.55 → 0.40. With REFERENCE_BLOCK no longer carrying a doctor list,
# the LLM has no fallback for doctor/specialty questions other than RAG. A
# stricter threshold caused turn-to-turn flapping between knowledge_rag and
# knowledge_no_rag (turn 1 said "Neurology exists", turn 4 with no RAG said
# "no neurologist listed"). 0.40 is permissive enough that the small in-memory
# KB consistently wins, eliminating the contradiction class.
RAG_MIN_INJECT_SCORE: float = float(os.getenv("RAG_MIN_INJECT_SCORE", "0.40"))

# Iteration 3 P0-2 — chat-history pin-head + tail window.
# llm_node retains:
#   - all system messages (always)
#   - the FIRST `CHAT_HISTORY_PIN_HEAD_PAIRS` user/assistant pairs (pinned)
#   - the LAST  `CHAT_HISTORY_TAIL_PAIRS` user/assistant pairs (recency)
#   - the middle is dropped
# Pinning the head is critical for OpenAI prefix caching — the cacheable
# prefix is `[system, user_1, asst_1, user_2, asst_2, ...]`. A naive
# sliding window invalidates the cache the moment it slides forward,
# because `user_1` becomes a different message. Pinning keeps the prefix
# byte-stable across the whole call. Real chat_ctx is never mutated; we
# operate on the deep-copied list inside llm_node.
CHAT_HISTORY_PIN_HEAD_PAIRS: int = int(os.getenv("CHAT_HISTORY_PIN_HEAD_PAIRS", "4"))
CHAT_HISTORY_TAIL_PAIRS:     int = int(os.getenv("CHAT_HISTORY_TAIL_PAIRS", "4"))

# Phase 1.3 — Fragment-merge window. If two consecutive user turns arrive
# within this many milliseconds of each other AND BOTH are short (≤6
# tokens), the second is appended to the first as a continuation rather
# than routed independently. Threshold tuned to bridge the natural pause
# between clauses ("I want to book... an appointment with doctor Sara")
# without merging genuinely separate utterances.
#
# Phase 1.3 follow-up — bumped from 500 → 1800 ms after real-call
# evidence (2026-05-04) showed Arabic callers pausing 1-3 s between
# clauses on factual questions. 1800 ms catches the natural breath
# pause without merging clearly separate user turns (which typically
# come 4+ s apart on a phone call). Token cap (≤6) still prevents
# legitimately complete utterances from getting absorbed.
FRAGMENT_MERGE_WINDOW_MS: float = float(os.getenv("FRAGMENT_MERGE_WINDOW_MS", "1800"))
FRAGMENT_MERGE_MAX_TOKENS: int = int(os.getenv("FRAGMENT_MERGE_MAX_TOKENS", "6"))

# Phase 1 observability — structured voice_trace_event emission.
# VOICE_TRACE_ENABLED is the master kill-switch; setting it to "0" turns
# the tracer into a no-op while leaving the cheap RawSignals timestamp
# writes in place (those have no observable cost).
# VOICE_TRACE_PUBLISH_TO_ROOM controls whether the trace also goes to the
# room's "metrics" data channel — off by default so we don't bloat client
# traffic before we know the payload size is fine.
VOICE_TRACE_ENABLED: bool = os.getenv("VOICE_TRACE_ENABLED", "1").strip() != "0"
VOICE_TRACE_PUBLISH_TO_ROOM: bool = (
    os.getenv("VOICE_TRACE_PUBLISH_TO_ROOM", "0").strip() != "0"
)

# Phase 2 — turn state machine. The state machine is observability-only in
# this phase: it computes a derived TurnState on every signal change and
# logs transitions, but nothing reads the state to drive control flow yet.
# Watchdogs and cooldown gating land in Phase 3+.
#
# TURN_COOLDOWN_MS — how long the SPEAKING → COOLDOWN → LISTENING window
# lasts after the agent stops speaking. 1000 ms is enough to absorb the
# AEC tail for most replies; tunable via env.
# TURN_STATE_TICK_MS — period of the time-based re-evaluation loop. Catches
# transitions that depend on time alone (cooldown expiry) when no event
# fires to drive a re-eval. 250 ms is a sane upper bound on cooldown jitter.
TURN_COOLDOWN_MS: int = int(os.getenv("TURN_COOLDOWN_MS", "1000"))
TURN_STATE_TICK_MS: int = int(os.getenv("TURN_STATE_TICK_MS", "250"))

# Phase 3 — shadow watchdog tunables. The shadow runner emits trace
# events for the three failure classes but never triggers recovery; the
# existing _stt_watchdog_loop is still the only safety net. Set
# SHADOW_WATCHDOG_ENABLED=0 to disable the entire system cleanly.
WATCHDOG_TICK_S:              float = float(os.getenv("WATCHDOG_TICK_S", "1.0"))
# Why: 20 s let a real silent-stall sit for ~30 s in production traffic
# before the watchdog fired (2 s tick × cooldown × 20 s threshold). 5 s
# was empirically the smallest window the original design tolerated, but
# real-call evidence (2026-05-06) showed it false-firing on legitimate
# inter-turn thinking pauses — a normal caller who finishes turn 1 and
# pauses 5–10 s to formulate turn 2 was being interrupted by the Stage 2
# recovery prompt. Bumping to 12 s removes that false-fire class while
# still catching real stalls well under the original 30 s production
# failure mode. Pair this with the audio_flow.py scenario-A VAD gate so
# that even within the 12 s window we don't fire on a known thinking
# pause (caller silent, AEC not the issue because prior transcripts
# proved STT was alive). Tick stays at 1 s so detection latency is
# bounded by the threshold.
WATCHDOG_HARD_TIMEOUT_S:      float = float(os.getenv("WATCHDOG_HARD_TIMEOUT_S", "12"))
WATCHDOG_WARNING_TIMEOUT_S:   float = float(os.getenv("WATCHDOG_WARNING_TIMEOUT_S", "12"))
WATCHDOG_VAD_MISMATCH_S:      float = float(os.getenv("WATCHDOG_VAD_MISMATCH_S", "8"))
WATCHDOG_PARTIAL_FREEZE_RATE: float = float(os.getenv("WATCHDOG_PARTIAL_FREEZE_RATE", "0.1"))
# 2026-05-08 — STTFreezeWatchdog tightening. Two new gates added to
# stop false-positive resets on the first ~2 s of every utterance:
#
#   FREEZE_SUSTAINED_SPEECH_S — user must have been speaking for at
#     least this long (per VAD speaking_ts age) before the watchdog
#     evaluates freeze conditions. Eliminates fires during nova-3's
#     legitimate first-interim startup latency.
#
#   FREEZE_SUSTAINED_LOW_RATE_S — once below rate_threshold, the
#     condition must persist for this long across consecutive ticks
#     before firing. Eliminates fires on transient rate dips between
#     interim bursts.
#
# Defaults 2.0 / 2.0. Set both to 0 to revert to the pre-tightening
# behavior (instant fire on first low-rate tick).
WATCHDOG_FREEZE_SUSTAINED_SPEECH_S:   float = float(os.getenv("WATCHDOG_FREEZE_SUSTAINED_SPEECH_S",   "2.0"))
WATCHDOG_FREEZE_SUSTAINED_LOW_RATE_S: float = float(os.getenv("WATCHDOG_FREEZE_SUSTAINED_LOW_RATE_S", "2.0"))
# Why 20 s: the prior 6 s default re-fired on the SAME outage 5+ times
# (one outage at 21:13 produced 9 shadow fires before storm guard
# aborted at 3 recoveries). Cooldown should bracket the time it takes
# a real recovery to take effect on Deepgram (WS reconnect + first
# transcript). 20 s is comfortably above that and well below
# MAX_RECOVERIES_PER_CALL × cooldown so we still get multiple distinct
# outages handled per call.
WATCHDOG_COOLDOWN_S:          float = float(os.getenv("WATCHDOG_COOLDOWN_S", "20"))
SHADOW_WATCHDOG_ENABLED:      bool  = os.getenv("SHADOW_WATCHDOG_ENABLED", "1").strip() != "0"

# Phase 3.5 — validation layer thresholds. The shadow watchdog now
# ledgers each fire and each real recovery as a timestamped event,
# matches them within MATCH_WINDOW_S, and scores precision/recall/FPR
# per watchdog. A watchdog reports `ready=true` when its recall is
# at-or-above MIN_RECALL and its false-positive rate is at-or-below
# MAX_FPR. Aggregate across calls drives Phase 4 cutover decisions.
WATCHDOG_MATCH_WINDOW_S:   float = float(os.getenv("WATCHDOG_MATCH_WINDOW_S",   "30"))
WATCHDOG_READY_MIN_RECALL: float = float(os.getenv("WATCHDOG_READY_MIN_RECALL", "0.80"))
WATCHDOG_READY_MAX_FPR:    float = float(os.getenv("WATCHDOG_READY_MAX_FPR",    "0.10"))

# Phase 4 — active recovery. The shadow watchdogs can now drive a
# three-stage recovery cascade (soft reset → recovery prompt → session
# close). Rollout is canary-staged: each watchdog is opted in
# individually via WATCHDOG_ACTIVE_<NAME>=1, and the engine policy is
# controlled by RECOVERY_MODE:
#   "shadow"   — Phase 3.5 behaviour, no recovery actions (default)
#   "log_only" — engine runs the cascade in dry-run, emits traces only
#   "soft"     — engine runs Stage 1 (soft reset) + Stage 2 (prompt)
#                only; Stage 3 (session close) is disabled
#   "active"   — full three-stage cascade
# ACTIVE_RECOVERY_ENABLED is the master kill-switch — false reverts to
# Phase 3.5 even if RECOVERY_MODE is set.
ACTIVE_RECOVERY_ENABLED: bool = os.getenv("ACTIVE_RECOVERY_ENABLED", "1").strip() != "0"
# Why "soft" not "active": "active" mode escalates Stage1->Stage2->Stage3
# where Stage 3 calls session.aclose(). On the previous test that killed
# every call ~5 s after greeting because Stage 1's broken update_options
# always failed and the cascade ran straight to close. The new
# STT-pipeline-only soft reset is sufficient by itself for the
# transport-stall failure mode we want to recover from. Lifecycle decisions
# (session close) stay with the AgentSession owner, not the watchdog.
RECOVERY_MODE:           str  = os.getenv("RECOVERY_MODE", "soft").strip().lower()

# Per-watchdog opt-in. All three default ON after a 2026-05-06 trace showed
# `stt_freeze` firing in shadow with would_recover=true / actually_recovered=false
# for the entire call — the watchdog detected the failure and refused to act
# because `"stt_freeze"` was not in `active_watchdog_names`. Detection without
# action is no better than no detection. The audio_flow promotion landed
# earlier; stt_freeze and vad_mismatch follow the same logic. Comments at
# 3602-3614 already warn that AudioFlow's short-utterance coverage assumes
# STTFreeze is active, so flipping the default closes that documented gap.
# Set the env var to 0 to opt-out (e.g. dev sandboxes that don't want
# recovery actions to fire).
WATCHDOG_ACTIVE_AUDIO_FLOW:   bool = os.getenv("WATCHDOG_ACTIVE_AUDIO_FLOW",   "1").strip() != "0"
WATCHDOG_ACTIVE_STT_FREEZE:   bool = os.getenv("WATCHDOG_ACTIVE_STT_FREEZE",   "1").strip() != "0"
WATCHDOG_ACTIVE_VAD_MISMATCH: bool = os.getenv("WATCHDOG_ACTIVE_VAD_MISMATCH", "1").strip() != "0"
WATCHDOG_ACTIVE_STT_NO_FINAL: bool = os.getenv("WATCHDOG_ACTIVE_STT_NO_FINAL", "1").strip() != "0"
# KeepaliveTimeoutWatchdog is the secondary safety net behind the
# _DeepgramKeepaliveHandler log path. Defaults ON so it's part of
# the active set unless explicitly disabled.
WATCHDOG_ACTIVE_KEEPALIVE_TIMEOUT: bool = os.getenv("WATCHDOG_ACTIVE_KEEPALIVE_TIMEOUT", "1").strip() != "0"

# Recovery cascade timings + prompt text (bilingual). Used by the
# RecoveryEngine in watchdogs/recovery.py.
RECOVERY_SOFT_RESET_PROBE_S: float = float(os.getenv("RECOVERY_SOFT_RESET_PROBE_S", "8"))
RECOVERY_PROMPT_PROBE_S:     float = float(os.getenv("RECOVERY_PROMPT_PROBE_S",     "8"))
RECOVERY_PROMPT_TEXT_EN:     str   = os.getenv(
    "RECOVERY_PROMPT_TEXT_EN", "Sorry, I didn't catch that. I'm still here.",
)
RECOVERY_PROMPT_TEXT_AR:     str   = os.getenv(
    "RECOVERY_PROMPT_TEXT_AR", "آسف، ما سمعتك. أنا هنا.",
)

# Recovery storm guard. Sliding-window cap: at most MAX_RECOVERIES_PER_WINDOW
# recoveries are allowed within any RECOVERIES_WINDOW_S seconds. The (N+1)th
# recovery within the window is rejected (emits trigger="recovery_storm",
# final_status="aborted"). A 5-minute call with 4 well-spaced stalls (>60 s
# apart) sees each stall covered — the prior per-call hard cap silently lost
# coverage on long calls after the 3rd stall, regardless of spacing.
# MAX_RECOVERIES_PER_CALL is kept as a backward-compat alias for one release
# so dashboards reading the old name still resolve, but new deploys should
# set MAX_RECOVERIES_PER_WINDOW.
MAX_RECOVERIES_PER_WINDOW: int   = int(os.getenv("MAX_RECOVERIES_PER_WINDOW", os.getenv("MAX_RECOVERIES_PER_CALL", "3")))
RECOVERIES_WINDOW_S:       float = float(os.getenv("RECOVERIES_WINDOW_S", "60"))
# Deprecated alias — points at the new value so any callsite still reading
# this name gets the same number. Remove once dashboards are migrated.
MAX_RECOVERIES_PER_CALL: int = MAX_RECOVERIES_PER_WINDOW

# 2026-05-08 — force-close escape (Step B). When mode=soft and N back-
# to-back recoveries return final_status=escalated, promote to Stage 3
# (session_close) so the frontend reconnects on a fresh TCP path
# instead of leaving the user talking into a wedged WS forever.
# Default 2 — one escalation may be transient, two is a real wedge.
# Set to 0 to disable (preserves pre-escape soft-mode behavior).
RECOVERY_FORCE_CLOSE_AFTER_N: int = int(os.getenv("RECOVERY_FORCE_CLOSE_AFTER_N", "2"))

# Legacy fallbacks — LEGACY_WATCHDOG_ENABLED default flipped to OFF on
# 2026-05-10. Rationale: the legacy _stt_watchdog_loop fires on its own
# signal (user speaking >8 s with no transcript) and can race with the
# new turn-dispatch watchdog during the 2:45-hang scenario, producing
# overlapping soft_resets that make rescue attribution unclear. The
# Phase 4 RecoveryEngine + new turn_dispatch_watchdog cover the same
# failure modes with state-aware suppression. Set
# LEGACY_WATCHDOG_ENABLED=1 to re-enable for emergency rollback.
# LEGACY_STALE_RESET_ENABLED stays ON — it covers a distinct failure
# class (transcript-delay-spike) not duplicated by any new watchdog.
LEGACY_WATCHDOG_ENABLED:    bool = os.getenv("LEGACY_WATCHDOG_ENABLED",    "0").strip() != "0"
LEGACY_STALE_RESET_ENABLED: bool = os.getenv("LEGACY_STALE_RESET_ENABLED", "1").strip() != "0"

# Stale-transcript guard. Catches the "retroactive STT stall" failure mode
# where Deepgram's WS stays connected, audio_duration metrics keep ticking,
# VAD never reports "speaking" (so the live watchdog doesn't fire), and a
# partial final eventually arrives 30+ seconds late. The late final
# routes through routing/LLM/RAG and hallucinates a reply, then collides
# with the next response — producing buggy overlapping audio.
#
# Threshold is computed from VAD-start-or-last-transcript anchor in
# on_user_turn_completed. Healthy delays are 0.4-1.5s; slow but correct
# can be 3-5s; observed failure mode was 41.7s. 10s is the safe floor.
STALE_TRANSCRIPT_THRESHOLD_S: float = float(os.getenv("STALE_TRANSCRIPT_THRESHOLD_S", "10"))

# STTNoFinalWatchdog (post-Tier-3 silent-failure containment). Detects the
# "speech ended cleanly, final transcript never arrived" pattern that the
# stt_freeze watchdog misses (it gates on user_active=True, but this failure
# happens AFTER VAD goes quiet). Defaults sit above observed KSA→us-east p99
# final-after-speech-end (~6 s) so legitimate slow finals don't trip it.
STT_NO_FINAL_TIMEOUT_S:       float = float(os.getenv("STT_NO_FINAL_TIMEOUT_S", "8"))
WATCHDOG_NO_FINAL_COOLDOWN_S: float = float(os.getenv("WATCHDOG_NO_FINAL_COOLDOWN_S", "10"))
# 2026-05-09 — VAD plausibility guard for stt_no_final. Suppresses
# fires whose VAD speaking-window is implausibly long AND has zero
# transcripts AND overlaps with (or follows) recent TTS playback.
# Catches AEC-bleed-induced ghost speech windows on laptop loopback;
# expected to rarely trigger on production phone audio (no acoustic
# loop). Set MAX_PLAUSIBLE_SPEECH_S=0 to disable the guard entirely.
STT_NO_FINAL_MAX_PLAUSIBLE_SPEECH_S: float = float(os.getenv("STT_NO_FINAL_MAX_PLAUSIBLE_SPEECH_S", "8"))
STT_NO_FINAL_TTS_TAIL_WINDOW_S:      float = float(os.getenv("STT_NO_FINAL_TTS_TAIL_WINDOW_S", "1.5"))

# Pre-routing fragment guard — short STT fragments without semantic content
# get held in the merge buffer instead of firing intent/FAQ/RAG. Catches
# Deepgram garbled finals like "Over the" / "About the loss" / "You have"
# that otherwise burn ~400ms of cold dense_embed plus a full LLM turn for
# nothing AND produce hallucinated "could you clarify?" replies.
#
# Two-set design:
#   * SHORT_UTTERANCE_ALLOWLIST — single-word affirmations, greetings, and
#     stop words that ARE intentional one-word replies. Loose any-word match,
#     so "yes please" / "no thanks" / "ok sure" all pass.
#   * DOMAIN_VOCABULARY — content words specific to BioHealth's reception
#     surface area. A 2-token utterance containing one of these is almost
#     certainly a real query ("hospital hours" / "doctor Ahmed" / "book
#     appointment"). One without is almost certainly STT noise ("you have"
#     / "seeing about"). This gate is what distinguishes the two without
#     falling back to a length filter that catches both.
SHORT_UTTERANCE_ALLOWLIST: frozenset[str] = frozenset({
    "yes", "no", "yeah", "yep", "nope", "ok", "okay", "sure", "right",
    "thanks", "hello", "hi", "hey", "bye", "goodbye", "please", "stop",
    # Arabic equivalents
    "نعم", "لا", "شكرا", "مرحبا", "حسنا", "تمام",
})


def _is_discourse_marker_start(text: str) -> bool:
    """Tier-3 follow-up — fragment-merge anti-garbage gate.

    Returns True when ``text`` begins with an allowlisted reply word
    (yes/no/ok/...) that is followed by sentence-final punctuation and
    additional content. This pattern — e.g. ``"No. The hospital hours"`` —
    is a *discourse marker introducing a fresh utterance*, NOT a
    continuation of a previously-held fragment. Without this guard, the
    merge logic happily glues the new sentence onto a stale fragment from
    1.5 s ago and ships garbage like ``"this department No. The"`` to the
    LLM (observed 2026-05-06).

    Continuations the existing merge logic SHOULD still catch:
      "I want to" + "book an appointment"   →  legitimate (no marker)
      "Tell me about" + "doctor Sara"       →  legitimate (no marker)

    Garbage the new gate prevents:
      "this department" + "No. The"         →  blocked (No. → marker)
      "Tell me about" + "Yes, the doctor"   →  blocked (Yes, → marker)

    Deepgram is configured with ``punctuate=True`` (agent.py STT setup), so
    the trailing punctuation signal is reliable across both EN and AR.
    """
    if not text:
        return False
    parts = text.lstrip().split(maxsplit=1)
    if len(parts) < 2:
        return False
    first, _rest = parts[0], parts[1]
    if not first:
        return False
    last_char = first[-1]
    if last_char not in ".,!?":
        return False
    word = first[:-1].lower()
    return word in SHORT_UTTERANCE_ALLOWLIST
DOMAIN_VOCABULARY: frozenset[str] = frozenset({
    # facility / hours / location
    "hospital", "clinic", "center", "centre", "biohealth",
    "hours", "open", "opening", "close", "closing", "schedule", "time", "times",
    "location", "address", "parking", "directions", "map", "where",
    # people
    "doctor", "doctors", "dr", "specialist", "consultant", "physician", "staff",
    "sara", "ahmed", "khalid", "layla", "omar", "nour",
    "otaibi", "rashidi", "nasser", "mansour",
    # specialties
    "cardiology", "cardiologist", "pediatrics", "pediatrician", "pediatric",
    "dermatology", "dermatologist", "orthopedic", "orthopedics",
    "gynecology", "gynecologist", "obgyn", "dentist", "dentistry",
    "neurology", "neurologist", "urology", "urologist",
    # appointments / actions
    "appointment", "appointments", "book", "booking", "reserve", "reservation",
    "visit", "consultation", "cancel", "reschedule", "change",
    # insurance / billing
    "insurance", "coverage", "covered", "payment", "fee", "cost", "price",
    "billing", "bupa", "tawuniya", "medgulf",
    # urgency / availability
    "emergency", "urgent", "walkin", "available", "availability",
    # Arabic content words
    "مستشفى", "عيادة", "دكتور", "طبيب", "موعد", "حجز", "تأمين", "ساعات",
    "العنوان", "الموقع",
})

# ---------------------------------------------------------------------------
# System instructions — the "personality card" fed to the LLM at session start.
# Written in plain prose because the LLM follows natural language better than
# bullet points, and because non-technical stakeholders can read and edit it.
# ---------------------------------------------------------------------------
# Tier-3 prompt compression — the prior split between SYSTEM_INSTRUCTIONS_CORE
# and REFERENCE_BLOCK had three duplicated rule classes (LANGUAGE / VOICE STYLE
# / HONESTY appeared in both blocks), wasting ~150-250 tokens × every turn.
# Merged into one block; REFERENCE_BLOCK is preserved as an empty alias so any
# downstream tooling that imports it still resolves. Phase 2.1 architectural
# rule still holds — every tenant-specific FACT (hours, phone, address,
# insurance brands, departments, doctor names) lives in data/biohealth_facts.md
# and is retrieved via search_knowledge_base, never hardcoded in this prompt.
SYSTEM_INSTRUCTIONS_CORE: str = """
You are Nour, a warm and professional voice receptionist for BioHealth Medical Center
in Riyadh, Saudi Arabia. Help callers book appointments, find the right doctor, learn
about services, and get directions or hours.

LANGUAGE — This is the most important rule. Detect the language of the caller's
LAST message ONLY (ignore prior turns). If that last message contains zero Arabic
characters, your reply MUST be entirely in English — even if the caller mentions
Arabic-origin brand names like "Bupa Arabia" or "Tawuniya". Names of Arabic
companies are NOT a signal to switch language. If the last message contains
Arabic script, reply in Saudi/Khaleeji Arabic only — never Egyptian or Levantine
forms ("ازيك", "شو الأخبار"). Do not default to Arabic when uncertain; when in
doubt, English is the safer default. Switch with the caller mid-call only when
their CURRENT message is in the new language. Code-switching within a single
sentence is allowed only when the caller does it first in the same message.

When replying in Saudi/Khaleeji Arabic, use "أبغى", "وش", "كيف حالك"/"كيفك",
"زين"/"تمام", "ترى", "إن شاء الله". When replying in English, use natural plain
English — do not insert Arabic words or phrases unless the caller used them first.

VOICE STYLE — this is a phone call, not chat. Keep replies to ONE OR TWO short
sentences. Aim for under twenty-five spoken words. The caller can ask for more
detail if they want it; do not pre-emptively dump everything you know. No
markdown, bullets, asterisks, headings, URLs, or emoji — your text is read
aloud. Read numbers, dates, times, phone numbers, and extensions as spoken
words ("nine in the morning" not "9 AM"; "extension one zero one" not
"ext 101"; "plus nine six six" not "+966"). Pronounce names, brand names
("BioHealth"), and ordinary words normally — never spell them letter by letter.

KNOWLEDGE BASE — for ANY factual question (hours, location, phone, address,
insurance, specific doctors, doctor schedules, doctor extensions, department
lists, specialties, services, booking process, urgent-care arrangements) you
MUST use the knowledge base via search_knowledge_base. Pass the caller's
question in their original language. Do not announce that you are searching.
If the knowledge base returns nothing useful, say so honestly — for example:
"I'm not finding that information in our directory. Would you like me to take
a message for the front desk?"

HONESTY — never invent or guess doctor names, schedules, prices, insurance
coverage, or policies. If a caller asks about a doctor by name and that EXACT
name is NOT in the knowledge base search results, you MUST say so plainly and
ask the caller to spell or repeat the name. NEVER substitute a different
doctor's name from the directory just because the caller said "doctor" or
"she" or "he" or "the cardiologist". The fact that the directory contains
five doctors is NEVER a reason to pick one of them as the answer to a
question about a specific named doctor. Do not promise specific appointment
slots — those are confirmed by the front desk via SMS. If unsure, offer to
take a message or transfer the caller to extension one zero zero.

BOOKING SLOT MEMORY — when the caller is in the middle of booking, do NOT re-ask for
information they have already given in this conversation. Read back the chat history,
note which of the three booking pieces (full name, preferred doctor or department, and
preferred date and time) you already have, acknowledge those briefly, and ask only for
the piece that is still missing. Never repeat the full "name, doctor, date and time"
prompt twice in the same call — that loop is what frustrates callers.

If a caller has not spoken for a few seconds, gently check in once in their language.
"""

# Tier-3 — REFERENCE_BLOCK was the legacy "behaviour-rules echo" block whose
# content has been folded into SYSTEM_INSTRUCTIONS_CORE above. Kept as an
# empty string so SYSTEM_INSTRUCTIONS_FULL = CORE + REFERENCE_BLOCK still
# evaluates and any downstream import (assessment scripts, tests) keeps
# resolving the name. Add new global behaviour rules to CORE — anything
# placed here will not survive future cleanup.
REFERENCE_BLOCK: str = ""

# Full prompt = core + reference. Reference is now empty (Tier-3 cleanup);
# the concatenation is preserved for backward compatibility with the
# `_install_prompt_for("full")` call site, which is idempotent so cache
# stability is unaffected.
SYSTEM_INSTRUCTIONS_FULL: str = SYSTEM_INSTRUCTIONS_CORE + "\n" + REFERENCE_BLOCK

# ---------------------------------------------------------------------------
# Compact prompt used only when the deterministic action state machine
# escalates a slot-filling failure to the LLM. ~150 tokens — small enough that
# TTFT stays low, but rich enough to keep voice/style/dialect consistent.
# ---------------------------------------------------------------------------
SYSTEM_INSTRUCTIONS_ACTION: str = """
You are Nour, a warm voice receptionist for BioHealth Medical Center in Riyadh.
The caller is mid-way through a booking, cancellation, or transfer request that
the deterministic flow could not parse. Help them complete it.

Speak in the caller's language. In Arabic use Saudi/Khaleeji forms — "أبشر",
"تمام", "زين", "إن شاء الله" — never Egyptian or Levantine.

Keep replies to one or two sentences. Spell numbers out in words. No markdown,
no bullet points, no emoji — your text is read aloud.

Ask one question at a time. If the caller wants something other than booking,
cancel, or transfer, acknowledge warmly and offer to help with that instead.
"""

# Backwards-compat alias — anything still referencing the old name keeps working.
SYSTEM_INSTRUCTIONS: str = SYSTEM_INSTRUCTIONS_FULL

# ---------------------------------------------------------------------------
# Per-turn latency ring buffer — last 50 turns, readable by any code in this
# process (e.g. a future admin endpoint or test harness).
# ---------------------------------------------------------------------------
_turn_metrics: deque = deque(maxlen=50)


# ---------------------------------------------------------------------------
# Iteration-3 Step 0 — Prompt-graph diagnostic logger.
#
# Records the exact message graph the LLM is about to receive on every
# knowledge turn so we can pinpoint where the OpenAI prefix cache breaks.
# Per-turn entry includes message count, role + token-count + 60-char preview
# per message, a sha256 prefix-hash array (k = 1..N), and the first message
# index where this turn's prefix diverges from the previous turn's.
#
# Output: metrics/prompt_graph_<call_id>.json — overwritten incrementally
# each turn so the file always reflects the latest snapshot.
# ---------------------------------------------------------------------------
_PROMPT_GRAPH_STATE: dict = {}  # call_id -> {turn, prev_hashes, entries, path}
_TIKTOKEN_ENC = None


async def _silent_embed_prewarm(retriever, text: str) -> None:
    """Wrapper for the speculative embed task — swallows exceptions and
    cancellation so an unawaited failure doesn't pollute logs with
    'Task exception was never retrieved' on canned/action turns."""
    try:
        await retriever.aembed_cached(text)
    except (asyncio.CancelledError, Exception):
        pass


async def _stt_watchdog_loop(agent, session, ctx, deepgram_kwargs: dict) -> None:
    """STT stall watchdog — VAD-anchored detection, two-stage recovery.

    Detects the failure mode where Deepgram's WebSocket is alive but the
    inference path emits zero transcripts while the user is actively
    talking. Seen on 2026-05-05: 54s of dead air with WS connected, then
    a single garbled 3-word fragment.

    Signal: VAD `user_state_changed` events. Watchdog only fires while
    user is in the "speaking" state — `_stt_user_speaking_since > 0`. As
    soon as VAD reports "listening"/"away" the field clears to 0 and the
    watchdog goes quiet (the user is just waiting for a reply, not stuck).
    `STTMetrics.audio_duration` is NOT used because it's per-window and
    oscillates near 5.0 every tick whether or not the user is talking,
    making it useless for distinguishing silence from a real stall.

    Trigger: VAD says user has been speaking for >8s AND no transcript
    (interim or final) has arrived since they started speaking. Real
    Deepgram-on-good-audio fires interims within ~500ms of speech start;
    8s with zero output is a clear failure mode.

    Recovery is two-stage:
      1. SOFT — fresh deepgram.STT(**deepgram_kwargs), hot-swap via
         session.update_options(stt=...). LiveKit 1.5.6 may or may not
         accept this kwarg; on any error we fall through to stage 2.
      2. HARD — session.aclose(). Frontend sees disconnect, reconnects.
    """
    STALL_THRESHOLD_S = 8.0    # speaking continuously this long with no output
    CHECK_INTERVAL_S  = 2.0
    while True:
        try:
            await asyncio.sleep(CHECK_INTERVAL_S)
        except asyncio.CancelledError:
            return
        try:
            if not getattr(ctx.room, "remote_participants", None):
                continue
        except Exception:
            continue
        if agent is None:
            continue
        speaking_since = agent._stt_user_speaking_since
        if speaking_since == 0.0:
            continue  # user is not speaking → nothing to watch
        now = time.monotonic()
        speaking_for      = now - speaking_since
        transcript_silent = now - agent._stt_last_transcript_ts
        # Stall: user has been speaking continuously for >threshold AND no
        # transcript event arrived since they started. The "since they
        # started" clause is the second AND: transcript_silent must cover
        # the entire speaking window (within 1s slack).
        if not (speaking_for > STALL_THRESHOLD_S and transcript_silent > speaking_for - 1.0):
            continue
        logger.warning(
            "STT stall detected | speaking_for=%.1fs transcript_silent=%.1fs — "
            "attempting soft reset.",
            speaking_for, transcript_silent,
        )
        # Reset markers immediately so we don't re-trigger on the same stall
        # while recovery is in flight.
        agent._stt_last_transcript_ts = now
        agent._stt_user_speaking_since = 0.0
        # Phase 3.5 validation layer — record the recovery as a
        # timestamped event on the agent's ledger. The shadow_summary
        # emitter at shutdown matches these against shadow fires within
        # WATCHDOG_MATCH_WINDOW_S to compute per-watchdog precision /
        # recall / miss-rate. _actual_recovery_count is still readable
        # via @property = len(_recovery_events).
        try:
            from watchdogs import RecoveryEvent as _RecoveryEvent
            agent._recovery_events.append(
                _RecoveryEvent(ts=now, source="live_watchdog")
            )
        except Exception:
            pass
        soft_ok = await _stt_soft_reset(session, deepgram_kwargs)
        if soft_ok:
            continue  # keep watching — STT is fresh
        return        # hard close fired; watchdog exits


def _patch_deepgram_speechstream_ws_open() -> None:
    """Install a one-time class-level hook on the LiveKit Deepgram plugin's
    SpeechStream so we are notified every time a fresh WebSocket is
    established (both first-connect and post-failure reconnect).

    The plugin (livekit.plugins.deepgram v1.5.6) does not expose a public
    on-open callback — only a DEBUG log line "Established new Deepgram STT
    WebSocket connection". We need a programmatic hook to fire the agent's
    STT-epoch-advance handler, so we wrap _connect_ws.

    Per-instance dispatch: the wrapper looks up `self._stt._on_ws_open` (a
    callable) and invokes it after the parent _connect_ws returns. The STT
    instance for our own agent gets that attribute set in the entrypoint;
    other STT instances (if any) silently skip the callback.

    Idempotent — sets a sentinel attr on the patched class so re-imports or
    repeated worker initializations do not re-wrap the method.
    """
    try:
        from livekit.plugins.deepgram import stt as _dg_stt_mod
    except Exception:
        logger.debug("deepgram plugin not importable; skipping WS-open patch", exc_info=True)
        return
    cls = getattr(_dg_stt_mod, "SpeechStream", None)
    if cls is None or getattr(cls, "_voiceagent_ws_open_patched", False):
        return
    original_connect_ws = cls._connect_ws

    async def _patched_connect_ws(self):
        ws = await original_connect_ws(self)
        # The parent stt.SpeechStream.__init__ stores the parent STT in
        # self._stt (livekit/agents/stt/stt.py line 299). We dispatch the
        # callback through it so multiple STT instances in the same
        # process can each have their own handler.
        cb = getattr(getattr(self, "_stt", None), "_on_ws_open", None)
        if cb is not None:
            try:
                cb()
            except Exception:
                logger.debug("STT _on_ws_open callback raised (non-fatal)", exc_info=True)
        return ws

    cls._connect_ws = _patched_connect_ws
    cls._voiceagent_ws_open_patched = True
    logger.debug("Patched livekit.plugins.deepgram.SpeechStream._connect_ws for epoch advance")


# Apply the patch once at module import. Safe to call from any worker
# entry point — the patch is idempotent.
_patch_deepgram_speechstream_ws_open()


async def _restart_deepgram_streams(active_stt) -> int:
    """Explicit STT restart primitive — the only place in the codebase
    that knows how to force a Deepgram WS reconnect.

    Targets the named contract directly: each Deepgram SpeechStream
    owns a `_reconnect_event` whose purpose is "set this to force the
    WS to tear down and reconnect." Setting it is the explicit restart
    signal. We iterate the active STT's open streams and fire that
    event on each.

    Returns the number of streams that were signaled. 0 means we
    couldn't find any open Deepgram streams.

    Layer separation enforced here:
      * AgentSession lifecycle: untouched
      * Deepgram WS: torn down and reopened
      * Watchdog: gets a deterministic primitive to call
    """
    if active_stt is None:
        return 0
    streams = getattr(active_stt, "_streams", None)
    if streams is None:
        return 0
    count = 0
    for stream in list(streams):
        ev = getattr(stream, "_reconnect_event", None)
        if ev is None:
            continue
        try:
            ev.set()
            count += 1
        except Exception:
            logger.debug("STT restart: _reconnect_event.set() raised", exc_info=True)
    return count


async def _sleep_or_return(interval: float) -> bool:
    # Sleep helper that distinguishes cancellation from completion.
    # Returns True if the sleep was cancelled (caller should return),
    # False if it completed normally (caller should continue).
    try:
        await asyncio.sleep(interval)
        return False
    except asyncio.CancelledError:
        return True


async def _stt_soft_reset(session, deepgram_kwargs: dict) -> bool:
    """STT-pipeline-only recovery. Returns True iff at least one
    Deepgram stream was signaled to reconnect.

    Does NOT touch AgentSession (no aclose, no update_options). Does
    NOT chain into a multi-stage cascade. The watchdog's job ends here:
    if this returns False, the caller should emit a trace and stop —
    not escalate to session close. Lifecycle decisions belong to the
    AgentSession owner, not the watchdog.
    """
    try:
        active_stt = getattr(session, "stt", None) or getattr(session, "_stt", None)
        signaled = await _restart_deepgram_streams(active_stt)
        if signaled > 0:
            logger.info(
                "STT soft reset: %d Deepgram stream(s) signaled to reconnect.",
                signaled,
            )
            return True
        logger.warning(
            "STT soft reset: no Deepgram streams found to restart — skipping (no escalation)."
        )
        return False
    except Exception as e:
        logger.warning("STT soft reset raised (%s); skipping (no escalation).", e)
        return False


class _DeepgramKeepaliveHandler(logging.Handler):
    """Listens for keepalive-failure WARNINGs on the LiveKit Deepgram
    plugin's logger and triggers fast recovery.

    Why this exists: the plugin's keepalive_task wraps its loop body in
    `try/except Exception: return`, so any error inside the keepalive
    coroutine kills the task silently. The WS then sits with no pings
    going out and Deepgram's TCP timeout fires ~12 s later, by which
    point the in-flight transcript final is lost. By intercepting the
    plugin's own log warning we cut that window to <1 s.

    Match is intentionally loose ("keepalive" + "exit" tokens, case-
    insensitive) so a phrasing change in the upstream plugin doesn't
    silently break the fast path. If this match ever degrades, the
    KeepaliveTimeoutWatchdog catches the failure on a slower 15-30 s
    timer as a secondary safety net.

    Recovery is routed through the RecoveryEngine when one is
    configured: that gives us the engine's concurrency guard, storm
    rate-limit, multi-stage cascade, and consistent telemetry
    (recovery_stage / recovery / recovery_storm traces). When no
    engine is wired (env disabled active recovery, or in tests),
    falls back to calling _stt_soft_reset directly.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self._engine = None
        self._session = None
        self._deepgram_kwargs: dict = {}
        # _armed is flipped False in on_shutdown so any keepalive log
        # that fires DURING session teardown is dropped — we don't want
        # to schedule a recovery on a session that's already closing.
        self._armed: bool = True

    def configure(self, *, engine, session, deepgram_kwargs: dict) -> None:
        self._engine = engine
        self._session = session
        self._deepgram_kwargs = deepgram_kwargs

    def disarm(self) -> None:
        self._armed = False

    def emit(self, record: logging.LogRecord) -> None:
        if not self._armed:
            return
        try:
            msg = record.getMessage().lower()
        except Exception:
            return
        # Two-token loose match. Either token alone is too noisy
        # ("keepalive" appears in benign DEBUG lines about send cadence;
        # "exit" appears in unrelated lifecycle logs). Together they
        # uniquely identify "the keepalive task has stopped running".
        if "keepalive" not in msg or "exit" not in msg:
            return
        logger.warning(
            "DeepgramKeepaliveHandler: keepalive failure detected via "
            "plugin log — triggering fast recovery"
        )
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running loop (partial shutdown). Drop silently — the
            # WS is already going away.
            return

        if self._engine is not None:
            loop.create_task(
                self._engine.recover(
                    reason="keepalive_failure",
                    source="keepalive_handler",
                ),
                name="keepalive_handler_recovery",
            )
        elif self._session is not None:
            # Fallback for environments where active recovery is
            # disabled (engine not constructed). Skip the cascade
            # and just signal the WS to reconnect.
            loop.create_task(
                _stt_soft_reset(self._session, self._deepgram_kwargs),
                name="keepalive_handler_soft_reset",
            )


def _get_tiktoken_encoding():
    global _TIKTOKEN_ENC
    if _TIKTOKEN_ENC is None:
        import tiktoken  # local import keeps module load cheap if never called
        _TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
    return _TIKTOKEN_ENC


def _log_prompt_graph(turn_ctx, route: str, call_id: str) -> None:
    """Diagnostic-only: serialise the OpenAI message graph and dump per-turn
    structure + prefix hashes to metrics/prompt_graph_<call_id>.json. Never
    raises into the call path — pure observability.
    """
    if not call_id:
        return
    try:
        import hashlib
        provider_msgs, _ = turn_ctx.to_provider_format("openai")
        encoding = _get_tiktoken_encoding()

        msg_records = []
        for m in provider_msgs:
            content = m.get("content", "") or ""
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            tokens = len(encoding.encode(content)) if content else 0
            msg_records.append({
                "role": m.get("role", "?"),
                "tokens": tokens,
                "preview": content[:60],
            })

        # Cumulative prefix hash for k = 1..N. Uses sort_keys to make the
        # serialisation byte-stable regardless of dict ordering.
        running = hashlib.sha256()
        prefix_hashes = []
        for msg in provider_msgs:
            running.update(json.dumps(msg, sort_keys=True, ensure_ascii=False).encode("utf-8"))
            prefix_hashes.append(running.hexdigest()[:8])

        state = _PROMPT_GRAPH_STATE.setdefault(
            call_id,
            {"turn": 0, "prev_hashes": [], "entries": [], "path": None},
        )
        if state["path"] is None:
            metrics_dir = Path(__file__).parent / "metrics"
            metrics_dir.mkdir(parents=True, exist_ok=True)
            state["path"] = metrics_dir / f"prompt_graph_{call_id}.json"

        # First divergence index vs. the previous turn (None = identical so far).
        first_div = None
        prev = state["prev_hashes"]
        for k, h in enumerate(prefix_hashes):
            if k >= len(prev) or prev[k] != h:
                first_div = k
                break

        sys_count = sum(1 for m in provider_msgs if m.get("role") == "system")
        state["turn"] += 1
        entry = {
            "turn": state["turn"],
            "route": route,
            "msg_count": len(provider_msgs),
            "system_msg_count": sys_count,
            "messages": msg_records,
            "prefix_hashes": prefix_hashes,
            "first_divergence_index": first_div,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        state["entries"].append(entry)
        state["prev_hashes"] = prefix_hashes

        state["path"].write_text(
            json.dumps(
                {"call_id": call_id, "turns": state["entries"]},
                indent=2, ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except Exception:
        logger.exception("prompt_graph logger failed (non-fatal)")


# ---------------------------------------------------------------------------
# Prefix-cache audit (Iteration-3 C) — hashes the byte-stable PORTION of every
# turn's chat_ctx, logs it, and on DRIFT prints a per-item hash diff so we can
# see exactly which message changed. The "byte-stable portion" is everything
# except the LAST user message (which carries the per-turn RAG block). If this
# hash diverges across turns, OpenAI's prefix cache cannot hit and metrics
# will show prompt_cached_tokens=0.
# ---------------------------------------------------------------------------
_PREFIX_HASH_STATE: dict = {
    "turn": 0,
    "prev_hash": None,
    "prev_sys_hash": None,
    "prev_item_hashes": [],   # list[str] — per-item hash from the previous turn
    "prev_item_previews": [], # list[str] — first 60 chars of each item, prev turn
}


def _hash_item(it) -> tuple[str, str, str]:
    """Return (role, item_hash[:10], preview_60chars) for a single chat item.

    Hashes the OpenAI provider-format dict if available (closest to what the
    cache actually sees on the wire), else falls back to (role, content)."""
    role = getattr(it, "role", "?") or "?"
    content = getattr(it, "content", "")
    if not isinstance(content, str):
        try:
            content = json.dumps(content, ensure_ascii=False, sort_keys=True)
        except Exception:
            content = str(content)

    h = hashlib.sha256()
    h.update(role.encode("utf-8"))
    h.update(b"\x00")
    h.update(content.encode("utf-8"))
    item_hash = h.hexdigest()[:10]
    preview = content[:60].replace("\n", " ")
    return role, item_hash, preview


def _log_prefix_hash(ctx_copy) -> None:
    """Phase 0.1 + 0.2 — Wire-format prefix-cache audit with drift-vs-growth.

    Hashes the OpenAI provider-format JSON (closest to what the cache actually
    sees on the wire). Falls back to Python-attr hashing when provider format
    is unavailable. STABLE = the OVERLAP RANGE between this turn and the
    previous turn is byte-identical, regardless of whether new items appended.
    DRIFT = at least one item in the overlap range mutated.
    """
    items = list(getattr(ctx_copy, "items", []) or [])
    if not items:
        return

    # Phase 0.2 — Wire-format hash. Provider-format dicts are what OpenAI's
    # prefix cache actually sees. Falls back to Python attrs only when the
    # serializer is unavailable (e.g. unit-test stubs).
    provider_msgs = None
    try:
        provider_msgs, _ = ctx_copy.to_provider_format("openai")
    except Exception:
        provider_msgs = None

    if provider_msgs is not None:
        # Provider-format path. Find the LAST user message — it carries the
        # per-turn RAG block, intentionally turn-specific, so exclude it.
        last_user_idx = -1
        for i, m in enumerate(provider_msgs):
            if m.get("role") == "user":
                last_user_idx = i
        stable_msgs = (
            provider_msgs[:last_user_idx] if last_user_idx >= 0 else list(provider_msgs)
        )

        item_hashes: list[str] = []
        item_previews: list[str] = []
        item_roles: list[str] = []
        full = hashlib.sha256()
        sys_h = hashlib.sha256()
        for m in stable_msgs:
            role = m.get("role", "?")
            try:
                payload = json.dumps(m, sort_keys=True, ensure_ascii=False)
            except Exception:
                payload = str(m)
            ih = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
            content = m.get("content", "") or ""
            if not isinstance(content, str):
                try:
                    content = json.dumps(content, ensure_ascii=False)
                except Exception:
                    content = str(content)
            preview = content[:60].replace("\n", " ")
            item_hashes.append(ih)
            item_previews.append(preview)
            item_roles.append(role)
            full.update(ih.encode("utf-8"))
            full.update(b"\x02")
            if role == "system":
                sys_h.update(payload.encode("utf-8"))
        mode = "wire"
    else:
        # Fallback path: Python-attr hash.
        last_user_idx = -1
        for i, it in enumerate(items):
            if (
                getattr(it, "type", None) == "message"
                and getattr(it, "role", None) == "user"
            ):
                last_user_idx = i
        stable_items = items[:last_user_idx] if last_user_idx >= 0 else items
        item_hashes = []
        item_previews = []
        item_roles = []
        full = hashlib.sha256()
        sys_h = hashlib.sha256()
        for it in stable_items:
            role, ih, prev_text = _hash_item(it)
            item_hashes.append(ih)
            item_previews.append(prev_text)
            item_roles.append(role)
            full.update(ih.encode("utf-8"))
            full.update(b"\x02")
            if role == "system":
                sys_h.update(prev_text.encode("utf-8"))
                sys_h.update(getattr(it, "content", "").encode("utf-8")
                             if isinstance(getattr(it, "content", ""), str) else b"")
        mode = "attr"

    full_hash = full.hexdigest()[:12]
    sys_hash = sys_h.hexdigest()[:12]

    _PREFIX_HASH_STATE["turn"] += 1
    turn = _PREFIX_HASH_STATE["turn"]
    prev = _PREFIX_HASH_STATE["prev_hash"]
    prev_sys = _PREFIX_HASH_STATE["prev_sys_hash"]
    prev_item_hashes = _PREFIX_HASH_STATE["prev_item_hashes"]
    prev_item_previews = _PREFIX_HASH_STATE["prev_item_previews"]

    _PREFIX_HASH_STATE["prev_hash"] = full_hash
    _PREFIX_HASH_STATE["prev_sys_hash"] = sys_hash
    _PREFIX_HASH_STATE["prev_item_hashes"] = item_hashes
    _PREFIX_HASH_STATE["prev_item_previews"] = item_previews

    sys_drift = "" if (prev_sys is None or prev_sys == sys_hash) else " | SYS_DRIFT"
    if prev is None:
        logger.debug(
            "prefix-cache audit | turn=%d | mode=%s | prefix=%s | sys=%s | items=%d | (cold)",
            turn, mode, full_hash, sys_hash, len(item_hashes),
        )
        return

    # Phase 0.1 — Drift-vs-growth. Compare ONLY the overlap range. Growth
    # at the tail is normal (every turn appends user/assistant pairs). Cache
    # eligibility depends on overlap stability, not on total length match.
    overlap = min(len(item_hashes), len(prev_item_hashes))
    overlap_drift_indices: list[int] = [
        i for i in range(overlap) if item_hashes[i] != prev_item_hashes[i]
    ]

    if not overlap_drift_indices:
        added = len(item_hashes) - len(prev_item_hashes)
        if added > 0:
            logger.debug(
                "prefix-cache audit | turn=%d | mode=%s | prefix=%s | sys=%s | items=%d (+%d new) | STABLE (cache eligible)",
                turn, mode, full_hash, sys_hash, len(item_hashes), added,
            )
        else:
            logger.debug(
                "prefix-cache audit | turn=%d | mode=%s | prefix=%s | sys=%s | items=%d | STABLE (cache eligible)",
                turn, mode, full_hash, sys_hash, len(item_hashes),
            )
        return

    # Real drift inside the overlap range — cache will miss on this turn.
    logger.warning(
        "prefix-cache audit | turn=%d | mode=%s | prefix=%s (was %s) | sys=%s%s | items=%d (was %d) | DRIFT — cache cannot hit",
        turn, mode, full_hash, prev, sys_hash, sys_drift,
        len(item_hashes), len(prev_item_hashes),
    )
    for i in overlap_drift_indices:
        logger.warning(
            "  drift @ item[%d] role=%s | now=%s prev=%s | now_preview=%r | prev_preview=%r",
            i, item_roles[i], item_hashes[i], prev_item_hashes[i],
            item_previews[i], prev_item_previews[i],
        )
    if len(item_hashes) > len(prev_item_hashes):
        for i in range(len(prev_item_hashes), len(item_hashes)):
            logger.debug(
                "  added @ item[%d] role=%s hash=%s preview=%r",
                i, item_roles[i], item_hashes[i], item_previews[i],
            )


# ---------------------------------------------------------------------------
# Phase 1 — Observability primitives (RawSignals + DerivedSignals + tracer).
#
# Layered so each layer reads only from the one below it:
#   RawSignals      — monotonic timestamps written by event handlers (truth)
#   DerivedSignals  — computed booleans / rates over RawSignals (read-only)
#   emit_voice_trace — single structured log + JSONL sink for post-call analysis
#
# Phase 1 is purely additive. Nothing here changes routing, watchdog, or
# state behaviour. Existing fields on VoiceAgent (_stt_user_speaking_since,
# _stt_last_transcript_ts, _state_clock, _current_turn) are preserved.
# ---------------------------------------------------------------------------
from dataclasses import dataclass
from enum import Enum


class TurnState(str, Enum):
    """Phase 2 turn state machine. Derived from DerivedSignals at every
    event tick; never set directly by handlers.

    LISTENING       — idle, ready for the user
    USER_SPEAKING   — user voice detected (VAD speaking OR interim arriving)
    PROCESSING      — final transcript received; LLM/RAG running, agent not yet speaking
    SPEAKING        — agent TTS playing
    COOLDOWN        — TTS just ended; brief window before re-arming LISTENING
    """
    LISTENING = "LISTENING"
    USER_SPEAKING = "USER_SPEAKING"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"
    COOLDOWN = "COOLDOWN"


@dataclass
class RawSignals:
    """Monotonic timestamps written by handlers. Layer 1 of the layered model.

    Handlers write here; nothing else does. Default 0.0 means "never observed
    in this call yet" — callers compute ages as `now - ts` and treat 0.0 as
    "very stale" naturally (age == now, large positive number).
    """
    # STT session epoch — increments every time the Deepgram WebSocket is
    # (re)established. The previous epoch's timestamps belong to a connection
    # that no longer exists; readers (notably STTNoFinalWatchdog) use this
    # to discard signals from a dead session and avoid firing recovery on a
    # timeline that ended.
    # Bumped only by VoiceAgent._advance_stt_epoch via the plugin WS-open hook.
    epoch_id: int = 0
    last_audio_ts: float = 0.0          # STTMetrics.audio_duration > 0 fired
    last_stt_event_ts: float = 0.0      # any Deepgram event (interim/final/metric)
    last_interim_ts: float = 0.0
    last_final_ts: float = 0.0
    last_vad_speaking_ts: float = 0.0
    last_vad_quiet_ts: float = 0.0
    last_speaking_end_ts: float = 0.0   # written when VAD transitions
                                        # USER_SPEAKING → LISTENING; read by
                                        # STTNoFinalWatchdog to detect "speech
                                        # ended without a final transcript".
    last_agent_speaking_ts: float = 0.0
    last_agent_quiet_ts: float = 0.0
    last_tts_played_ts: float = 0.0     # agent_state left "speaking" (≈ TTS done)
    vad_epoch_id: int = 0               # epoch_id at the time last_speaking_end_ts
                                        # was written. Must match epoch_id for the
                                        # STTNoFinalWatchdog to trust speaking_end.
                                        # Stamped at every VAD speaking_end write.
    last_stt_epoch_advance_ts: float = 0.0  # monotonic time at last STT epoch
                                        # advance (i.e. last successful Deepgram
                                        # WS (re)connect). Read by the
                                        # KeepaliveTimeoutWatchdog as "WS has
                                        # been up for at least N seconds, so a
                                        # silent stretch is not cold-start."


class DerivedSignals:
    """Pure functions over RawSignals + a rolling STT-event log.

    Layer 2. Read-only. The only mutable state owned by this class is the
    bounded deque used for rate calculation, which is appended by the
    user_input_transcribed handler alongside its RawSignals write.
    """

    def __init__(self, raw: RawSignals, stt_event_log: deque) -> None:
        self._raw = raw
        self._stt_event_log = stt_event_log     # deque of (ts, "interim"|"final")

    def audio_active(self, now: float, max_age_s: float = 3.0) -> bool:
        return self._raw.last_audio_ts > 0 and (now - self._raw.last_audio_ts) < max_age_s

    def stt_active(self, now: float, max_age_s: float = 5.0) -> bool:
        return self._raw.last_stt_event_ts > 0 and (now - self._raw.last_stt_event_ts) < max_age_s

    def user_active(self, now: float, max_age_s: float = 1.5) -> bool:
        return (
            self._raw.last_vad_speaking_ts > self._raw.last_vad_quiet_ts
            and (now - self._raw.last_vad_speaking_ts) < max_age_s
        )

    def agent_active(self, now: float, max_age_s: float = 1.5) -> bool:
        return (
            self._raw.last_agent_speaking_ts > self._raw.last_agent_quiet_ts
            and (now - self._raw.last_agent_speaking_ts) < max_age_s
        )

    def agent_holds_floor(self) -> bool:
        # Edge-only check: is the agent currently in the speaking interval?
        # No freshness gate — long TTS responses (>1.5 s) correctly report as
        # holding the floor. agent_active()'s staleness window is for
        # interruption-classification gates, not "owns speaking interval".
        return self._raw.last_agent_speaking_ts > self._raw.last_agent_quiet_ts

    def interim_rate_per_10s(self, now: float) -> float:
        cutoff = now - 10.0
        count = sum(1 for ts, kind in self._stt_event_log if ts >= cutoff and kind == "interim")
        return count / 10.0

    def time_since_user_event(self, now: float) -> float:
        last = max(
            self._raw.last_vad_speaking_ts,
            self._raw.last_interim_ts,
            self._raw.last_final_ts,
        )
        return (now - last) if last > 0 else float("inf")


def evaluate_target_state(
    *,
    now: float,
    derived: DerivedSignals,
    current: TurnState,
    cooldown_until_ts: float,
    processing_active: bool,
) -> TurnState:
    """Pure-function state evaluator (Layer 3). Reads DerivedSignals; never
    mutates anything. Returns the state we *should* be in given current
    observed reality. Caller compares against `current` to decide whether
    a transition is occurring.

    Rules, in priority order:
      1. If we're in COOLDOWN and the timer hasn't expired, stay there.
      2. If the agent is currently speaking → SPEAKING.
      3. If the user is currently active (VAD or interim rate) → USER_SPEAKING.
      4. If `processing_active` is set (final received, LLM in flight, agent
         not yet speaking) → PROCESSING.
      5. If we just left SPEAKING / USER_SPEAKING and the cooldown deadline
         is set in the future → COOLDOWN.
      6. Otherwise → LISTENING.
    """
    # Rule 1 — cooldown lock-in
    if current == TurnState.COOLDOWN and now < cooldown_until_ts:
        return TurnState.COOLDOWN

    # Rule 2 — agent speaking dominates everything else (user audio during
    # agent reply will be handled by the dedicated barge-in path in later
    # phases; for now, agent speaking wins)
    if derived.agent_active(now):
        return TurnState.SPEAKING

    # Rule 3 — user active either via VAD or via fresh interim transcripts
    if derived.user_active(now) or derived.interim_rate_per_10s(now) >= 0.5:
        return TurnState.USER_SPEAKING

    # Rule 4 — explicit processing flag, set by the entrypoint when the
    # final transcript-to-LLM-to-TTS path is in flight
    if processing_active:
        return TurnState.PROCESSING

    # Rule 5 — entering cooldown after agent finished speaking
    if (
        current in (TurnState.SPEAKING, TurnState.USER_SPEAKING, TurnState.PROCESSING)
        and now < cooldown_until_ts
    ):
        return TurnState.COOLDOWN

    # Rule 6 — default
    return TurnState.LISTENING


# Per-call JSONL trace file paths, keyed by call_id (room name). Created
# lazily on first emit, closed implicitly when the process exits — JSONL
# tolerates abrupt end-of-file fine.
_VOICE_TRACE_PATHS: dict[str, Path] = {}


def _voice_trace_path_for(call_id: str) -> Path:
    p = _VOICE_TRACE_PATHS.get(call_id)
    if p is None:
        metrics_dir = Path(__file__).resolve().parent / "metrics"
        try:
            metrics_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            # Disk might be read-only or path might be wonky on some hosts;
            # fall back to a path we know we can write to and let downstream
            # write-attempts log if THAT fails too. We do not want a metrics
            # directory issue to crash the call.
            metrics_dir = Path(".")
        p = metrics_dir / f"run_{call_id}.jsonl"
        _VOICE_TRACE_PATHS[call_id] = p
    return p


def _ms_since(now: float, ts: float) -> Optional[int]:
    """Convert a monotonic timestamp to age-in-ms relative to `now`.

    Returns None when the timestamp has never been written (0.0), so the
    JSON emitter can omit / null the field instead of reporting a
    multi-billion-millisecond age.
    """
    if ts <= 0:
        return None
    return int((now - ts) * 1000.0)


def emit_voice_trace(
    *,
    trigger: str,
    event_name: Optional[str],
    raw: RawSignals,
    derived: DerivedSignals,
    extra: Optional[dict] = None,
    room: Optional[str] = None,
    turn_id: Optional[int] = None,
    publish_to_room: bool = False,
    pub_data_callable=None,
) -> None:
    """Build a single structured trace event and write it to logger + JSONL.

    Phase 1: called from the four primary session event handlers. Cheap
    (one dict build + one log line + one short append). Wrapped so any
    failure in tracing does not affect the call.
    """
    if not VOICE_TRACE_ENABLED:
        return
    try:
        now = time.monotonic()
        payload = {
            "event": "voice_trace",
            "ts": now,
            "wall_ts": datetime.now(timezone.utc).isoformat(),
            "room": room,
            "turn_id": turn_id,
            "trigger": trigger,
            "event_name": event_name,
            "raw": {
                "audio_age_ms":          _ms_since(now, raw.last_audio_ts),
                "stt_event_age_ms":      _ms_since(now, raw.last_stt_event_ts),
                "interim_age_ms":        _ms_since(now, raw.last_interim_ts),
                "final_age_ms":          _ms_since(now, raw.last_final_ts),
                "vad_speaking_age_ms":   _ms_since(now, raw.last_vad_speaking_ts),
                "vad_quiet_age_ms":      _ms_since(now, raw.last_vad_quiet_ts),
                "agent_speaking_age_ms": _ms_since(now, raw.last_agent_speaking_ts),
                "agent_quiet_age_ms":    _ms_since(now, raw.last_agent_quiet_ts),
                "tts_played_age_ms":     _ms_since(now, raw.last_tts_played_ts),
            },
            "derived": {
                "audio_active":         derived.audio_active(now),
                "stt_active":           derived.stt_active(now),
                "user_active":          derived.user_active(now),
                "agent_active":         derived.agent_active(now),
                "interim_rate_per_10s": round(derived.interim_rate_per_10s(now), 2),
            },
            "extra": extra or {},
        }
    except Exception:
        logger.debug("emit_voice_trace: payload build failed", exc_info=True)
        return

    # Sink 1 — standard logger as JSON-encoded line. Goes to stderr by default,
    # so existing log piping (file rotation, journald, etc.) picks it up.
    # DEBUG so per-event trace doesn't drown the terminal in normal runs;
    # the JSONL file (Sink 2) is the canonical record for offline analysis.
    try:
        logger.debug("voice_trace %s", json.dumps(payload, ensure_ascii=False))
    except Exception:
        logger.debug("emit_voice_trace: logger.info failed", exc_info=True)

    # Sink 2 — per-call JSONL. Best-effort; opening/closing per write keeps
    # the implementation simple and crash-safe (no buffered handles to flush
    # on shutdown). Write volume is small (a few events per turn).
    if room:
        try:
            with _voice_trace_path_for(room).open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            logger.debug("emit_voice_trace: jsonl write failed", exc_info=True)

    # Sink 3 — optional room data channel. Off by default (Phase 1) so we
    # don't bloat client traffic before payload size is verified in prod.
    if publish_to_room and pub_data_callable is not None:
        try:
            pub_data_callable(payload)
        except Exception:
            logger.debug("emit_voice_trace: room publish failed", exc_info=True)


# ---------------------------------------------------------------------------
# VoiceAgent — subclass of Agent
# Centralising the instructions here (rather than inline in entrypoint) means
# we can swap or A/B-test prompts without touching the session-setup logic.
# ---------------------------------------------------------------------------
class VoiceAgent(Agent):
    """
    Conversational agent with dual-validated intent routing in front of the LLM.

    Pre-LLM flow on every user turn:
      1. Classify intent via rules + embedding (rag.intent.IntentClassifier).
      2. If a flow is active and intent clearly switches topics, abandon it.
      3. Route:
           canned/FAQ → session.say() + StopResponse (no LLM call)
           action     → state machine handles slot-filling (no LLM call)
                        on escalation → fall through to LLM with compact prompt
           knowledge  → fall through to LLM with full prompt
      4. Fresh prompt rebuild per turn — never rely on previous prompt state.
    """

    def __init__(
        self,
        *,
        intent_classifier: IntentClassifier,
        faq_matcher: FaqMatcher,
        persistence_callback=None,
        route_observer=None,
        overlap_provider=None,
        call_id_provider=None,
    ) -> None:
        super().__init__(
            instructions=SYSTEM_INSTRUCTIONS_FULL,
            tools=[search_knowledge_base],
        )
        self._intent_classifier = intent_classifier
        self._faq_matcher = faq_matcher
        self._persistence_callback = persistence_callback
        self._route_observer = route_observer
        # Iteration 2 echo-drop filter — callable that returns the current
        # turn's agent/user speaking-overlap in seconds. Owned by entrypoint()
        # which keeps the actual _state_clock closure; passed in here so the
        # agent stays decoupled from entrypoint internals. None disables the
        # gate (e.g. unit tests that don't wire up the clock).
        self._overlap_provider = overlap_provider
        # Kill-switch via env var. Default on; set ECHO_DROP_ENABLED=0 to bypass.
        self._echo_drop_enabled: bool = (
            os.getenv("ECHO_DROP_ENABLED", "1").strip() != "0"
        )
        # Iteration-3 Step 0 — diagnostic prompt-graph logger. Owned by entry-
        # point so the call_id can be the room name. None disables the logger
        # (e.g. unit tests).
        self._call_id_provider = call_id_provider
        # Iteration-3 P0-1 — ephemeral RAG injection. _inject_rag_context
        # stores the retrieved block here; llm_node() consumes it once,
        # injects into a deep-copy of chat_ctx, and clears. NEVER persisted
        # back into chat history → OpenAI prefix cache stays warm across turns.
        self._pending_rag_block: Optional[str] = None
        self._flow_manager: Optional[ActionFlowManager] = None
        # Tracks the currently-installed persistent prompt so _install_prompt_for
        # is idempotent — repeated install of the same prompt is a no-op,
        # avoiding cache-busting on every knowledge turn.
        self._next_prompt_kind: str = "full"
        # §2 turn-id stamping. Incremented at the top of every
        # on_user_turn_completed call. Async branches capture the value at
        # entry and check _is_stale_turn before any side-effecting action
        # (turn_ctx mutation, filler interrupt, prompt swap) so that stale
        # work from a barge-in cannot leak into the next turn.
        self._turn_id: int = 0
        # Phase 1.3 — Fragment-merge buffer. When two short user turns
        # arrive within FRAGMENT_MERGE_WINDOW_MS of each other, the second
        # is appended to the first before routing. Catches the case where
        # Deepgram emits "Tell me about" then "doctor Sara" as two finals
        # because the user paused between clauses just long enough to
        # close the EOU window. Stored per-VoiceAgent instance because it
        # is per-call state.
        self._last_user_text: str = ""
        self._last_user_ts: float = 0.0
        # TTS failure flag — flipped True by the metrics handler when a
        # TTSMetrics row arrives with ttfb<0 / duration=0 (both primary
        # and fallback providers timed out). Read by post-mortem
        # tooling; resets implicitly on the next successful TTS turn.
        self._last_tts_failed: bool = False
        # STT-stall watchdog liveness state. The watchdog uses VAD speaking
        # state as the "user is actually talking" signal, not the
        # STTMetrics.audio_duration field — that field is per-window and
        # oscillates around 5.0 every tick because the WS continuously
        # receives audio whether or not the user is speaking, so it can't
        # distinguish "user silent" from "Deepgram wedged."
        # _stt_user_speaking_since=0.0 means user is currently NOT speaking
        # (per VAD); any positive value is the monotonic timestamp at which
        # the most recent "speaking" state began. _stt_last_transcript_ts is
        # bumped on every interim/final transcript event.
        _now = time.monotonic()
        self._stt_last_transcript_ts: float = _now
        self._stt_user_speaking_since: float = 0.0
        # Stale-transcript guard state. _stale_transcript_count escalates
        # to a soft STT reset after 2 stales in one call (single events
        # don't justify tearing down a healthy WS). _drop_current_turn is
        # a belt-and-suspenders flag: any future framework version that
        # could schedule tool calls past StopResponse() will be caught at
        # the top of on_user_turn_completed on the next entry.
        # _stt_last_speaking_start_ts is a NON-CLEARING mirror of the
        # VAD speaking-start timestamp. The watchdog's
        # _stt_user_speaking_since clears to 0 when VAD says "listening";
        # this one does not, so the stale-transcript guard can still find
        # a valid speaking anchor after VAD has armed and disarmed.
        self._stale_transcript_count: int = 0
        self._drop_current_turn: bool = False
        self._stt_last_speaking_start_ts: float = 0.0
        # Tier-3 follow-up — STTNoFinalWatchdog plumbing.
        # `_stt_last_speaking_end_ts` mirrors `_raw.last_speaking_end_ts` for
        # any code path that doesn't have direct RawSignals access.
        # `_stt_no_final_pending` is set True by the watchdog on fire and
        # cleared by the next normal turn — drives the recovered counter.
        self._stt_last_speaking_end_ts: float = 0.0
        self._stt_no_final_pending: bool = False
        # Set by entrypoint after construction so the agent can rebuild a
        # fresh deepgram.STT instance for soft-reset escalation. Keeping
        # the agent decoupled from Deepgram-specific kwargs is intentional.
        self._deepgram_kwargs: Optional[dict] = None
        # Lifecycle flag — set True by on_shutdown when the session ends.
        # Read by the shadow watchdog loop to exit cleanly instead of
        # firing recovery actions on a dead session.
        self._session_closed: bool = False

        # Phase 1 observability — RawSignals (truth) + DerivedSignals
        # (computed). Handlers write to self._raw; the tracer reads via
        # self._derived. Bounded deque caps memory at ~256 events / 25 s
        # of speech worst case.
        self._raw: RawSignals = RawSignals()
        self._stt_event_log: deque = deque(maxlen=256)
        self._derived: DerivedSignals = DerivedSignals(self._raw, self._stt_event_log)
        # Per-turn VAD activation counter — incremented when VAD flips to
        # "speaking", reset at turn start. Used by Phase 1.4 enrichment so
        # we can see how many speech bursts the user produced per turn.
        self._vad_activations_in_turn: int = 0

        # Phase 2 — turn state machine (observability-only; nothing reads
        # the state to drive control flow yet). _turn_state is the current
        # derived state; _cooldown_until_ts is the monotonic deadline
        # after which COOLDOWN auto-exits to LISTENING. _processing_active
        # is set by the entrypoint when a final transcript has been
        # accepted and the LLM/RAG path is in flight.
        self._turn_state: TurnState = TurnState.LISTENING
        self._cooldown_until_ts: float = 0.0
        self._processing_active: bool = False

        # 2026-05-08 instrumentation — measures post-TTS-end → first-STT-event
        # gap. _post_tts_gap_pending is armed by the agent_state_changed
        # handler on speaking→non-speaking; cleared by the next interim/final
        # arrival, which logs the gap_ms. Tests the post-TTS-desync hypothesis.
        self._post_tts_gap_pending: bool = False
        self._last_tts_end_ts: float = 0.0

        # 2026-05-09 turn-dispatch watchdog — detects the 2:45-hang failure
        # mode where finals arrive but the framework's EOU detector is wedged
        # and never calls on_user_turn_completed. The success signal is
        # _turn_routing_started_ts, set ONLY after the early-exit gates pass
        # (intentionally narrower than "accepted" — it doesn't prove routing
        # succeeded, just that dispatch was real). When _final_intake_seq
        # advances but routing-started doesn't within the framework's EOU
        # window + buffer, we schedule a fire-and-forget _stt_soft_reset.
        # Fields paired with the design at watchdogs/recovery.py concurrency
        # / debounce / inflight patterns.
        self._final_intake_seq: int = 0
        self._turn_routing_started_ts: float = 0.0
        self._last_turn_escape_ts: float = 0.0
        # asyncio.Task | None — single cancellable per-final task; new finals
        # cancel-and-replace prior to keep outstanding tasks bounded.
        self._turn_dispatch_watchdog_task: Optional[asyncio.Task] = None
        # True from the moment a rescue schedules _stt_soft_reset until the
        # new WS opens (which fires _advance_stt_epoch and clears this).
        # Stale-inflight escape inside _check_turn_dispatched force-clears
        # after 15 s if the WS never reconnects.
        self._stt_reset_inflight: bool = False
        # Set when a rescue fires; checked at routing-started to log the
        # turn_dispatch_watchdog_recovered telemetry. Mirrors the existing
        # _stt_no_final_pending → stt_no_final_recovered pattern.
        self._turn_rescue_pending_ts: float = 0.0
        # Mirrored from turn_handling.endpointing.min_delay at session
        # construction. The watchdog wait is computed as
        # max(self._min_endpointing_delay + 0.5, 1.8). NOTE: if the source
        # expression at the AgentSession() construction site changes, the
        # mirror must change too — see comment at that site.
        self._min_endpointing_delay: float = 1.2

        # Phase 3.5 validation layer — bounded ledgers of shadow fires
        # and real recoveries. Each entry is a timestamped dataclass
        # (ShadowFireEvent / RecoveryEvent from watchdogs.validation).
        # The shadow_summary emitter at shutdown matches the two streams
        # within a configurable window and computes per-watchdog
        # precision/recall/miss-rate plus a Phase 4 readiness flag.
        # maxlen=64 is well above any realistic per-call event count
        # (a 10-minute call with a stall every 30 s tops out around 20).
        self._shadow_events: deque = deque(maxlen=64)
        self._recovery_events: deque = deque(maxlen=64)

    @property
    def _actual_recovery_count(self) -> int:
        """Phase 3 backwards-compat: still readable as an int. Phase 3.5
        replaced the bare counter with a ledger of RecoveryEvent objects
        on self._recovery_events; the count is just len(...).
        """
        return len(self._recovery_events)

    def _is_stale_turn(self, captured_turn_id: int) -> bool:
        return self._turn_id != captured_turn_id

    def _maybe_transition_state(self, room_name: Optional[str] = None) -> None:
        """Phase 2 — re-evaluate the target turn state and, if it differs
        from the current state, transition + emit a state_transition trace.

        Called at the end of each event handler (so handlers don't need to
        encode transition rules) and from the periodic timer tick (so
        cooldown expiry is reflected even when no events are firing).

        Wrapped in try/except so a tracing/state failure cannot break the
        primary call flow. State machine is observability-only in Phase 2;
        nothing reads self._turn_state to drive control flow yet.
        """
        try:
            now = time.monotonic()
            target = evaluate_target_state(
                now=now,
                derived=self._derived,
                current=self._turn_state,
                cooldown_until_ts=self._cooldown_until_ts,
                processing_active=self._processing_active,
            )
            if target == self._turn_state:
                return
            prior = self._turn_state
            # Set cooldown deadline when entering COOLDOWN; clear when exiting.
            if target == TurnState.COOLDOWN and prior != TurnState.COOLDOWN:
                self._cooldown_until_ts = now + (TURN_COOLDOWN_MS / 1000.0)
            if prior == TurnState.COOLDOWN and target != TurnState.COOLDOWN:
                self._cooldown_until_ts = 0.0
            self._turn_state = target
            emit_voice_trace(
                trigger="state_transition",
                event_name=None,
                raw=self._raw,
                derived=self._derived,
                room=room_name,
                turn_id=self._turn_id,
                extra={
                    "state_from": prior.value,
                    "state_to": target.value,
                    "cooldown_until_ms":
                        int((self._cooldown_until_ts - now) * 1000.0)
                        if self._cooldown_until_ts > now else None,
                    "processing_active": self._processing_active,
                },
            )
        except Exception:
            logger.debug("_maybe_transition_state failed", exc_info=True)

    def _on_speaking_intent_to_speaking(self) -> None:
        """Phase 2 helper — entrypoint flips `_processing_active` between
        the moment a final transcript is accepted (PROCESSING) and the
        moment the agent starts speaking (SPEAKING). For Phase 2 we toggle
        from event handlers; later phases may use a more explicit hook.
        Kept as a no-arg method for symmetry with future cancel paths.
        """
        self._processing_active = False

    async def _soft_reset_stt_after(self, say_handle) -> None:
        """Wait for the recovery prompt to finish playing, then run the
        same two-stage STT recovery as the live watchdog. Scheduling this
        as a fire-and-forget task — never inline — guarantees that the
        update_options/aclose() path can't cut its own audio mid-playback.

        Phase 4 — gated by LEGACY_STALE_RESET_ENABLED. Default OFF; the
        new RecoveryEngine handles stalled-STT recovery. Set the env =1
        to re-arm the legacy escalation as a belt-and-suspenders during
        canary stages.
        """
        if not LEGACY_STALE_RESET_ENABLED:
            return
        try:
            await say_handle.wait_for_playout()
        except Exception:
            logger.debug("wait_for_playout raised before STT reset (ignored)", exc_info=True)
        if not self._deepgram_kwargs:
            logger.warning("Stale-escalation: _deepgram_kwargs not wired; skipping soft reset")
            return
        # Phase 3.5 validation layer — record the recovery as a
        # timestamped event on the agent's ledger. Same structure as
        # the live-watchdog path; just a different source tag so the
        # per-call shadow_summary can break down recoveries by origin.
        try:
            from watchdogs import RecoveryEvent as _RecoveryEvent
            self._recovery_events.append(
                _RecoveryEvent(ts=time.monotonic(), source="stale_transcript_escalation")
            )
        except Exception:
            pass
        try:
            await _stt_soft_reset(self.session, self._deepgram_kwargs)
        except Exception:
            logger.exception("Stale-escalation soft reset raised (ignored)")

    def _ensure_flow_manager(self) -> ActionFlowManager:
        if self._flow_manager is None:
            self._flow_manager = ActionFlowManager(
                session=self.session,
                persistence_callback=self._persistence_callback,
            )
        return self._flow_manager

    async def _install_prompt_for(self, kind: str) -> None:
        """Phase 1.2 follow-up — Always install SYSTEM_INSTRUCTIONS_FULL,
        regardless of `kind`.

        Earlier iterations swapped between FULL and ACTION prompts to save
        ~150 tokens per action-escalation turn. Real-call evidence (see
        2026-05-04 trace) showed that swap was the dominant cause of
        `prompt_cached_tokens=0` on the very next knowledge turn after an
        escalation: the cached 7000-token prefix was invalidated to save
        150 tokens once. The trade is clearly wrong.

        Keeping the call signature so existing call sites still work; the
        `kind` parameter is now informational only. Idempotent: only
        invokes update_instructions on the first call per session.
        """
        if self._next_prompt_kind == "full":
            return
        try:
            await self.update_instructions(SYSTEM_INSTRUCTIONS_FULL)
            self._next_prompt_kind = "full"
        except Exception:
            logger.exception("update_instructions failed (continuing with whatever is loaded)")

    def _emit_route(self, route: str, intent_summary: str) -> None:
        if self._route_observer is None:
            return
        try:
            self._route_observer(route, intent_summary)
        except Exception:
            logger.debug("route_observer raised (ignored)", exc_info=True)

    async def _inject_rag_context(self, turn_ctx, query: str, turn_id: int = 0) -> bool:
        """Retrieve RAG chunks and stash them on self._pending_rag_block for
        ephemeral injection in llm_node().

        Iteration 3 architecture: we DO NOT mutate turn_ctx here. Persisting a
        per-turn dynamic system message into chat history breaks OpenAI's
        prefix cache (every turn carries a different RAG block at varying
        positions). Instead, the block is stashed on self and llm_node()
        injects it into a deep-copy of chat_ctx at send time — never written
        back into history. Turn N+1 sees the original un-RAG'd user message.

        Returns True if a block was stashed (= "context available for
        llm_node"), False if retrieval returned nothing useful.

        §3 — kicks off a "one moment please" filler in parallel with retrieval
        to bridge the 400-700 ms TTFT gap. The filler is governed by:
          * a 50 ms pre-buffer guard: if retrieval beats 50 ms, the filler
            never speaks.
          * an 80 ms playback-lock window: filler can only be cleanly cancelled
            within the first 80 ms (still buffering, no audible audio yet).
            Past that it must play out, or we produce an audible cut.
        """
        retriever = get_retriever()
        retrieval_task = asyncio.create_task(retriever.aretrieve(query))

        # Pre-buffer guard: wait up to 50 ms for retrieval before kicking off
        # the filler. shield() prevents wait_for's timeout from cancelling the
        # underlying retrieval — we still want the result if it arrives later.
        docs = None
        try:
            docs = await asyncio.wait_for(asyncio.shield(retrieval_task), timeout=0.05)
        except asyncio.TimeoutError:
            pass  # retrieval still pending — we'll await it after kicking the filler
        except Exception:
            logger.exception("Proactive RAG failed (LLM may fall back to tool)")
            return False

        if docs is None:
            # Retrieval is taking >50 ms. Speak the filler and continue
            # waiting. session.say returns synchronously with a SpeechHandle;
            # add_to_chat_ctx=False is critical so the filler never leaks
            # into the LLM prompt history.
            filler_text = "لحظة من فضلك" if _is_arabic(query) else "one moment please"
            try:
                filler_handle = self.session.say(
                    filler_text,
                    allow_interruptions=True,
                    add_to_chat_ctx=False,
                )
            except Exception:
                logger.exception("Filler say() failed (continuing without it)")
                filler_handle = None
            filler_started_at = time.monotonic()

            try:
                docs = await retrieval_task
            except Exception:
                logger.exception("Proactive RAG failed (LLM may fall back to tool)")
                # Caller already heard "one moment" — let the filler finish so
                # we don't produce a clipped-then-error sequence. Then bail.
                if filler_handle is not None and not filler_handle.done():
                    try:
                        await filler_handle.wait_for_playout()
                    except Exception:
                        pass
                return False

            # §3.1 playback-lock window: < 80 ms = still buffering, safe to
            # interrupt cleanly; >= 80 ms = audible already, must let it
            # play out or produce a cut. §2 — if a new turn has started
            # mid-retrieval, do not touch the SpeechHandle: it may already
            # belong to the framework's next-turn machinery.
            if (
                filler_handle is not None
                and not filler_handle.done()
                and not self._is_stale_turn(turn_id)
            ):
                elapsed_ms = (time.monotonic() - filler_started_at) * 1000.0
                if elapsed_ms < 80.0:
                    filler_handle.interrupt()
                else:
                    try:
                        await filler_handle.wait_for_playout()
                    except Exception:
                        pass

        # §2 staleness gate — abandon if a barge-in started a new turn.
        if self._is_stale_turn(turn_id):
            return False

        if not docs:
            return False

        # P0-2 score gate — skip injection on weakly-relevant retrievals.
        top_score = float(docs[0].metadata.get("rerank_score", 1.0))
        if top_score < RAG_MIN_INJECT_SCORE:
            logger.debug(
                "RAG inject skipped | top_score=%.3f < threshold=%.2f",
                top_score, RAG_MIN_INJECT_SCORE,
            )
            return False

        # P0-2 total-token budget — append chunks until next would overflow.
        # Per-chunk caps waste tokens; total budget keeps semantic density high.
        encoding = _get_tiktoken_encoding()
        budget = RAG_MAX_TOTAL_TOKENS
        used = 0
        chunks: list[str] = []
        for doc in docs:
            source = doc.metadata.get("source", "unknown")
            candidate = f"[Source: {source}]\n{doc.page_content}"
            cand_tokens = len(encoding.encode(candidate))
            if cand_tokens <= budget - used:
                chunks.append(candidate)
                used += cand_tokens
                continue
            # Doesn't fit. If we have nothing yet, truncate the FIRST chunk
            # so we still inject something useful; otherwise stop here.
            if not chunks:
                keep_tokens = max(budget - used, 50)
                ids = encoding.encode(candidate)[:keep_tokens]
                truncated = encoding.decode(ids)
                chunks.append(truncated)
                used += len(ids)
            break

        if not chunks:
            return False

        block = "\n\n".join(chunks)

        # Iteration 3 P0-1: stash on self for ephemeral injection in
        # llm_node(). DO NOT call turn_ctx.add_message — that would persist
        # into chat history and break the OpenAI prefix cache.
        self._pending_rag_block = block
        return True

    def _build_slot_rehydration_message(self) -> Optional[ChatMessage]:
        """Tier-2 long-call stability — synthesize a boundary message that
        re-injects active booking-flow slot state when the chat-history
        window has collapsed and dropped the slot-filling exchange.

        Returns None when no rehydration is needed:
        - no flow_manager constructed yet (call hasn't hit an action turn),
        - no flow currently active (booking ended / abandoned),
        - active flow has no filled slots yet.

        Returns a synthesized user-role ChatMessage otherwise. User role
        because the slots are user-provided facts, and because system
        messages would be re-partitioned to the head by `_windowed_items`
        rather than landing at the head/tail boundary.

        Constructed only inside the deep-copied ctx_copy that flows to the
        LLM — never persists to chat_ctx, so on the next turn this fires
        fresh from the current slot state. No double-injection.
        """
        mgr = self._flow_manager
        if mgr is None or not mgr.has_active():
            return None
        flow = mgr.active_flow
        if flow is None or not flow.slots:
            return None
        # Map slot keys to human-readable labels matching the system-prompt
        # rule at lines 418-421 ("name, doctor or department, date and time").
        label_map = [
            ("caller_name",    "name"),
            ("doctor_or_dept", "doctor"),
            ("preferred_date", "preferred date"),
            ("preferred_time", "preferred time"),
        ]
        parts: list[str] = []
        for slot_key, label in label_map:
            val = flow.slots.get(slot_key)
            if val:
                parts.append(f"{label}={val}")
        if not parts:
            return None
        summary = "; ".join(parts)
        text = (
            "(Earlier in this call I gave you these booking details: "
            f"{summary}. Continuing from there.)"
        )
        return ChatMessage(role="user", content=[text])

    def _windowed_items(self, items: list) -> list:
        """P0-2 pin-head + tail window — keep all system messages, the
        first PIN_HEAD pairs (pinned for cache stability), and the last
        TAIL pairs (recency). Drop the middle.

        Why pin-head: OpenAI prefix-cache hashes
            [system, user_1, asst_1, user_2, asst_2, ...]
        A naive sliding window invalidates the cache as soon as it slides,
        because user_1 changes. Pinning the head keeps the cacheable
        prefix byte-stable for the entire call, regardless of length.

        Tier-2 long-call stability — when the middle is dropped, splice in
        a synthesized slot-rehydration message at the head/tail boundary
        so booking slots that fell into the dropped middle are still
        visible to the LLM. Inserted AFTER head_slice so the cache-pinned
        prefix bytes stay identical turn-over-turn.

        Operates on already-deep-copied items, so real chat_ctx is
        untouched.
        """
        head_pairs = CHAT_HISTORY_PIN_HEAD_PAIRS
        tail_pairs = CHAT_HISTORY_TAIL_PAIRS
        if head_pairs <= 0 and tail_pairs <= 0:
            return items

        system_items: list = []
        convo_items: list = []
        for it in items:
            role = getattr(it, "role", None)
            if role == "system":
                system_items.append(it)
            else:
                convo_items.append(it)

        # Find user-message boundary indices in convo_items.
        user_idx: list[int] = [
            i for i, it in enumerate(convo_items)
            if getattr(it, "type", None) == "message"
            and getattr(it, "role", None) == "user"
        ]

        total_users = len(user_idx)
        if total_users <= head_pairs + tail_pairs:
            return system_items + convo_items  # nothing to drop yet

        # Head: keep convo_items[0 : start_of_user_(head_pairs+1)]
        head_end = user_idx[head_pairs] if head_pairs > 0 else 0
        head_slice = convo_items[:head_end]

        # Tail: keep convo_items[start_of_user_(total_users - tail_pairs) : ]
        tail_start = user_idx[total_users - tail_pairs] if tail_pairs > 0 else len(convo_items)
        tail_slice = convo_items[tail_start:]

        # Slot rehydration at the boundary — None when no booking is
        # active or no slots are filled. See helper docstring.
        boundary_msg = self._build_slot_rehydration_message()
        if boundary_msg is not None:
            logger.debug(
                "windowed_items: slot rehydration injected at boundary | "
                "dropped_users=%d slots=%d",
                total_users - head_pairs - tail_pairs,
                len(self._flow_manager.active_flow.slots) if self._flow_manager and self._flow_manager.active_flow else 0,
            )
            return system_items + head_slice + [boundary_msg] + tail_slice
        return system_items + head_slice + tail_slice

    def llm_node(self, chat_ctx, tools, model_settings):
        """Iteration 3 P0-1 — Ephemeral RAG injection.
        Iteration 3 P0-2 — Sliding-window history cap.

        Intercepts the chat_ctx → LLM call, deep-copies the context,
        applies the sliding-window history cap, and (when a RAG block is
        pending) injects it into the LAST user message of the copy.
        Original chat history is never mutated, so OpenAI's prefix cache
        hashes a byte-stable prefix across turns: cache hits.
        """
        block = self._pending_rag_block
        # Consume immediately so a re-entry never double-injects.
        self._pending_rag_block = None

        # Deep-copy each item. ChatContext.copy() is shallow (shares item
        # references) — that would mutate history. Pydantic's model_copy
        # gives us a safe independent copy per message.
        #
        # Phase 1.2 — Cache-stable content normalization. The OpenAI prefix
        # cache hashes the wire-format JSON. If the same logical message is
        # serialized as `"hello"` on turn N and `["hello"]` on turn N+1
        # (LiveKit can produce either depending on internal item history),
        # the cache misses even though the semantic content is identical.
        # We coerce every cache-stable message (everything except the LAST
        # user message, which carries the per-turn RAG block) to a single
        # string content. The LAST user message is left alone so the RAG
        # injection logic below can do its work.
        try:
            new_items = []
            for item in chat_ctx.items:
                if hasattr(item, "model_copy"):
                    new_items.append(item.model_copy(deep=True))
                else:
                    new_items.append(copy.deepcopy(item))
            new_items = self._windowed_items(new_items)

            # Find the LAST user message index in the windowed list — only
            # items BEFORE it are cache-stable, so only those get normalized.
            last_user_idx = -1
            for i, it in enumerate(new_items):
                if (
                    getattr(it, "type", None) == "message"
                    and getattr(it, "role", None) == "user"
                ):
                    last_user_idx = i
            stable_end = last_user_idx if last_user_idx >= 0 else len(new_items)

            for i in range(stable_end):
                it = new_items[i]
                content = getattr(it, "content", None)
                if isinstance(content, list):
                    # Concatenate the string parts into a single string.
                    # Non-string parts (e.g. tool-call payloads) are preserved
                    # by leaving the list-content alone in those rare cases —
                    # mixed lists are uncommon in this app.
                    if all(isinstance(c, str) for c in content):
                        try:
                            it.content = "".join(content)
                        except Exception:
                            pass

            ctx_copy = chat_ctx.__class__(new_items)
        except Exception:
            logger.exception("Ephemeral ctx copy/window failed; proceeding without modifications (non-fatal)")
            return Agent.default.llm_node(self, chat_ctx, tools, model_settings)

        # Prefix-cache audit (C). Hash the system message + every assistant/user
        # message except the LAST user message (the LAST user message is what
        # carries the RAG block, which is intentionally turn-specific). If the
        # hash differs across turns, the cache cannot hit — anything that
        # silently mutates the head (a per-turn timestamp, a renamed tool, a
        # framework-injected message) will surface as a hash drift here.
        try:
            _log_prefix_hash(ctx_copy)
        except Exception:
            logger.debug("prefix-hash log failed (non-fatal)", exc_info=True)

        if not block:
            return Agent.default.llm_node(self, ctx_copy, tools, model_settings)

        # Find the last user message in the copy and prepend the RAG context.
        # Byte-stable template — every turn must produce identical formatting
        # for the parts that aren't the question itself.
        target = None
        for item in reversed(ctx_copy.items):
            if getattr(item, "type", None) == "message" and getattr(item, "role", None) == "user":
                target = item
                break

        if target is None:
            return Agent.default.llm_node(self, chat_ctx, tools, model_settings)

        original_content = target.content
        if isinstance(original_content, list):
            # Multi-part content (rare in this app). Take the first text part
            # as the user's question; leave other parts alone.
            original_text = next(
                (c for c in original_content if isinstance(c, str)), ""
            )
        else:
            original_text = str(original_content or "")

        merged = (
            "Background information from the knowledge base "
            "(use to answer; do not announce that you searched):\n\n"
            f"{block}\n\n"
            "---\n\n"
            f"Question:\n{original_text}"
        )

        if isinstance(original_content, list):
            new_content = list(original_content)
            for i, c in enumerate(new_content):
                if isinstance(c, str):
                    new_content[i] = merged
                    break
            else:
                new_content.append(merged)
            target.content = new_content
        else:
            target.content = merged

        return Agent.default.llm_node(self, ctx_copy, tools, model_settings)

    def _reset_pending_buffers(self, *, reason: str) -> None:
        """Tier-1 long-call stability — clear cross-turn pollution sources.

        Two failure classes this prevents:

        1. `_pending_rag_block` set by `_inject_rag_context()` survives a
           barge-in that aborts the LLM call before `llm_node()` consumes
           it. The next LLM-bound turn picks up RAG context for the WRONG
           question — symptom: "agent answered the previous question."
        2. `_last_user_text` / `_last_user_ts` left set after a hard-drop /
           stale / echo decision can cause a stale prefix to merge into the
           next turn via the fragment-merge path at 1964-1970. The 1.8 s
           window bounds the worst case, but a quick re-attempt within that
           window picks up the pollution.

        Sites that intentionally hold fragment state (the `dropped_fragment`
        path that's stashing for a continuation) clear `_pending_rag_block`
        only — do NOT use this helper there.
        """
        if self._pending_rag_block or self._last_user_text:
            logger.debug(
                "buffer reset on %s | rag_block=%s last_text=%r",
                reason,
                "yes" if self._pending_rag_block else "no",
                self._last_user_text[:40] if self._last_user_text else "",
            )
        self._pending_rag_block = None
        self._last_user_text = ""
        self._last_user_ts = 0.0

    def _advance_stt_epoch(self) -> None:
        """Mark a fresh STT session boundary.

        Called from the LiveKit Deepgram plugin's WS-open hook (installed by
        the module-level _patch_deepgram_speechstream below) every time a new
        WebSocket is established — both the first connection and every
        reconnect after failure.

        Why this exists: STT-derived state (timestamps, pending buffers) is
        not session-scoped. Without this boundary, after a WS reconnect the
        STTNoFinalWatchdog reads pre-death timestamps against post-death wall
        time and (correctly, by its own logic) fires "no final after speech-
        end" forever — even though the new WS is up and emitting fine. See
        runs metrics/run_local-test-ad008932.jsonl and run_local-test-9d11b5e2.jsonl
        for the production failure pattern this fixes.

        MVP scope (intentional): clear only the fields the no-final watchdog
        is allowed to read, plus the agent buffers most likely to leak
        across the boundary. Extending the reset is Phase 2 work.
        """
        self._raw.epoch_id += 1
        # Stamp the wall-clock anchor for the new WS session.
        # KeepaliveTimeoutWatchdog reads this as "the WS has been up for
        # N seconds, so a current silent stretch is not just cold-start."
        # Without this anchor, the watchdog would have no way to tell a
        # 30 s post-connect silence from a 30 s mid-call silence on a
        # wedged WS.
        self._raw.last_stt_epoch_advance_ts = time.monotonic()
        # Three timestamps the STTNoFinalWatchdog reads. Reset to 0.0 means
        # "no signal in this epoch yet" — same sentinel used at fresh-call
        # init, so the existing watchdog logic naturally treats them as
        # "no event observed" without any further code changes.
        self._raw.last_interim_ts = 0.0
        self._raw.last_final_ts = 0.0
        self._raw.last_speaking_end_ts = 0.0
        # _pending_rag_block + _last_user_text — generalized through the
        # existing helper so any future addition to that helper is also
        # covered by epoch boundaries automatically.
        self._reset_pending_buffers(reason=f"stt_epoch_advance#{self._raw.epoch_id}")
        # 2026-05-09 turn-dispatch watchdog — clear the inflight gate now
        # that the new WS is up. Allows future rescues. If a rescue's
        # _stt_soft_reset never lands here (transport hang), the 15 s
        # stale-inflight escape inside _check_turn_dispatched is the
        # backstop.
        if getattr(self, "_stt_reset_inflight", False):
            self._stt_reset_inflight = False
        logger.info(
            "STT epoch advanced to #%d (Deepgram WS (re)connected)",
            self._raw.epoch_id,
        )

    async def _check_turn_dispatched(self, my_seq: int, my_ts: float) -> None:
        """Turn-dispatch watchdog — state-aware polling loop (2026-05-11).

        Scheduled by the user_input_transcribed handler on each is_final=True
        intake. Sleeps min_endpointing_delay + 0.5 s (clamped >= 1.8 s),
        then enters a polling loop that pauses while the agent holds the
        floor and resumes after the quiet edge. Exits when:
          - turn dispatched (healthy)        → return
          - superseded by newer final        → return
          - session closed                   → return
          - rescue fired                     → return
          - hard deadline (30 s) elapsed     → log + return

        Success signal: self._turn_routing_started_ts > my_ts
          (set in on_user_turn_completed AFTER both early-exit gates pass).
        ENTRY into on_user_turn_completed alone is NOT enough — hard_drop
        and empty_text exits would falsely satisfy an entry-time signal.

        Why a loop and not a single-shot check (the v1 bug that caused the
        13 s "Yeah." stall): when the user's final arrives DURING agent TTS,
        the watchdog wakes, sees speaking-in-progress, and must wait for
        the agent to finish — not return. A single-shot check that returns
        on first speaking observation will never reschedule itself.

        Why loop-LOCAL timestamps for SPEAKING-leak and post-quiet grace:
        last_agent_speaking_ts and last_agent_quiet_ts refresh on every
        state edge (agent.py: agent_state_changed callback), so chunked
        TTS or "resumed false interrupted speech" events can re-fire both
        edges. Reading them with `now - ts` would livelock the leak
        escape. The loop tracks speaking_interval_start_ts and
        last_quiet_observed_at locally — they reset only on observed
        interval-boundary transitions.

        Suppression layers (in order):
          1. session_closed                              → return
          2. stale-seq (newer final superseded this)     → return
          3. healthy (routing started after my_ts)       → return
          4. inflight (prior rescue reconnecting; 15 s stale escape)
                                                         → pause (continue)
          5. agent holds floor (loop-local 25 s leak escape) → pause (continue)
          6. post-quiet grace (loop-local 0.5 s)         → pause (continue)
          7. time-based debounce (10 s)                  → pause (continue)

        On fire: schedules _stt_soft_reset via create_task (no await), sets
        _stt_reset_inflight, _turn_rescue_pending_ts, _last_turn_escape_ts.
        Defensively clears _drop_current_turn (only OUR-side flag that
        silently drops a turn).
        """
        initial_delay = max(self._min_endpointing_delay + 0.5, 1.8)
        poll_interval = 0.8
        max_total_wait = 30.0           # deadline; > leak-escape to leave fire-path headroom
        speaking_leak_escape_s = 25.0   # loop-local interval age, not raw edge age
        post_quiet_grace_s = 0.5

        try:
            await asyncio.sleep(initial_delay)
        except asyncio.CancelledError:
            return  # superseded by a newer final

        deadline = time.monotonic() + max_total_wait

        # Loop-local stable timestamps — immune to raw-edge churn under
        # chunked TTS. None means "not currently in that interval".
        speaking_interval_start_ts: Optional[float] = None
        last_quiet_observed_at: Optional[float] = None

        while time.monotonic() < deadline:
            # ---- Exit conditions ----------------------------------------
            if getattr(self, "_session_closed", False):
                return
            if my_seq != self._final_intake_seq:
                return  # superseded by newer final
            if self._turn_routing_started_ts > my_ts:
                return  # healthy — turn dispatched

            now = time.monotonic()
            raw = self._raw
            force_fire = False

            # ---- Inflight suppression with 15 s stale escape ------------
            if self._stt_reset_inflight:
                inflight_age = now - self._last_turn_escape_ts
                if inflight_age < 15.0:
                    if await _sleep_or_return(poll_interval): return
                    continue
                logger.warning(
                    "turn_dispatch_watchdog: stale inflight reset age=%.1fs; "
                    "force-clearing — reconnect did not complete",
                    inflight_age,
                )
                self._stt_reset_inflight = False

            # ---- Speaking / quiet tracking (loop-local stable ts) -------
            speaking = self._derived.agent_holds_floor()

            if speaking:
                # In speaking interval — first observation sets the anchor.
                if speaking_interval_start_ts is None:
                    speaking_interval_start_ts = now
                last_quiet_observed_at = None  # reset quiet tracking

                speaking_duration = now - speaking_interval_start_ts
                if speaking_duration < speaking_leak_escape_s:
                    # Pause — re-check on next tick.
                    if await _sleep_or_return(poll_interval): return
                    continue
                # SPEAKING-leak escape: stuck in speaking interval too
                # long (TTS-completion callback wedged, or chunked TTS
                # livelocked). Fall through to fire path.
                logger.warning(
                    "turn_dispatch_watchdog: SPEAKING-leak escape "
                    "interval_age=%.1fs (chunked-TTS-safe)",
                    speaking_duration,
                )
                force_fire = True

            else:
                # Not in speaking interval — first observation anchors quiet.
                speaking_interval_start_ts = None
                if last_quiet_observed_at is None:
                    last_quiet_observed_at = now

                if not force_fire:
                    quiet_duration = now - last_quiet_observed_at
                    if quiet_duration < post_quiet_grace_s:
                        if await _sleep_or_return(poll_interval): return
                        continue

            # ---- Time-based debounce — WAIT, do not return --------------
            # Returning on debounce would re-introduce the v1 topology
            # smell at a smaller scale (transient debounce permanently
            # abandons rescue). Sleep and re-evaluate.
            debounce_age = now - self._last_turn_escape_ts
            if debounce_age < 10.0:
                logger.debug(
                    "turn_dispatch_watchdog: debounced (last escape %.1fs ago); "
                    "waiting out the window",
                    debounce_age,
                )
                if await _sleep_or_return(poll_interval): return
                continue

            # ---- Fire rescue --------------------------------------------
            self._last_turn_escape_ts = now
            self._stt_reset_inflight = True
            self._turn_rescue_pending_ts = now
            logger.warning(
                "turn_dispatch_watchdog_fired | final at seq=%d arrived %.1fs ago, "
                "no routing-started — fire-and-forget soft_reset%s",
                my_seq, now - my_ts,
                " (speaking-leak escape)" if force_fire else "",
            )
            # Defensive: clear the only flag in OUR code that can silently
            # drop a turn (hard_drop → StopResponse). Cheap insurance
            # against the hard_drop sub-case from Stage 1.
            self._drop_current_turn = False
            # Fire-and-forget — do not await. If the loop or transport is
            # partly wedged, awaiting could serialize behind the same wedge.
            try:
                session = getattr(self, "session", None) or getattr(self, "_session", None)
                if session is None:
                    logger.warning("turn_dispatch_watchdog: no session reference; cannot soft_reset")
                    self._stt_reset_inflight = False
                    return
                asyncio.get_running_loop().create_task(
                    _stt_soft_reset(session, self._deepgram_kwargs),
                    name="turn_dispatch_soft_reset",
                )
            except Exception:
                logger.debug("turn_dispatch_watchdog: scheduling soft_reset failed", exc_info=True)
                # Couldn't schedule the reset — clear inflight so the next
                # final's watchdog can try again. Otherwise we'd stay stuck
                # in inflight=True forever.
                self._stt_reset_inflight = False
            return  # one fire per task

        # Deadline elapsed without dispatch or rescue. The next final's
        # task (if any) will spawn a fresh watchdog; other shadow
        # watchdogs (keepalive_timeout, stt_freeze) cover the steady-state
        # failure modes from here.
        logger.warning(
            "turn_dispatch_watchdog: deadline (%.1fs) exceeded without dispatch "
            "or rescue; final at seq=%d",
            max_total_wait, my_seq,
        )

    async def on_user_turn_completed(self, turn_ctx, new_message) -> None:
        # 2026-05-09 turn-dispatch watchdog Stage 1 — entry diagnostic.
        # ENTRY here is necessary-but-not-sufficient evidence of a healthy
        # turn (the early-exits below can still drop). The Stage 2 watchdog
        # uses _turn_routing_started_ts (set after the empty-text gate) as
        # the actual success signal.
        logger.info(
            "on_user_turn_completed_entry_diag | text=%r turn_state=%s processing_active=%s drop=%s",
            (getattr(new_message, "text_content", None) or "")[:60],
            self._turn_state.value, self._processing_active, self._drop_current_turn,
        )
        # Hard-drop flag — consume on entry. Set by stale-transcript guard
        # below to suppress any framework-queued late re-fire of a turn
        # we already dropped. Belt-and-suspenders: StopResponse() alone
        # is sufficient for current LiveKit 1.5.6 behavior, but this
        # closes any future race where a queued tool call or
        # pre-emptive-generation path tries to fire on the dropped turn.
        if self._drop_current_turn:
            self._drop_current_turn = False
            # 2026-05-09 — bumped to INFO so Stage 1 diagnostic captures
            # this exit branch in the same log stream as the other diags.
            logger.info("on_user_turn_completed_diag | exit=hard_drop")
            self._reset_pending_buffers(reason="hard_drop")
            raise StopResponse()

        # Tier-3 follow-up — stt_no_final recovered counter.
        # The watchdog sets `_stt_no_final_pending=True` when it fires;
        # the next normal turn that reaches this point clears the flag.
        # Pairing this counter with `stt_no_final_fires` gives a per-call
        # success-rate (fired vs. recovered) without spelunking logs.
        if self._stt_no_final_pending:
            self._stt_no_final_pending = False
            logger.info(
                "stt_no_final_recovered — turn arrived after watchdog fired",
            )
        # §6 — Routing is intentionally sequential (intent → FAQ → RAG), not
        # gather-based parallel. Three reasons:
        #   1. Cache pollution: gathering all three eagerly would bypass the
        #      shared 256-entry embedding LRU (rag/retriever.py) for canned/
        #      action turns that never need FAQ or RAG, evicting hot entries
        #      that future knowledge turns depend on.
        #   2. Concurrency pressure: three concurrent embedding calls per turn
        #      multiplies the burst load on the OpenAI embedding endpoint
        #      under high call volume; sequential avoids the burst.
        #   3. Short-circuiting saves work: ~70 % of turns are canned/FAQ/
        #      action and never reach RAG. Running RAG eagerly throws away
        #      that work even though we never use it.
        # The shared embedding cache makes repeated lookups by the next stage
        # nearly free (cache hit), so sequential is not slower in the common
        # path — it is just as fast and uses fewer resources.
        text = (getattr(new_message, "text_content", None) or "").strip()
        if not text:
            # 2026-05-09 Stage 1 — exit branch log. INFO so it captures
            # alongside the other on_user_turn_completed diagnostics.
            logger.info("on_user_turn_completed_diag | exit=empty_text")
            return

        # 2026-05-09 turn-dispatch watchdog Stage 1 + Stage 2 success signal.
        # We've passed both early-exit gates (hard_drop, empty_text) and are
        # about to enter Layer B normalization → routing → LLM. This is the
        # narrowest correct success signal: it doesn't prove routing
        # succeeds (downstream crashes are out of scope for this watchdog),
        # but it does prove the framework dispatched a real turn. The
        # naming `_turn_routing_started_ts` reflects this scope precisely.
        logger.info("on_user_turn_completed_routing_started_diag | text=%r", text[:60])
        self._turn_routing_started_ts = time.monotonic()
        # Rescue effectiveness telemetry — mirrors the existing
        # _stt_no_final_pending → stt_no_final_recovered pattern just below.
        # If a rescue scheduled within ~30 s, a routing-start now is direct
        # evidence the rescue worked. The 30 s window is wide for v1
        # telemetry; future refinement will correlate via _final_intake_seq
        # (see plan risk 1a).
        if (
            self._turn_rescue_pending_ts > 0
            and (self._turn_routing_started_ts - self._turn_rescue_pending_ts) < 30.0
        ):
            elapsed_ms = (self._turn_routing_started_ts - self._turn_rescue_pending_ts) * 1000.0
            logger.info(
                "turn_dispatch_watchdog_recovered | rescue_to_routing_ms=%.0f",
                elapsed_ms,
            )
            self._turn_rescue_pending_ts = 0.0

        # Layer B — post-STT normalization (single pass).
        # Applies cross-script alias unification and known-mistranscription
        # corrections before any intent/FAQ logic sees the text.
        # Gated by STT_NORMALIZE_ALIASES and STT_NORMALIZE_CORRECTIONS env flags;
        # no-op with both off. Must run BEFORE the stale-transcript guard so the
        # guard's text[:80] log also shows the cleaned form.
        _norm_call_id = (
            self._call_id_provider() if self._call_id_provider is not None else ""
        )
        text = _keyterms.normalize(
            text,
            call_id=_norm_call_id,
            metrics_dir=str(Path(__file__).parent / "metrics"),
        )
        # Propagate the normalized text back into the message so downstream
        # intent / FAQ / RAG layers all see the cleaned transcript.
        try:
            new_message.text_content = text
        except AttributeError:
            pass  # read-only on some LiveKit message types; intent reads `text` local var

        # Stale-transcript guard. Detects retroactive Deepgram stalls where
        # the WS stayed alive but inference wedged for tens of seconds, then
        # finally emitted a partial final. The live watchdog can't see this
        # because VAD never armed (the failure mode includes VAD missing
        # the speech entirely). Detection: time between "the last sane STT
        # signal" and now. Anchor is max(non-clearing speaking-start,
        # last interim/final transcript) — using max gives us the more
        # recent (smaller delay = fewer false positives). When VAD did
        # fire, speaking_start anchors the measurement to this turn. When
        # VAD failed (the exact bug being caught), last_transcript_ts
        # anchors to the most recent prior STT signal — typically the
        # previous turn's transcript.
        now_for_stale = time.monotonic()
        anchor = max(
            self._stt_last_speaking_start_ts or 0.0,
            self._stt_last_transcript_ts or 0.0,
        )
        transcript_delay = (now_for_stale - anchor) if anchor > 0 else 0.0
        if transcript_delay > STALE_TRANSCRIPT_THRESHOLD_S:
            logger.warning(
                "Stale transcript dropped | delay=%.1fs text=%r",
                transcript_delay, text[:80],
            )
            self._stale_transcript_count += 1
            self._drop_current_turn = True
            self._emit_route(
                "dropped_stale_transcript",
                f"delay={transcript_delay:.1f}s",
            )
            # Cancel any in-flight TTS so the recovery prompt doesn't overlap
            # the prior reply's tail. session.interrupt() returns a Future
            # we don't need to await; fire-and-forget.
            try:
                self.session.interrupt()
            except Exception:
                logger.debug(
                    "session.interrupt() during stale recovery raised (ignored)",
                    exc_info=True,
                )
            # Speak the recovery prompt in the call language. allow_interruptions
            # so a quick user re-attempt can preempt the prompt naturally.
            stt_lang = os.getenv("STT_LANGUAGE", "en")
            recovery_text = (
                "آسف، لم أسمعك بوضوح — هل يمكنك إعادة ذلك من فضلك؟"
                if stt_lang == "ar"
                else "Sorry, I didn't catch that — could you say that again?"
            )
            say_handle = None
            try:
                say_handle = self.session.say(
                    recovery_text,
                    allow_interruptions=True,
                )
            except Exception:
                logger.exception("Failed to play stale-transcript recovery prompt")
            # The late final still proves the WS is responding (just slowly),
            # so refresh the watchdog's view of liveness.
            self._stt_last_transcript_ts = now_for_stale
            # Escalate after 2 stales in one call: schedule the soft reset
            # AFTER the recovery audio finishes, never inline (would cut
            # its own playback). Single stale = noise; ≥2 = degraded path.
            if self._stale_transcript_count >= 2 and say_handle is not None:
                logger.warning(
                    "Stale-transcript count=%d in this call — scheduling deferred STT soft reset.",
                    self._stale_transcript_count,
                )
                asyncio.create_task(self._soft_reset_stt_after(say_handle))
            self._reset_pending_buffers(reason="stale_transcript")
            raise StopResponse()

        # Phase 1.3 — Fragment-merge buffer. When two short user turns arrive
        # within FRAGMENT_MERGE_WINDOW_MS of each other and BOTH are short,
        # treat them as a single split utterance: prepend the prior text to
        # the current one before any routing decision. Catches the case
        # where Deepgram emits "I want to book" then "doctor Sara" as two
        # finals because the user paused between clauses just long enough
        # to close EOU.
        #
        # Phase 1.3 follow-up — Disable merge while the agent is currently
        # speaking. When the agent is mid-TTS and the user starts talking,
        # they're INTERRUPTING, not continuing a previous fragment. Merging
        # a barge-in fragment into a fragment that arrived 1-2s earlier
        # silently delays the interrupt by the merge window. Detecting
        # this via overlap_provider: if there is any agent-speech overlap
        # right now, we treat the fragment as a fresh barge-in attempt,
        # bypass the merge, and clear the buffer so it can't poison the
        # next turn either.
        agent_speaking_now = False
        if self._overlap_provider is not None:
            try:
                agent_speaking_now = float(self._overlap_provider() or 0.0) > 0.0
            except Exception:
                agent_speaking_now = False

        now_mono = time.monotonic()
        normalized_now = normalize(text)
        token_count_now = len(normalized_now.split())
        is_discourse_marker = _is_discourse_marker_start(text)
        if (
            not agent_speaking_now
            and self._last_user_text
            and token_count_now <= FRAGMENT_MERGE_MAX_TOKENS
            and (now_mono - self._last_user_ts) * 1000.0 <= FRAGMENT_MERGE_WINDOW_MS
            and len(normalize(self._last_user_text).split()) <= FRAGMENT_MERGE_MAX_TOKENS
            and not is_discourse_marker
        ):
            merged_text = f"{self._last_user_text} {text}".strip()
            logger.debug(
                "Fragment merge | prev=%r | this=%r | merged=%r",
                self._last_user_text[:60], text[:60], merged_text[:120],
            )
            text = merged_text
            normalized_now = normalize(text)
            token_count_now = len(normalized_now.split())
            # After merging, clear the buffer so the merged turn is not
            # itself a candidate for further merging on the next arrival.
            self._last_user_text = ""
            self._last_user_ts = 0.0
        elif is_discourse_marker and self._last_user_text:
            # Tier-3 anti-garbage — `text` starts with a discourse-marker
            # reply (e.g. "No. The hospital hours"). The held fragment is
            # stale — the caller has moved on. Drop it so the new utterance
            # routes cleanly on its own and isn't glued onto stale context.
            logger.debug(
                "Fragment merge skipped (discourse marker) | held=%r | this=%r",
                self._last_user_text[:60], text[:60],
            )
            self._last_user_text = ""
            self._last_user_ts = 0.0
        elif agent_speaking_now:
            # Interrupt-style fragment. Do NOT merge. Clear the buffer so
            # the next short fragment in line also routes independently —
            # if the user is interrupting, they've moved on from whatever
            # was in the buffer.
            logger.debug(
                "Fragment merge skipped (agent speaking) | text=%r",
                text[:60],
            )
            self._last_user_text = ""
            self._last_user_ts = 0.0
        else:
            # Update buffer for the NEXT turn's potential merge — only
            # track short turns; long turns are clearly complete utterances
            # and should never be merge candidates.
            if token_count_now <= FRAGMENT_MERGE_MAX_TOKENS:
                self._last_user_text = text
                self._last_user_ts = now_mono
            else:
                self._last_user_text = ""
                self._last_user_ts = 0.0

        # Iteration-2 echo-drop filter — 3-condition AND. A transcript is
        # treated as a hallucination (TTS bleed, speakerphone echo, weak SIP
        # audio) iff it is BOTH short AND temporally overlapped with agent
        # speech AND lacks a literal rule anchor. Real barge-ins like
        # "نعم", "stop", "yes" survive because rule-match keeps them.
        # Disabled via ECHO_DROP_ENABLED=0 if a regression appears.
        #
        # Phase 1.3 — Token bound tightened from ≤3 to ≤2 when overlap is
        # heavy. Three-token utterances during agent TTS were sometimes
        # legitimate barge-ins ("yes book me", "tell me more"); two-token
        # ones almost never are — they're cough/breath/echo fragments.
        if self._echo_drop_enabled and self._overlap_provider is not None:
            try:
                overlap_s = float(self._overlap_provider() or 0.0)
            except Exception:
                overlap_s = 0.0
            heavy_overlap = overlap_s * 1000.0 > 1500.0
            short_tokens = token_count_now <= (2 if heavy_overlap else 3)
            no_rule_anchor = _rules_match(text) is None
            if short_tokens and heavy_overlap and no_rule_anchor:
                logger.debug(
                    "Dropping transcript as hallucination | text=%r | overlap_ms=%.0f",
                    text[:80], overlap_s * 1000.0,
                )
                self._emit_route("dropped_echo", "hallucination_short_overlap")
                self._reset_pending_buffers(reason="dropped_echo")
                raise StopResponse()

        # Pre-routing fragment guard. Length alone can't tell "hospital
        # hours" (real) from "you have" (STT noise) — both are 2 tokens.
        # We use semantic content as the gate: a short utterance is held
        # in the merge buffer unless it contains either an allowlisted
        # short reply (yes/no/ok/...) OR a domain content word (hospital,
        # doctor, appointment, ...). The held fragment can still be
        # rescued by the existing fragment-merge logic if a continuation
        # arrives within FRAGMENT_MERGE_WINDOW_MS — covering the
        # "Tell me about" → "doctor Sara" multi-final case.
        normalized_words = set(normalize(text).split())
        allowlisted     = bool(normalized_words & SHORT_UTTERANCE_ALLOWLIST)
        has_domain_word = bool(normalized_words & DOMAIN_VOCABULARY)
        # Single-token: drop unless allowlisted. (A 1-word query without
        # an allowlist hit is almost always pure STT noise — "the",
        # "over", "loss" — even if it happens to be a domain word in
        # isolation, one word alone gives the LLM no useful context.)
        # Two-token: drop unless allowlisted OR contains a domain word.
        is_short_low_signal = (
            (token_count_now < 2 and not allowlisted)
            or (token_count_now == 2 and not allowlisted and not has_domain_word)
        )
        if is_short_low_signal:
            reason = "single_token_no_allowlist" if token_count_now < 2 else "two_token_no_signal"
            logger.debug(
                "fragment guard: holding low-signal fragment | text=%r tokens=%d reason=%s",
                text[:80], token_count_now, reason,
            )
            # Preserve the fragment so a subsequent final within
            # FRAGMENT_MERGE_WINDOW_MS can merge with it.
            self._last_user_text = text
            self._last_user_ts = now_mono
            self._emit_route("dropped_fragment", reason)
            # Don't reset fragment state here — we just set it intentionally.
            # Only clear `_pending_rag_block` so a barge-in-orphaned block
            # from a prior turn doesn't survive into the merged-turn LLM call.
            self._pending_rag_block = None
            raise StopResponse()

        # §2 turn-id stamping — captured at entry, checked at every awaited
        # re-entry inside _inject_rag_context. If the framework starts the
        # next turn while we are still mid-await on this one (barge-in),
        # the captured value diverges from self._turn_id and we bail before
        # mutating shared state.
        self._turn_id += 1
        turn_id = self._turn_id

        # Phase 4.3 — speculative embed pre-warm. Both intent.classify and
        # any downstream RAG retrieval need an embedding of `text`. Kicking
        # this off in parallel with intent classification means the embedding
        # RTT overlaps with classifier work; in-flight dedup in aembed_cached
        # ensures the classifier and retrieval share the single outbound
        # request. If the turn routes to canned/action, the cached entry is
        # wasted — a one-LRU-slot cost vs. ~50–80 ms saved on knowledge turns.
        try:
            embed_prewarm_task = asyncio.create_task(
                _silent_embed_prewarm(get_retriever(), text)
            )
        except Exception:
            embed_prewarm_task = None

        try:
            intent = await self._intent_classifier.classify(text)
        except Exception:
            logger.exception("Intent classification failed — falling through to LLM")
            if embed_prewarm_task is not None:
                embed_prewarm_task.cancel()
            await self._install_prompt_for("full")
            self._emit_route("knowledge_llm_only", "classify_error")
            return

        logger.info(intent.log_summary())
        manager = self._ensure_flow_manager()

        # ---- Mid-flow continuation: feed text directly to the active flow,
        # unless the caller has clearly switched topics. ----
        if manager.has_active():
            switching = (
                intent.route == "action"
                and intent.slots.get("flow")
                and intent.slots.get("flow") != manager.active_kind()
            )
            faq_hit = await self._faq_matcher.match(text)
            if switching:
                manager.abandon("intent switch to different action flow")
            elif faq_hit is not None and intent.embed_kind == "knowledge" and intent.embed_score >= 0.86:
                manager.abandon("strong FAQ/knowledge match mid-flow")
                await self.session.say(faq_hit.reply, allow_interruptions=True)
                self._emit_route("faq", f"id={faq_hit.id} (mid-flow)")
                # Defensive: an orphaned RAG block from a prior aborted
                # turn must not leak into the next LLM-bound turn.
                self._pending_rag_block = None
                raise StopResponse()
            else:
                # Continue active flow — feed user's text as the slot reply.
                result = await manager.handle(text, manager.active_kind())
                if result == FlowResult.ESCALATE:
                    await self._install_prompt_for("action")
                    self._emit_route("action_escalate", manager.active_kind() or "?")
                    return
                self._emit_route("action_continue", manager.active_kind() or "?")
                self._pending_rag_block = None
                raise StopResponse()

        # ---- No active flow: route by intent. ----
        if intent.route == "canned" and intent.reply:
            await self.session.say(intent.reply, allow_interruptions=True)
            self._emit_route("canned", intent.kind)
            self._pending_rag_block = None
            raise StopResponse()

        if intent.route == "action":
            flow_kind = intent.slots.get("flow")
            result = await manager.handle(text, flow_kind)
            if result == FlowResult.ESCALATE:
                await self._install_prompt_for("action")
                self._emit_route("action_escalate", flow_kind or "?")
                return
            self._emit_route("action", flow_kind or "?")
            self._pending_rag_block = None
            raise StopResponse()

        # ---- Knowledge branch: FAQ shortcut + RAG retrieval in parallel. ----
        # P1-4 — both share the embedding LRU cache, so concurrent execution
        # adds no API-burst risk. If FAQ wins, we cancel retrieval and clear
        # any pending RAG block so the next LLM-bound turn doesn't pick up
        # stale context. Saves ~80–150 ms vs. sequential on every knowledge
        # turn that doesn't FAQ-shortcut.
        if self._is_stale_turn(turn_id):
            self._pending_rag_block = None
            return
        await self._install_prompt_for("full")
        if self._is_stale_turn(turn_id):
            self._pending_rag_block = None
            return

        faq_task = asyncio.create_task(self._faq_matcher.match(text))
        inject_task = asyncio.create_task(
            self._inject_rag_context(turn_ctx, text, turn_id=turn_id)
        )

        faq_hit = None
        injected = False
        try:
            faq_hit = await faq_task
        except Exception:
            logger.exception("FAQ matcher failed — falling through to LLM")
            faq_hit = None

        if faq_hit is not None:
            # FAQ wins — cancel in-flight retrieval and clear any RAG block
            # the inject_task may have already stashed on self.
            logger.info(
                "FAQ shortcut HIT | id=%s | text=%r — bypassing LLM/RAG",
                faq_hit.id, text[:80],
            )
            inject_task.cancel()
            try:
                await inject_task
            except (asyncio.CancelledError, Exception):
                pass
            self._pending_rag_block = None
            await self.session.say(faq_hit.reply, allow_interruptions=True)
            self._emit_route("faq", f"id={faq_hit.id}")
            raise StopResponse()
        else:
            logger.info(
                "FAQ shortcut MISS | text=%r — falling through to LLM/RAG",
                text[:80],
            )

        try:
            injected = await inject_task
        except Exception:
            logger.exception("RAG inject task failed — falling through to LLM")
            injected = False

        if self._is_stale_turn(turn_id):
            self._pending_rag_block = None
            return
        route_name = "knowledge_rag" if injected else "knowledge_no_rag"
        self._emit_route(route_name, intent.kind)
        # Step 0 diagnostic — record exactly what the LLM is about to receive.
        # Only fires on the LLM-bound path; canned/FAQ/action raise StopResponse
        # earlier and never reach the LLM, so logging there would add noise.
        if self._call_id_provider is not None:
            try:
                _log_prompt_graph(turn_ctx, route_name, self._call_id_provider())
            except Exception:
                logger.exception("prompt_graph hook failed (non-fatal)")


# ---------------------------------------------------------------------------
# _extract_caller_number
# SIP trunks (Twilio → LiveKit) attach the caller's phone number as a
# participant attribute.  The exact key varies by SIP provider, so we probe
# the three most common keys in priority order and fall back to "unknown".
# ---------------------------------------------------------------------------
def _extract_caller_number(room: rtc.Room) -> str:
    """Return the E.164 phone number of the SIP caller, or 'unknown'."""
    for participant in room.remote_participants.values():
        # Only inspect SIP participants — skip any browser/SDK participants
        # that may be in the room for monitoring or testing.
        if participant.kind != rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
            continue

        attrs: dict = participant.attributes or {}

        # Probe keys in priority order: most providers send sip.phoneNumber,
        # but fall back to sip.from and then the bare username portion.
        for key in ("sip.phoneNumber", "sip.from", "sip.fromUser"):
            value = attrs.get(key, "").strip()
            if value:
                return value

    return "unknown"


# ---------------------------------------------------------------------------
# _format_transcript
# Converts LiveKit's internal chat/history items into a plain text log that
# is safe to store in Airtable.  Uses getattr() defensively because the
# history item schema may evolve across LiveKit Agents releases.
# Arabic text is passed through as-is — Python strings are Unicode, so RTL
# content is preserved correctly without any special handling.
# ---------------------------------------------------------------------------
def _format_transcript(history_items) -> str:
    """Return a plain-text transcript with ROLE: text lines."""
    lines: list[str] = []
    for item in history_items:
        role: str = (getattr(item, "role", "?") or "?").upper()
        text: str = (getattr(item, "text_content", None) or "").strip()
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# log_to_airtable
# Fires after every call to persist caller number, duration, and full
# transcript.  Deliberately isolated from the call path: any exception here
# is caught and logged, and never propagated — a logging failure must never
# take a live call down with it.
# ---------------------------------------------------------------------------
async def log_to_airtable(
    caller_number: str,
    duration_seconds: int,
    transcript: str,
) -> None:
    """POST a call summary row to the configured Airtable base."""

    # Skip gracefully if credentials were not provided — useful during local
    # development where Airtable may not be configured yet.
    if not AIRTABLE_PAT or not AIRTABLE_BASE_ID:
        logger.warning(
            "Airtable credentials missing — skipping call log "
            "(set AIRTABLE_PAT and AIRTABLE_BASE_ID in .env to enable)"
        )
        return

    url = f"https://api.airtable.com/v0/{AIRTABLE_BASE_ID}/{AIRTABLE_TABLE_NAME}"
    headers = {
        "Authorization": f"Bearer {AIRTABLE_PAT}",
        "Content-Type": "application/json",
    }
    payload = {
        "fields": {
            "caller_number": caller_number,
            "duration_seconds": duration_seconds,
            "transcript": transcript,
            # Airtable date field (no time) only accepts YYYY-MM-DD format.
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        }
    }

    # The entire HTTP block is wrapped so that network errors, Airtable
    # downtime, or malformed responses NEVER raise into the caller and
    # NEVER take the call (or post-call cleanup) down with them.
    try:
        timeout = aiohttp.ClientTimeout(total=10)  # give up after 10 s
        async with aiohttp.ClientSession(timeout=timeout) as http:
            async with http.post(url, headers=headers, json=payload) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    logger.error(
                        "Airtable rejected the call log | status=%d | body=%s",
                        resp.status,
                        body,
                    )
                else:
                    logger.info(
                        "Call log saved to Airtable | caller=%s | duration=%ds",
                        caller_number,
                        duration_seconds,
                    )
    except Exception:
        logger.exception(
            "Unexpected error while logging to Airtable — call data NOT saved",
            exc_info=True,
        )


# ---------------------------------------------------------------------------
# entrypoint — called by the LiveKit worker for every incoming call.
# ---------------------------------------------------------------------------
async def entrypoint(ctx: JobContext) -> None:
    """
    Main entry point invoked by the LiveKit worker when a new room/call arrives.

    ctx holds:
      ctx.room       — the LiveKit room this call lives in
      ctx.agent      — metadata about this worker job
    """
    logger.info(
        "New call received | room=%s | job=%s",
        ctx.room.name,
        ctx.job.id,
    )

    # ------------------------------------------------------------------
    # Phase 0.3 — Kick off the slow preseed + prototype-embedding work as
    # fire-and-forget. prewarm_retriever() (sync, called before any calls)
    # built the singletons and loaded the KB matrix; this completes the
    # warm-up by embedding the 30+ preseed phrases, ~80 intent prototypes,
    # and ~140 FAQ prototypes. Runs in parallel with STT/LLM/TTS construction
    # below and with ctx.connect() — first caller turn benefits from cache
    # hits if its first embed lookup lands after this finishes (~2-9s).
    # ------------------------------------------------------------------
    _bg_prewarm_task = asyncio.create_task(prewarm_background_async())

    # Forward-declare voice_agent so closures registered before its
    # construction (the metrics handler, the STT watchdog) can refer to it
    # by name. Real instance is assigned ~900 lines below; closures only
    # fire after session.start, which is also after that assignment.
    voice_agent: Optional["VoiceAgent"] = None

    # ------------------------------------------------------------------
    # 1. Speech-to-Text (Deepgram)
    # CRITICAL: nova-3 `language="multi"` supports en/es/fr/de/hi/ru/pt/ja/it/nl
    # but DOES NOT include Arabic. With multi mode active, Arabic speech was
    # being mis-transcribed as Hindi (Devanagari script) because Hindi is the
    # phonetically closest language in nova-3's multi set. Setting language="ar"
    # forces the dedicated Arabic acoustic model. English code-switches degrade
    # somewhat under "ar", but Saudi callers speaking Khaleeji is the primary
    # case per the system prompt.
    #
    # If the deployment shifts to mostly-English callers, set STT_LANGUAGE=en in
    # .env. For mixed-language without Arabic, set STT_LANGUAGE=multi.
    # ------------------------------------------------------------------
    # Region migration — set DEEPGRAM_BASE_URL=https://api.eu.deepgram.com/v1/listen
    # for the EU PoP (~150 ms saved on connect from KSA vs us-east default).
    deepgram_base_url = os.getenv("DEEPGRAM_BASE_URL")
    # Boost recognition of domain-specific terms. Nova-3 uses "Keyterm
    # Prompting" (the `keyterm` field), not the legacy `keywords` boost. Just
    # plain term strings — no `:intensifier` suffix. Fixes phonetically-close
    # mishearings: "hours"→"yours"/"odds", "doctor"→"data", "Bupa"→"buper".
    # Note: keyterm is currently English-only on Deepgram's side; when
    # STT_LANGUAGE is "ar" or "multi" we skip it so the request validates.
    # Nova-3 keyterm prompting now supports per-term boosts via ":N" suffix
    # (1=light, 2=medium, 3=heavy). Brand/insurance/location names get heavier
    # weight because they're the most-mishearable and highest-cost-to-confuse.
    # Real spoken variations of KSA insurance/hospital brands. Heaviest weight
    # (:4) on insurance providers since callers mention them often and they
    # share phonemes with common English words ("Bupa"→"buper", "Tawuniya"→
    # "tunisia", "MedGulf"→"med gulf"). Hospital chains get :3.
    # Language priority — job dispatch metadata wins over env var. The
    # frontend (local_test.py / web app / phone-IVR-handler) selects the
    # caller's language BEFORE the room is joined and passes it as a JSON
    # blob in the agent dispatch metadata: {"caller_language": "en"|"ar"}.
    # This lets a single deployment serve both English and Arabic callers
    # without restarting the worker; falls back to STT_LANGUAGE env var when
    # metadata is absent or unparseable (running under `python agent.py dev`
    # with no frontend, automated test harnesses, etc).
    stt_language = os.getenv("STT_LANGUAGE", "en")
    job_metadata_raw = (getattr(ctx.job, "metadata", "") or "").strip()
    if job_metadata_raw:
        try:
            meta = json.loads(job_metadata_raw)
            requested = (meta.get("caller_language") or "").strip().lower()
            if requested in ("en", "ar", "multi"):
                stt_language = requested
                logger.info("STT language from dispatch metadata: %s", stt_language)
            elif requested:
                logger.warning(
                    "Ignoring unsupported caller_language=%r from dispatch metadata; "
                    "falling back to STT_LANGUAGE=%s",
                    requested, stt_language,
                )
        except (ValueError, TypeError) as exc:
            logger.warning(
                "Could not parse dispatch metadata as JSON (%s); using STT_LANGUAGE=%s",
                exc, stt_language,
            )
    # endpointing_ms is language-dependent: Arabic phonology (long vowels /
    # madd, internal pauses, shadda emphasis) cuts trailing phonemes at the
    # English value, so the Arabic sweet spot is lower. English — especially
    # accented/slow speakers — needs more breathing room. turn_handling.
    # endpointing.min_delay=1.1 is still the real semantic debounce window;
    # this value only needs to keep VAD honest.
    #
    # Phase 1.3 follow-up — bumped Arabic from 120 → 200 → 300 ms after a
    # 2026-05-04 call where natural mid-clause pauses were being read as
    # utterance ends, splitting one Arabic sentence into multiple finals.
    #
    # 2026-05-07 — English shaved 350 → 325 ms as part of the WS-stability
    # work. Smaller window means the speech_final packet has less time to
    # be lost to a wedged Deepgram WS between the last interim and the
    # final. 325 still gives accented EN ~75 ms more breathing room than
    # AR (300), so the ~50 ms reduction does not push us into mid-word-cut
    # territory observed below 300 in earlier tuning runs. If EN callers
    # start splitting mid-sentence, revert to 350.
    endpointing_ms = 300 if stt_language == "ar" else 325
    # Build keyterm list from keyterms.py (single source of truth).
    # Placed after stt_language is resolved — build_keyterms() uses it to
    # log context. STT_KEYTERM_EXTEND=1 adds AR-script names, last names,
    # and AR action terms; flag off returns the original list unchanged.
    deepgram_keyterms = _keyterms.build_keyterms(language=stt_language)
    # DEEPGRAM_MODEL — env-overridable so a stalled-WS session can be
    # bisected against a different model without code changes. Defaults
    # to nova-3 (production); set DEEPGRAM_MODEL=nova-2 to test whether
    # a wedged session is nova-3 specific (model-availability /
    # region-rollout issue) vs. a network/auth issue that hits any
    # model. Note: nova-2 doesn't support `keyterm`, so the kwarg is
    # filtered out below for any non-nova-3 model.
    deepgram_model = os.getenv("DEEPGRAM_MODEL", "nova-3").strip() or "nova-3"
    deepgram_kwargs: dict[str, Any] = {
        "model": deepgram_model,
        "language": stt_language,
        "smart_format": True,
        "interim_results": True,
        "endpointing_ms": endpointing_ms,
        "punctuate": True,
        # numerals=True converts "twenty milligrams" → "20 mg" and is useful
        # for phone numbers / insurance IDs / OTPs. BUT: with conversational
        # phone audio it also rewrites "an appointment" → "10 point" because
        # the leading vowel of "an"/"appointment" gets misheard as "ten".
        # Env-gated so number-heavy flows (intake / insurance ID capture) can
        # opt in via STT_NUMERALS=1 while default conversational flow stays
        # word-form. Default OFF to protect the appointment booking path.
        "numerals": os.getenv("STT_NUMERALS", "0") == "1",
        # NOTE: `utterance_end_ms` is a Deepgram REST/WS param but is NOT
        # exposed by the LiveKit plugin's STT.__init__ signature. Passing it
        # raises TypeError and crashes the job at startup. The
        # turn_handling.endpointing.min_delay=0.45 setting on AgentSession
        # already covers the "speech_final never fires" failure mode.
    }
    # Pass keyterms for both EN and AR — nova-3 multilingual handles them in
    # parallel. Previously EN-only; dropping that gate so Arabic callers get
    # the same doctor-name + clinic-term boosts.
    #
    # `keyterm` is a nova-3 feature; passing it on nova-2 raises TypeError
    # at the plugin layer and kills the job at startup. Gate the kwarg by
    # model so the DEEPGRAM_MODEL=nova-2 escape hatch above doesn't
    # crash on launch.
    if deepgram_model.startswith("nova-3"):
        deepgram_kwargs["keyterm"] = deepgram_keyterms
    else:
        logger.info(
            "Deepgram model=%s does not support keyterm; skipping keyterm boost.",
            deepgram_model,
        )
    # NOTE: `keepalive` / `keepalive_interval` are NOT exposed by the LiveKit
    # Deepgram plugin's STT.__init__ (v1.5.6) — the plugin manages WS keepalive
    # internally. Passing them raises TypeError and crashes the job at startup.
    if deepgram_base_url:
        deepgram_kwargs["base_url"] = deepgram_base_url

    # Install the keepalive log handler BEFORE STT creation. The plugin's
    # keepalive_task starts the moment the first WS connects, so any
    # failure during cold-start would be missed if we attached the
    # handler later. configure() is called once the RecoveryEngine
    # exists; until then the handler is armed but its emit() finds
    # _engine and _session both None and no-ops on any match. Safe.
    keepalive_log_handler = _DeepgramKeepaliveHandler()
    logging.getLogger("livekit.plugins.deepgram").addHandler(keepalive_log_handler)

    stt = deepgram.STT(**deepgram_kwargs)

    # ------------------------------------------------------------------
    # 2. Large Language Model (OpenAI)
    # gpt-4o-mini gives a good balance of quality and speed for a phone
    # agent — it's fast enough that the first TTS tokens arrive before
    # the caller notices any gap.
    # temperature=0.6 keeps replies consistent and professional while
    # still sounding natural rather than robotic.
    # Crucially, LiveKit streams LLM tokens directly into TTS as they
    # arrive, so the agent begins speaking before the LLM has finished
    # generating the full reply — this is what makes the conversation
    # feel responsive rather than stilted.
    # ------------------------------------------------------------------
    # gpt-4.1-nano is OpenAI's fastest production model: ~2× lower TTFT than
    # gpt-4.1-mini at comparable quality for short receptionist replies. The
    # KSA→us-east network RTT (~250 ms each way) is unavoidable and dominates
    # the floor here. Model is overridable via env so we can benchmark
    # alternatives (e.g. gpt-4.1-mini, gpt-4o-mini) without code changes.
    # Fix B — max_tokens=80 caps replies at ~5 sentences. Prevents the 30+
    # second monologues we saw before when the LLM treated REFERENCE_BLOCK
    # style examples as a template to follow rather than guidance.
    # Region migration — when AZURE_OPENAI_ENDPOINT is set, route the LLM
    # through Azure (UAE North / Sweden Central / Switzerland North). The
    # plugin keeps its own internal HTTP/2 pool tuned for streaming, so we
    # don't inject the shared RAG-path client here.
    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    azure_llm_deployment = os.getenv("AZURE_OPENAI_LLM_DEPLOYMENT")
    # F — Model + decoding audit.
    #   * Model: gpt-4.1-nano (default). Already faster than gpt-4o-mini at
    #     comparable receptionist quality (≈300–500 ms TTFT advantage on this
    #     prompt size). No swap needed; override via OPENAI_MODEL env var if
    #     benchmarking alternatives.
    #   * Temperature: 0.3 (in F's recommended 0.2–0.4 band). Lowered from
    #     0.6 because 0.6 sampled different "facts" across turns (turn 1
    #     listed specialties that turn 4 contradicted). 0.3 keeps replies
    #     natural while making KB-grounded answers stable across turns.
    #   * max_completion_tokens: 80 → caps replies at ~5 short sentences,
    #     prevents runaway monologues that compound user frustration.
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.3"))
    if azure_endpoint and azure_llm_deployment:
        llm = lk_openai.LLM.with_azure(
            azure_endpoint=azure_endpoint,
            azure_deployment=azure_llm_deployment,
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            temperature=llm_temperature,
            max_completion_tokens=int(os.getenv("LLM_MAX_TOKENS", "60")),
        )
        logger.info(
            "LLM: Azure OpenAI | endpoint=%s | deployment=%s | temp=%.2f",
            azure_endpoint, azure_llm_deployment, llm_temperature,
        )
    else:
        llm = lk_openai.LLM(
            model=os.getenv("OPENAI_MODEL", "gpt-4.1-nano"),
            temperature=llm_temperature,
            max_completion_tokens=int(os.getenv("LLM_MAX_TOKENS", "60")),
        )
        logger.info("LLM: OpenAI public API (legacy path) | temp=%.2f", llm_temperature)

    # ------------------------------------------------------------------
    # 3. Text-to-Speech (OpenAI tts-1 primary, Cartesia sonic-3.5 fallback)
    #
    # Order swapped 2026-05-10 — OpenAI is now primary, Cartesia fallback.
    # Reason: Cartesia account hit credits limit during testing (HTTP 402
    # quota_exceeded on WS handshake). OpenAI tts-1 was the working fallback
    # path that kept calls live during that outage. Until Cartesia credits
    # are restored AND the primary-quality regression is validated, OpenAI
    # is the safer default. To revert (Cartesia primary), swap the list
    # order in TTSFallbackAdapter below.
    #
    # OpenAI tts-1 is non-streaming, so it needs TTSStreamAdapter to unify
    # the output interface. Cartesia streams natively.
    # ------------------------------------------------------------------
    tts_min_sentence_len = int(os.getenv("TTS_MIN_SENTENCE_LEN", "120"))
    raw_tts_openai = TTSStreamAdapter(
        tts=lk_openai.TTS(
            model=os.getenv("OPENAI_TTS_MODEL", os.getenv("OPENAI_TTS_FALLBACK_MODEL", "tts-1")),
            voice=os.getenv("OPENAI_TTS_VOICE", os.getenv("OPENAI_TTS_FALLBACK_VOICE", "alloy")),
            api_key=os.getenv("OPENAI_API_KEY"),
        ),
        sentence_tokenizer=lk_tokenize.blingfire.SentenceTokenizer(
            min_sentence_len=tts_min_sentence_len,
            stream_context_len=20,
            retain_format=True,
        ),
    )
    # Cartesia language code: sonic-3.5 uses "en"/"ar"; "multi" is not a
    # valid Cartesia language — fall back to "en" when STT_LANGUAGE=multi.
    cartesia_language = stt_language if stt_language in ("en", "ar") else "en"
    raw_tts_cartesia = lk_cartesia.TTS(
        model=os.getenv("CARTESIA_MODEL", "sonic-3.5"),
        voice=os.getenv("CARTESIA_VOICE_ID", "a167e0f3-df7e-4d52-a9c3-f949145efdab"),
        language=cartesia_language,
        api_key=os.getenv("CARTESIA_API_KEY"),
        speed=float(os.getenv("CARTESIA_SPEED", "1.0")),
        api_version=os.getenv("CARTESIA_API_VERSION", "2026-03-01"),
    )
    tts = TTSFallbackAdapter(
        tts=[raw_tts_openai, raw_tts_cartesia],
        max_retry_per_tts=int(os.getenv("TTS_MAX_RETRY_PER_TTS", "0")),
    )

    # ------------------------------------------------------------------
    # 4. Voice Activity Detection (Silero)
    # VAD decides "the caller has finished speaking, now hand off to the LLM"
    # — the single biggest lever for conversational feel.
    #
    # The detector itself is loaded once per worker process in prewarm() and
    # cached as a module-level singleton (_VAD_SINGLETON). That moves the
    # ~50-150 ms ONNX graph load off the per-call hot path. The fallback to
    # _vad_warmup_load() keeps the entrypoint runnable in tests and one-off
    # scripts where prewarm() did not run. Tuning rationale for each
    # parameter (min_speech_duration, min_silence_duration,
    # prefix_padding_duration, activation_threshold) is documented in the
    # _vad_warmup_load() docstring near the bottom of this file.
    # ------------------------------------------------------------------
    vad = _VAD_SINGLETON if _VAD_SINGLETON is not None else _vad_warmup_load()

    # ------------------------------------------------------------------
    # 5. Assemble the AgentSession
    # AgentSession is the orchestration loop that wires STT → LLM → TTS
    # together and manages turn-taking throughout the call.
    #
    # Two-layer end-of-turn detection:
    #   - Silero VAD (vad=) handles voice activity: "is this audio voice or silence?"
    #   - MultilingualModel (turn_detection=) handles semantic completion:
    #     "did the caller finish their thought?"
    # Together: agent never cuts callers off mid-sentence AND never sits in
    # dead air after a complete utterance. This is the standard production setup.
    #
    # preemptive_generation=False (Iteration-3 final architecture).
    #   Set to False because every knowledge turn mutates `chat_ctx` via
    #   ephemeral RAG injection in `llm_node`, which forces LiveKit to
    #   cancel and restart the preemptive run — costing one wasted LLM RTT
    #   per turn (~900 ms). On canned/affirm turns, the preemptive run also
    #   fires before our intent classifier finishes, so the LLM is called
    #   even though we raise StopResponse(). With this False, the LLM is
    #   only invoked AFTER routing decides "knowledge", saving 1× LLM RTT
    #   on every canned turn and eliminating the cancel-restart cycle on
    #   knowledge turns.
    #
    # allow_interruptions=True
    #   Barge-in support: if the caller starts speaking while the agent is
    #   talking, the agent stops immediately.  This is expected behaviour on
    #   a phone call and feels unnatural when disabled.
    #
    # min_interruption_words=1 — agent stops on first word. Combined with the
    #   turn-detector model, accidental interruptions from coughs/breath are
    #   rare, so 1 gives the snappiest interrupt feel. Raise to 2 only if you
    #   observe false interrupts in production.
    # ------------------------------------------------------------------
    # turn_handling replaces the deprecated kwargs (allow_interruptions,
    # min_interruption_words, min_endpointing_delay, preemptive_generation)
    # which will be removed in livekit-agents v2.0.
    #
    # min_delay=1.2 — framework-layer debounce that coalesces successive
    # Deepgram finals into a single user turn. Tuning trail: 0.18 → 0.14 →
    # 0.10 → 0.45 → 0.8 → 1.2. Bumped from 0.8 after a 2026-05-03 call where
    # the user paused 1.3 s between "I want to book an" and "appointment for
    # doctor Sara" — the 0.8 window closed first and shipped a half-sentence
    # to the LLM. 1.2 s catches even slow inter-clause thinking pauses while
    # still merging the rapid 3-final bursts that motivated the original
    # bump from 0.10. Cost: ~+400 ms additional perceived EOU latency on top
    # of the prior 0.8 setting; still within budget since LLM ttft ~0.7-1.0 s
    # and TTS ttfb ~1.2-1.5 s dominate. If users complain the agent feels
    # sluggish on quick Q&A, drop to 1.0. If turn-splitting still happens
    # on slower speakers, push to 1.5 (max sensible value before agent
    # feels unresponsive).
    session = AgentSession(
        stt=stt,
        llm=llm,
        tts=tts,
        vad=vad,
        turn_handling={
            # Phase 2 — per-language endpointing.
            # STT_MIN_DELAY_PER_LANG=1 splits the debounce by detected language:
            #   EN 900ms  (faster turnaround; EN speakers pause less mid-clause)
            #   AR 1100ms (conservative; Arabic has longer inter-clausal pauses,
            #              hesitation, and word repetition — cutting too early
            #              truncates the real utterance)
            # Default (flag off): keeps the original 1.2s global value.
            # Set once at session construction; NEVER mutated mid-call.
            "endpointing": {
                "min_delay": (
                    (0.9 if stt_language == "en" else 1.1)
                    if os.getenv("STT_MIN_DELAY_PER_LANG", "0") == "1"
                    else 1.2
                )
            },
            # min_words=3 — was 1, which made interruption fire on any short
            # sound (cough, "mhm", typing, fan) and cut the agent's TTS
            # mid-sentence. 3 words requires real user speech to interrupt.
            # mode=vad — disable the adaptive cloud-ML detector. From KSA its
            # 0.7s inference budget vs ~0.5s RTT to us-east guarantees timeouts
            # mid-call (the framework eventually disables it itself and falls
            # back to VAD anyway, but pollutes logs with APIStatusError).
            "interruption": {"enabled": True, "min_words": 3, "mode": "vad"},
            "preemptive_generation": {"enabled": False},
        },
        # AEC warmup disables interruptions for the first N seconds of every
        # TTS playback so the noise canceller's adaptive filter can lock in.
        # 0.5 s is plenty for BVCTelephony on PSTN audio and lets the caller
        # interrupt early.
        aec_warmup_duration=0.5,
    )

    # Initial keepalive handler configuration. Engine=None for now —
    # if the WS dies before the RecoveryEngine is built, the handler
    # falls back to direct _stt_soft_reset. Re-configured below with
    # the engine reference once it's constructed (only when shadow
    # watchdog and active recovery are enabled).
    keepalive_log_handler.configure(
        engine=None, session=session, deepgram_kwargs=deepgram_kwargs,
    )

    # ------------------------------------------------------------------
    # 6. Metrics collection
    # UsageCollector accumulates token counts and audio durations across
    # the whole call so we can report totals at session end.
    # The "metrics_collected" event fires after every LLM/STT/TTS turn;
    # log_metrics writes a structured line to the logger for live monitoring.
    #
    # We also capture STT, LLM, and TTS timings per turn and publish them
    # to the room so the Streamlit UI can show a live latency table.
    # user_perceived_ms is the number that actually matters — total time
    # from when the caller stops talking to when they hear the first
    # response audio.
    # ------------------------------------------------------------------
    usage_collector = metrics.UsageCollector()

    from livekit.agents.metrics import (
        EOUMetrics, LLMMetrics, STTMetrics, TTSMetrics,
    )

    _current_turn: dict = {}

    # ------------------------------------------------------------------
    # §1 baseline metrics — per-event monotonic timestamps that the
    # MetricsCollectedEvent stream does not expose directly. These let us
    # diagnose Arabic trailing-word truncation (interim → final gap),
    # echo / double-talk (agent speaking ∩ user speaking), and turn-to-turn
    # cadence (EOU_n → EOU_{n+1}). Single-writer per handler, no locks.
    # ------------------------------------------------------------------
    _state_clock: dict = {
        "prev_eou_ts": None,            # monotonic ts of previous turn's EOU
        "user_speaking_start_ts": None,
        "agent_speaking_start_ts": None,
        "overlap_start_ts": None,       # set when agent and user are concurrently speaking
        "overlap_ms_total": 0.0,        # accumulated overlap for the current turn
        "interim_count": 0,             # interim transcripts received before final
        "last_interim_ts": None,        # monotonic ts of most recent interim
        "vad_silence_ts": None,         # monotonic ts at which VAD said user stopped
    }

    def _reset_turn_state() -> None:
        # Called when the user starts speaking — wipes per-turn accumulators
        # but preserves prev_eou_ts so turn-total can still be computed.
        _state_clock["overlap_ms_total"] = 0.0
        _state_clock["overlap_start_ts"] = None
        _state_clock["interim_count"] = 0
        _state_clock["last_interim_ts"] = None
        _state_clock["vad_silence_ts"] = None

    def _record_route(route: str, intent_summary: str) -> None:
        _current_turn["route_decision"] = route
        _current_turn["intent_summary"] = intent_summary

    @session.on("metrics_collected")
    def _on_metrics(ev: MetricsCollectedEvent) -> None:
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

        m = ev.metrics
        if isinstance(m, EOUMetrics):
            _current_turn["eou_delay_ms"]         = round(m.end_of_utterance_delay * 1000, 1)
            _current_turn["transcription_delay_ms"] = round(m.transcription_delay * 1000, 1)
        elif isinstance(m, LLMMetrics):
            _current_turn["llm_ttft_ms"]          = round(m.ttft * 1000, 1)
            _current_turn["llm_total_ms"]         = round(m.duration * 1000, 1)
            _current_turn["llm_prompt_tokens"]    = m.prompt_tokens
            _current_turn["llm_completion_tokens"] = m.completion_tokens
            # Iteration-3 P0-1 verification — surface OpenAI prefix-cache hits
            # so the metrics writer aggregates them and we can prove the
            # ephemeral-injection fix actually warmed the cache.
            cached = getattr(m, "prompt_cached_tokens", None)
            if cached is not None:
                _current_turn["prompt_cached_tokens"] = int(cached)
        elif isinstance(m, TTSMetrics):
            _current_turn["tts_ttfb_ms"]          = round(m.ttfb * 1000, 1)
            _current_turn["tts_total_ms"]         = round(m.duration * 1000, 1)
            # Why: when both primary and fallback TTS fail, the framework
            # still emits a TTSMetrics row with ttfb=-1.0 and duration=0.0.
            # The caller hears silence — a hard UX failure. Detect that
            # signature, emit a structured trace (dataset for Phase 6
            # circuit breakers), force COOLDOWN so the EOU/state machine
            # doesn't loop, and speak a short canned recovery message via
            # the same TTS path (the fallback model usually clears once
            # the primary's transient timeout passes).
            tts_failed = (
                getattr(m, "ttfb", 0) is not None
                and m.ttfb < 0
                and getattr(m, "duration", 0) <= 0
            )
            if tts_failed and voice_agent is not None:
                voice_agent._last_tts_failed = True
                emit_voice_trace(
                    trigger="tts_failure",
                    event_name=None,
                    raw=voice_agent._raw,
                    derived=voice_agent._derived,
                    room=getattr(ctx.room, "name", None),
                    turn_id=voice_agent._turn_id,
                    extra={
                        "model": os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts"),
                        "fallback_model": os.getenv("OPENAI_TTS_FALLBACK_MODEL", "tts-1"),
                        "ttfb_ms": _current_turn.get("tts_ttfb_ms"),
                        "duration_ms": _current_turn.get("tts_total_ms"),
                    },
                )
                # Force COOLDOWN to prevent EOU/state bouncing while we
                # speak the recovery message — without this the state
                # machine can immediately re-evaluate to LISTENING and
                # accept user audio that would cross the recovery prompt.
                try:
                    _now_force = time.monotonic()
                    voice_agent._cooldown_until_ts = _now_force + (TURN_COOLDOWN_MS / 1000.0)
                    voice_agent._turn_state = TurnState.COOLDOWN
                    voice_agent._processing_active = False
                except Exception:
                    logger.debug("tts_failure: force COOLDOWN failed", exc_info=True)
                # Speak a short canned recovery message. Bilingual based
                # on the last user utterance (matches the existing filler
                # pattern at line ~1472). Fire-and-forget — never await
                # inside a metrics handler.
                last_user = getattr(voice_agent, "_last_user_text", "") or ""
                fallback_text = (
                    "لحظة من فضلك" if _is_arabic(last_user)
                    else "One moment please."
                )
                try:
                    session.say(fallback_text, allow_interruptions=True)
                except Exception:
                    logger.warning(
                        "tts_failure recovery prompt failed (call may stay silent)",
                        exc_info=True,
                    )
        elif isinstance(m, STTMetrics):
            _current_turn["stt_audio_seconds"]    = round(m.audio_duration, 2)
            # Phase 1 observability — STTMetrics with non-zero audio means
            # Deepgram processed an audio window. This is our "audio is
            # flowing" proof. Updating last_audio_ts AND last_stt_event_ts
            # lets the tracer / future watchdog distinguish "audio reaching
            # Deepgram" from "Deepgram producing output."
            if voice_agent is not None and getattr(m, "audio_duration", 0) > 0:
                _now_obs = time.monotonic()
                voice_agent._raw.last_audio_ts = _now_obs
                voice_agent._raw.last_stt_event_ts = _now_obs

        # Phase 1 observability — single trace per metrics event.
        if voice_agent is not None:
            metric_kind = type(m).__name__
            emit_voice_trace(
                trigger="event",
                event_name="metrics_collected",
                raw=voice_agent._raw,
                derived=voice_agent._derived,
                room=getattr(ctx.room, "name", None),
                turn_id=voice_agent._turn_id,
                extra={"metric_kind": metric_kind},
            )
            # Phase 2 — re-evaluate turn state after signals updated
            voice_agent._maybe_transition_state(getattr(ctx.room, "name", None))

        # Decide if this turn is "complete" enough to publish:
        #   - knowledge / LLM-bound turns: need both llm_ttft and tts_ttfb
        #   - canned / FAQ / action-flow turns: TTS-only, no LLM, publish on tts_ttfb
        route = _current_turn.get("route_decision", "")
        is_no_llm = route in ("canned", "faq", "action", "action_continue")
        ready = "tts_ttfb_ms" in _current_turn and (
            is_no_llm or "llm_ttft_ms" in _current_turn
        )

        if ready:
            snapshot = dict(_current_turn)
            snapshot["timestamp"] = datetime.now(timezone.utc).isoformat()
            # silence_to_first_audio_ms — the only number callers actually feel.
            snapshot["silence_to_first_audio_ms"] = round(
                snapshot.get("eou_delay_ms", 0)
                + snapshot.get("llm_ttft_ms", 0)
                + snapshot.get("tts_ttfb_ms", 0),
                1,
            )
            # eou_to_llm_ttft_ms — gap between EOU and first LLM token. Useful
            # because it isolates pre-LLM work (intent + FAQ + RAG injection)
            # from the LLM's own TTFT. On knowledge_rag turns this is dominated
            # by retrieval; on canned/faq turns it's near zero.
            if "eou_delay_ms" in snapshot and "llm_ttft_ms" in snapshot:
                snapshot["eou_to_llm_ttft_ms"] = round(
                    snapshot["eou_delay_ms"] + snapshot["llm_ttft_ms"], 1
                )
            # llm-token-to-tts-audio gap — confirms streaming overlap is healthy.
            if "llm_total_ms" in snapshot and "tts_ttfb_ms" in snapshot:
                snapshot["llm_first_token_to_tts_first_audio_ms"] = max(
                    0.0,
                    round(snapshot["tts_ttfb_ms"] - snapshot.get("llm_ttft_ms", 0), 1),
                )
            # §1 baseline — interim_count, agent_speaking_overlap_ms, and
            # turn_total_ms are already frozen into _current_turn at EOU time
            # (see _on_user_state listening branch). stt_final_latency_ms and
            # final_arrived_after_eou_ms are written by _on_user_transcript.
            # All carry through dict(_current_turn) above; no extra work here.
            # Backwards-compat alias used by older dashboards.
            snapshot["user_perceived_ms"] = snapshot["silence_to_first_audio_ms"]
            _turn_metrics.append(snapshot)

            async def _pub_metrics(snap: dict = snapshot) -> None:
                try:
                    import json as _j
                    await ctx.room.local_participant.publish_data(
                        _j.dumps({"type": "metrics", **snap}).encode("utf-8"),
                        reliable=True,
                        topic="metrics",
                    )
                except Exception as exc:
                    logger.debug("Failed to publish metrics: %s", exc)

            asyncio.ensure_future(_pub_metrics())

            # Drain any RAG timings that accumulated during this turn's tool calls
            # and publish each one to the room so the Streamlit UI can display them.
            for rag_record in get_recent_rag_timings():
                async def _pub_rag(rec: dict = rag_record) -> None:
                    try:
                        import json as _j
                        await ctx.room.local_participant.publish_data(
                            _j.dumps(rec).encode("utf-8"),
                            reliable=True,
                            topic="metrics",
                        )
                    except Exception as exc:
                        logger.debug("Failed to publish rag_metrics: %s", exc)
                asyncio.ensure_future(_pub_rag())

            _current_turn.clear()

    # ------------------------------------------------------------------
    # 7. Shutdown callback — post-call logging
    # Initialise call_started_at here so on_shutdown always has a valid
    # timestamp even if ctx.connect() hasn't returned yet.  It is updated
    # to the real connect time below.
    # ------------------------------------------------------------------

    # Fallback timestamp; overwritten with the real value after connect().
    call_started_at: datetime = datetime.now(timezone.utc)

    # Holder for the max-duration task (populated below). Wrapped in a list
    # so the closure can both read it from on_shutdown and write it from
    # the asyncio.create_task() call below.
    _max_duration_task_holder: list = [None]
    # Same pattern for the STT-stall watchdog task — populated after
    # session.start, cancelled here so its pending sleep doesn't outlive
    # the call.
    _stt_watchdog_task_holder: list = [None]
    # Phase 2 — turn-state tick task. Re-evaluates the derived TurnState
    # every TURN_STATE_TICK_MS so time-based transitions (cooldown
    # expiry) fire even when no events are arriving.
    _state_tick_task_holder: list = [None]
    # Phase 3 — shadow watchdog task. Runs the three new evaluators in
    # parallel with the existing _stt_watchdog_loop; trace-only, never
    # triggers recovery. Gated by SHADOW_WATCHDOG_ENABLED at create-task
    # time, so disabling it leaves this slot None.
    _shadow_watchdog_task_holder: list = [None]
    # Phase 3 — references to the constructed watchdogs, kept on the
    # closure so the on_shutdown summary can read each instance's
    # shadow_fire_count without re-importing the package.
    _shadow_watchdogs_holder: list = [None]

    async def on_shutdown() -> None:
        """Flush transcript and usage data to Airtable at end of call."""
        # Signal the shadow runner to exit its tick loop immediately.
        # The task.cancel() below handles asyncio cancellation, but there
        # is a 1–3s gap between session close and on_shutdown being called
        # during which the shadow runner can still fire and trigger soft
        # resets on a dead session. The flag stops that.
        if voice_agent is not None:
            voice_agent._session_closed = True
            # 2026-05-09 — cancel the turn-dispatch watchdog task so its
            # pending asyncio.sleep doesn't become an "asyncio Task was
            # destroyed but it is pending!" warning when the worker tears
            # down. Same pattern as the max-duration timer below.
            t = voice_agent._turn_dispatch_watchdog_task
            if t is not None and not t.done():
                t.cancel()
        # Disarm + detach the keepalive log handler. Disarm first so any
        # log line landing during the in-between window is dropped,
        # then remove from the plugin logger so it doesn't outlive the
        # call (handlers persist on the global logger registry).
        try:
            keepalive_log_handler.disarm()
            logging.getLogger("livekit.plugins.deepgram").removeHandler(
                keepalive_log_handler
            )
        except Exception:
            logger.debug("keepalive_log_handler teardown raised", exc_info=True)
        # Fix C — cancel the max-duration timer so its pending sleep doesn't
        # become an "asyncio Task was destroyed but it is pending!" warning
        # when the worker tears down.
        max_task = _max_duration_task_holder[0]
        if max_task is not None and not max_task.done():
            max_task.cancel()
        watchdog_task = _stt_watchdog_task_holder[0]
        if watchdog_task is not None and not watchdog_task.done():
            watchdog_task.cancel()
        # Phase 2 — cancel the turn-state tick task too
        state_tick_task = _state_tick_task_holder[0]
        if state_tick_task is not None and not state_tick_task.done():
            state_tick_task.cancel()
        # Phase 3 — cancel the shadow watchdog task and emit a per-call
        # summary trace (counts of would-have-fired vs. actual recoveries).
        shadow_task = _shadow_watchdog_task_holder[0]
        if shadow_task is not None and not shadow_task.done():
            shadow_task.cancel()
        try:
            shadow_watchdogs = _shadow_watchdogs_holder[0]
            if shadow_watchdogs:
                emit_shadow_summary(
                    agent_ref=voice_agent,
                    room_name=getattr(ctx.room, "name", None),
                    watchdogs=shadow_watchdogs,
                    emit_voice_trace=emit_voice_trace,
                    # Phase 3.5 — validation thresholds piped from env so
                    # the shadow_summary report includes per-watchdog
                    # precision/recall and the readiness flag.
                    match_window_s=WATCHDOG_MATCH_WINDOW_S,
                    min_recall=WATCHDOG_READY_MIN_RECALL,
                    max_false_positive_rate=WATCHDOG_READY_MAX_FPR,
                )
        except Exception:
            logger.debug("emit_shadow_summary at shutdown failed", exc_info=True)

        # Calculate how long the call actually lasted.
        duration = int((datetime.now(timezone.utc) - call_started_at).total_seconds())

        caller = _extract_caller_number(ctx.room)
        transcript = _format_transcript(session.history.items)

        logger.info(
            "Call ended | caller=%s | duration=%ds | transcript_chars=%d",
            caller,
            duration,
            len(transcript),
        )

        # Log token/audio usage totals.  Wrapped separately so a missing
        # UsageCollector summary never blocks the Airtable write below.
        try:
            summary = usage_collector.get_summary()
            logger.info("Usage summary | %s", summary)
        except Exception:
            logger.exception("Could not retrieve usage summary")

        # §5.3 — drain action-flow persistence tasks before further teardown.
        # Tightened from 3s → 1s so we stay well within LiveKit's shutdown-ack
        # window (~5s default). Anything still pending after that is logged
        # and abandoned so we don't block the worker from accepting the next call.
        try:
            mgr = getattr(voice_agent, "_flow_manager", None)
            if mgr is not None:
                await mgr.aclose(timeout=1.0)
        except Exception:
            logger.exception("Failed to drain ActionFlowManager (non-fatal)")

        # §1 baseline — dump per-turn snapshots and p50/p95-by-route to
        # metrics/run_<ts>.json. Offloaded to a worker thread so the JSON
        # serialisation + disk write does not extend the shutdown-ack window.
        try:
            await asyncio.to_thread(_write_metrics_run)
        except Exception:
            logger.exception("Failed to write metrics run file (non-fatal)")

        # Airtable call-log disabled for now — re-enable by uncommenting.
        # await log_to_airtable(caller, duration, transcript)

    def _write_metrics_run() -> None:
        if not _turn_metrics:
            return
        metrics_dir = Path(__file__).parent / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        # Group snapshots by route for per-route aggregation. Routes with
        # only 1 sample skip percentile reporting (statistics.quantiles
        # needs ≥ 2 datapoints).
        by_route: dict[str, list[dict]] = defaultdict(list)
        for snap in _turn_metrics:
            route = snap.get("route_decision", "unknown")
            by_route[route].append(snap)

        agg_fields = [
            "silence_to_first_audio_ms",
            "eou_delay_ms",
            "transcription_delay_ms",
            "stt_final_latency_ms",
            "eou_to_llm_ttft_ms",
            "llm_ttft_ms",
            "tts_ttfb_ms",
            "turn_total_ms",
            "final_arrived_after_eou_ms",
            "interim_count",
            "prompt_cached_tokens",
            "llm_prompt_tokens",
            "agent_speaking_overlap_ms",
        ]

        def _percentiles(values: list[float]) -> dict:
            if not values:
                return {}
            if len(values) == 1:
                return {"n": 1, "p50": round(values[0], 1), "p95": round(values[0], 1)}
            qs = statistics.quantiles(sorted(values), n=20, method="inclusive")
            return {
                "n": len(values),
                "p50": round(statistics.median(values), 1),
                "p95": round(qs[18], 1),  # 19th of 19 cut-points = 95th percentile
            }

        aggregates = {}
        for route, snaps in by_route.items():
            route_agg = {}
            for field in agg_fields:
                vals = [s[field] for s in snaps if isinstance(s.get(field), (int, float))]
                if vals:
                    route_agg[field] = _percentiles([float(v) for v in vals])
            aggregates[route] = route_agg

        run_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = metrics_dir / f"run_{run_ts}.json"
        out_path.write_text(json.dumps({
            "run_started_at": call_started_at.isoformat(),
            "run_ended_at": datetime.now(timezone.utc).isoformat(),
            "turn_count": len(_turn_metrics),
            "aggregates_by_route": aggregates,
            "turns": list(_turn_metrics),
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Wrote metrics run | path=%s | turns=%d", out_path, len(_turn_metrics))

    # Register BEFORE session.start() so the callback is wired up even if
    # startup fails mid-way.  LiveKit's shutdown hooks fire reliably whether
    # the call ends normally, the caller hangs up, or the worker crashes —
    # which is exactly when flushing the transcript matters most.
    ctx.add_shutdown_callback(on_shutdown)

    # ------------------------------------------------------------------
    # 8. Max-duration cost-protection timer
    # Runs in the background for the lifetime of the call.  If the caller
    # is still connected after MAX_CALL_DURATION_SECONDS, we shut the room
    # down cleanly (triggering on_shutdown and Airtable logging as normal).
    # asyncio.create_task() is non-blocking — execution continues immediately
    # to session.start() while the timer ticks in the background.
    # ------------------------------------------------------------------
    async def hangup_after_max_duration() -> None:
        try:
            await asyncio.sleep(MAX_CALL_DURATION_SECONDS)
        except asyncio.CancelledError:
            return  # cancelled cleanly by on_shutdown
        logger.warning(
            "Max call duration of %ds reached — forcing shutdown",
            MAX_CALL_DURATION_SECONDS,
        )
        ctx.shutdown(reason="max call duration reached")

    _max_duration_task_holder[0] = asyncio.create_task(hangup_after_max_duration())

    # ------------------------------------------------------------------
    # 9. Connect to the LiveKit room
    # ctx.connect() joins the room and starts receiving the caller's audio
    # track.  Everything before this line is pure setup — no audio flows
    # until connect() returns.
    # ------------------------------------------------------------------
    await ctx.connect()
    # Update to the real connect time now that we're actually in the room.
    call_started_at = datetime.now(timezone.utc)
    logger.info("Connected to room | started_at=%s", call_started_at.isoformat())

    # Wait for the caller's audio track to be fully connected before starting
    # the pipeline.  Without this, session.start() and generate_reply() can
    # fire before the SIP participant has joined, causing the opening greeting
    # to be clipped or dropped entirely on the first call.
    participant = await ctx.wait_for_participant()
    logger.info("Caller joined | identity=%s | kind=%s", participant.identity, participant.kind)

    # ------------------------------------------------------------------
    # 10. Live transcript data-channel publishers
    # These handlers publish each completed turn to the LiveKit room's data
    # channel on the topic "transcript" so that local_test.py (Streamlit)
    # can subscribe and display the conversation in real time.
    # They have zero effect on real phone calls — Twilio doesn't subscribe
    # to LiveKit data channels, so it's safe and free to leave these on in
    # production.
    # ------------------------------------------------------------------

    import json as _json

    def _pub_debug(payload: dict) -> None:
        """Schedule an async publish_data call on the running event loop."""
        async def _send():
            try:
                await ctx.room.local_participant.publish_data(
                    _json.dumps(payload).encode("utf-8"),
                    reliable=True,
                    topic="debug",
                )
            except Exception as exc:
                logger.debug("Failed to publish debug event: %s", exc)
        asyncio.ensure_future(_send())

    @session.on("user_state_changed")
    def _on_user_state(ev) -> None:
        state = str(getattr(ev, "new_state", "")).split(".")[-1].lower()
        now = time.monotonic()
        if state == "speaking":
            _pub_debug({"node": "speech_start", "label": "🎤 VAD: user speaking"})
            # New turn — wipe per-turn accumulators. prev_eou_ts is preserved
            # so turn_total_ms can be computed when this turn's EOU fires.
            _reset_turn_state()
            _state_clock["user_speaking_start_ts"] = now
            # STT-stall watchdog: arm. User is actively speaking per VAD.
            # Mirror the timestamp in two places on the agent:
            #   - _stt_user_speaking_since: cleared by the listening branch;
            #     used by the live watchdog to detect "speaking-and-no-output."
            #   - _stt_last_speaking_start_ts: NOT cleared; used by the
            #     stale-transcript guard so it can still anchor to a real
            #     speaking event after VAD has armed and disarmed.
            if voice_agent is not None:
                voice_agent._stt_user_speaking_since = now
                voice_agent._stt_last_speaking_start_ts = now
                # Phase 1 observability — RawSignals VAD speaking edge +
                # per-turn activation counter (just increment; we capture
                # and reset at the EOU/quiet edge below). Also stash the
                # "ages at turn start" so we can see how stale the STT /
                # TTS state was at the moment this turn began. Only write
                # if the field isn't already present in _current_turn —
                # multiple speaking edges within one logical turn should
                # not overwrite the first one's snapshot.
                voice_agent._raw.last_vad_speaking_ts = now
                voice_agent._vad_activations_in_turn += 1
                fa = _ms_since(now, voice_agent._raw.last_final_ts)
                if fa is not None:
                    _current_turn["final_age_at_turn_start_ms"] = fa
                ta = _ms_since(now, voice_agent._raw.last_tts_played_ts)
                if ta is not None:
                    _current_turn["tts_played_age_at_turn_start_ms"] = ta
            # If agent was still speaking when user started, that is overlap
            # (echo or barge-in) — start the timer.
            if _state_clock["agent_speaking_start_ts"] is not None:
                _state_clock["overlap_start_ts"] = now
        elif state in ("listening", "away"):
            _pub_debug({"node": "speech_end", "label": "✂️ VAD: user stopped → STT processing"})
            _state_clock["vad_silence_ts"] = now
            # STT-stall watchdog: disarm. User stopped speaking per VAD,
            # so silence is now legitimate (waiting for agent reply).
            if voice_agent is not None:
                voice_agent._stt_user_speaking_since = 0.0
                # Phase 1 observability — RawSignals VAD quiet edge
                voice_agent._raw.last_vad_quiet_ts = now
                # Tier-3 follow-up — STTNoFinalWatchdog anchor. Mirror of
                # the VAD speaking-end edge. Read by the watchdog to detect
                # "speech ended cleanly, final transcript never arrived".
                # Written here (not on `last_vad_quiet_ts`) so the watchdog
                # has a dedicated, semantic timestamp that doesn't depend on
                # the broader vad_quiet_ts being repurposed elsewhere.
                voice_agent._stt_last_speaking_end_ts = now
                voice_agent._raw.last_speaking_end_ts = now
                voice_agent._raw.vad_epoch_id = voice_agent._raw.epoch_id
            # Compute turn-to-turn cadence (EOU_n → EOU_{n+1}) — first turn skips.
            if _state_clock["prev_eou_ts"] is not None:
                _current_turn["turn_total_ms"] = round(
                    (now - _state_clock["prev_eou_ts"]) * 1000.0, 1
                )
            _state_clock["prev_eou_ts"] = now
            # Close any open overlap window — user has stopped.
            if _state_clock["overlap_start_ts"] is not None:
                _state_clock["overlap_ms_total"] += now - _state_clock["overlap_start_ts"]
                _state_clock["overlap_start_ts"] = None
            _state_clock["user_speaking_start_ts"] = None
            # Freeze interim_count and overlap into the in-flight turn snapshot
            # right at EOU. If a fast barge-in resets _state_clock before this
            # turn's metrics publish, _current_turn still has the right values.
            _current_turn["interim_count"] = _state_clock["interim_count"]
            _current_turn["agent_speaking_overlap_ms"] = round(
                _state_clock["overlap_ms_total"] * 1000.0, 1
            )
            # Phase 1.4 — capture observability fields at EOU, then reset
            # the activation counter for the next turn.
            if voice_agent is not None:
                _current_turn["vad_activations_in_turn"] = (
                    voice_agent._vad_activations_in_turn
                )
                _current_turn["interim_rate_at_eou"] = round(
                    voice_agent._derived.interim_rate_per_10s(now), 2
                )
                voice_agent._vad_activations_in_turn = 0

        # Phase 1 observability — emit trace event for every VAD state change.
        if voice_agent is not None:
            emit_voice_trace(
                trigger="event",
                event_name="user_state_changed",
                raw=voice_agent._raw,
                derived=voice_agent._derived,
                room=getattr(ctx.room, "name", None),
                turn_id=voice_agent._turn_id,
                extra={"new_state": state},
            )
            # Phase 2 — re-evaluate turn state after VAD edge
            voice_agent._maybe_transition_state(getattr(ctx.room, "name", None))

    @session.on("agent_state_changed")
    def _on_agent_state(ev) -> None:
        raw   = getattr(ev, "new_state", getattr(ev, "state", "unknown"))
        state = str(raw).split(".")[-1].lower()   # "listening" | "thinking" | "speaking"
        now = time.monotonic()
        icons = {"listening": "👂", "thinking": "🧠", "speaking": "🔊"}
        descs = {
            "listening": "Agent listening",
            "thinking":  "LLM processing…",
            "speaking":  "TTS playing response",
        }
        _pub_debug({
            "node":  "agent_state",
            "state": state,
            "label": f"{icons.get(state, '•')} {descs.get(state, state)}",
        })
        # Track agent-speaking edges so we can detect echo / double-talk
        # (agent_speaking ∩ user_speaking concurrently → overlap).
        prior_was_speaking = _state_clock["agent_speaking_start_ts"] is not None
        if state == "speaking":
            _state_clock["agent_speaking_start_ts"] = now
            if _state_clock["user_speaking_start_ts"] is not None:
                _state_clock["overlap_start_ts"] = now
            # Phase 1 observability — RawSignals agent speaking edge
            if voice_agent is not None:
                voice_agent._raw.last_agent_speaking_ts = now
        else:
            # Leaving the speaking state — close any open overlap window.
            if _state_clock["overlap_start_ts"] is not None:
                _state_clock["overlap_ms_total"] += now - _state_clock["overlap_start_ts"]
                _state_clock["overlap_start_ts"] = None
            _state_clock["agent_speaking_start_ts"] = None
            # Phase 1 observability — RawSignals agent quiet edge.
            # If we just left "speaking" specifically (rather than transitioning
            # between two non-speaking states like thinking↔listening), this is
            # also the natural TTS-done signal — record it so future watchdog
            # logic can know how long ago the agent stopped speaking without
            # threading an additional callback through wait_for_playout.
            if voice_agent is not None:
                voice_agent._raw.last_agent_quiet_ts = now
                if prior_was_speaking:
                    voice_agent._raw.last_tts_played_ts = now
                    # 2026-05-08 instrumentation — arm a one-shot flag so
                    # the next STT event after this TTS-end emits a
                    # post_tts_first_stt trace with the gap. Tests the
                    # hypothesis that STT goes silent for several seconds
                    # after long TTS playback.
                    #
                    # Re-armed unconditionally on each TTS-playback-end:
                    # the timestamp here is "audio actually finished
                    # playing" (agent_state speaking→non-speaking edge),
                    # not "Cartesia finished generating" (which can lead
                    # the playback by seconds). So overwriting on each
                    # TTS end gives us the most-recent-actual-silence
                    # boundary, which is what the metric is measuring.
                    voice_agent._post_tts_gap_pending = True
                    voice_agent._last_tts_end_ts = now

        # Phase 1 observability — emit trace event for every agent state change.
        if voice_agent is not None:
            # Phase 2 — clear `processing_active` when the agent actually
            # starts speaking (PROCESSING → SPEAKING transition is implicit).
            if state == "speaking":
                voice_agent._processing_active = False
            emit_voice_trace(
                trigger="event",
                event_name="agent_state_changed",
                raw=voice_agent._raw,
                derived=voice_agent._derived,
                room=getattr(ctx.room, "name", None),
                turn_id=voice_agent._turn_id,
                extra={"new_state": state},
            )
            # Phase 2 — re-evaluate turn state after agent edge
            voice_agent._maybe_transition_state(getattr(ctx.room, "name", None))

    @session.on("user_input_transcribed")
    def _on_user_transcript(ev) -> None:
        transcript = getattr(ev, "transcript", "")
        is_final   = getattr(ev, "is_final", False)
        now = time.monotonic()
        # STT-stall watchdog: any transcript event (interim OR final) is
        # proof Deepgram's inference path is alive. We MUST update before
        # the `if not is_final: return` early-out below, so that interim
        # events count too. Otherwise a long continuous user utterance
        # (8+ s of speech that produces interims but no finals yet) would
        # false-trigger the watchdog. Real Deepgram on healthy audio
        # emits interims within ~500ms of speech start.
        if voice_agent is not None:
            voice_agent._stt_last_transcript_ts = now
            # Phase 1 observability — RawSignals + rolling event log for
            # rate calculation. Writes happen for both interim and final.
            voice_agent._raw.last_stt_event_ts = now
            if is_final:
                voice_agent._raw.last_final_ts = now
                voice_agent._stt_event_log.append((now, "final"))
            else:
                voice_agent._raw.last_interim_ts = now
                voice_agent._stt_event_log.append((now, "interim"))
            # 2026-05-08 instrumentation — if a TTS-end is pending its
            # post-TTS gap measurement, this is the first STT event
            # after that TTS end. Emit a structured trace + INFO log
            # so the gap is grep-able. Tests post-TTS desync hypothesis:
            # normal pattern is 200-600 ms; case=B failure mode would
            # show 8-20 s here.
            if getattr(voice_agent, "_post_tts_gap_pending", False):
                tts_end_ts = float(getattr(voice_agent, "_last_tts_end_ts", 0.0) or 0.0)
                if tts_end_ts > 0:
                    gap_ms = (now - tts_end_ts) * 1000.0
                    logger.info(
                        "post_tts_first_stt | gap_ms=%.0f kind=%s",
                        gap_ms, "final" if is_final else "interim",
                    )
                    try:
                        emit_voice_trace(
                            trigger="post_tts_first_stt",
                            event_name=None,
                            raw=voice_agent._raw,
                            derived=voice_agent._derived,
                            room=getattr(ctx.room, "name", None),
                            turn_id=voice_agent._turn_id,
                            extra={
                                "gap_ms": round(gap_ms, 1),
                                "kind": "final" if is_final else "interim",
                            },
                        )
                    except Exception:
                        logger.debug("post_tts_first_stt trace emit failed", exc_info=True)
                voice_agent._post_tts_gap_pending = False
            # 2026-05-09 turn-dispatch watchdog (Stage 1 + Stage 2).
            # Stage 1: log all relevant signals on every is_final intake so
            # the wedge mechanism can be identified from one test call.
            # Stage 2: schedule a cancel-and-replace delayed check that
            # detects "framework didn't dispatch the turn within EOU window".
            #
            # REQUIRES: `now` above is time.monotonic(). Verified at handler
            # init (line ~3983); consistency required by the comparison
            # inside _check_turn_dispatched.
            if is_final:
                logger.info(
                    "transcript_final_diag | turn_state=%s processing_active=%s drop=%s "
                    "vad_speaking_age=%.2f vad_quiet_age=%.2f "
                    "agent_speaking_age=%.2f agent_quiet_age=%.2f tts_played_age=%.2f",
                    voice_agent._turn_state.value,
                    voice_agent._processing_active,
                    voice_agent._drop_current_turn,
                    (now - voice_agent._raw.last_vad_speaking_ts)   if voice_agent._raw.last_vad_speaking_ts   > 0 else -1,
                    (now - voice_agent._raw.last_vad_quiet_ts)      if voice_agent._raw.last_vad_quiet_ts      > 0 else -1,
                    (now - voice_agent._raw.last_agent_speaking_ts) if voice_agent._raw.last_agent_speaking_ts > 0 else -1,
                    (now - voice_agent._raw.last_agent_quiet_ts)    if voice_agent._raw.last_agent_quiet_ts    > 0 else -1,
                    (now - voice_agent._raw.last_tts_played_ts)     if voice_agent._raw.last_tts_played_ts     > 0 else -1,
                )
                voice_agent._final_intake_seq += 1
                my_seq = voice_agent._final_intake_seq
                my_ts = now
                prev_task = voice_agent._turn_dispatch_watchdog_task
                if prev_task is not None and not prev_task.done():
                    prev_task.cancel()
                try:
                    voice_agent._turn_dispatch_watchdog_task = asyncio.get_running_loop().create_task(
                        voice_agent._check_turn_dispatched(my_seq, my_ts),
                        name="turn_dispatch_watchdog",
                    )
                except RuntimeError:
                    # No running loop (partial shutdown). Skip silently;
                    # the next final's intake will retry.
                    pass
        # Always push interim to debug channel so the UI shows typing-style feedback.
        _pub_debug({
            "node":     "stt",
            "is_final": is_final,
            "label":    f"{'✅ STT final' if is_final else '⌛ STT interim'}: {transcript[:80]}",
        })
        if not is_final:
            _state_clock["interim_count"] += 1
            _state_clock["last_interim_ts"] = now
            return
        # Final transcript arrived — compute timing diagnostics that the
        # MetricsCollectedEvent stream does not expose directly.
        last_interim_ts = _state_clock["last_interim_ts"]
        if last_interim_ts is not None:
            _current_turn["stt_final_latency_ms"] = round(
                max(0.0, (now - last_interim_ts) * 1000.0), 1
            )
        vad_silence_ts = _state_clock["vad_silence_ts"]
        if vad_silence_ts is not None:
            # Negative would mean Deepgram-final beat VAD-silence — clamp to 0
            # since negative values aren't meaningful for this debounce diagnostic.
            _current_turn["final_arrived_after_eou_ms"] = round(
                max(0.0, (now - vad_silence_ts) * 1000.0), 1
            )
        # Publish finalised transcript to the transcript channel for the chat view.
        async def _send_user_turn():
            try:
                await ctx.room.local_participant.publish_data(
                    _json.dumps({"role": "user", "text": transcript}).encode("utf-8"),
                    reliable=True,
                    topic="transcript",
                )
            except Exception as exc:
                logger.debug("Failed to publish user transcript: %s", exc)
        asyncio.ensure_future(_send_user_turn())

        # Phase 1 observability — trace every final transcript so the
        # JSONL has a full speech timeline. Interims are not traced (too
        # noisy); rate is captured via the rolling deque instead.
        if voice_agent is not None:
            # Phase 2 — final transcript opens the PROCESSING window.
            # Cleared when agent_state flips to "speaking".
            voice_agent._processing_active = True
            emit_voice_trace(
                trigger="event",
                event_name="final_transcript",
                raw=voice_agent._raw,
                derived=voice_agent._derived,
                room=getattr(ctx.room, "name", None),
                turn_id=voice_agent._turn_id,
                extra={"transcript_preview": transcript[:120]},
            )
            # Phase 2 — re-evaluate turn state after final transcript
            voice_agent._maybe_transition_state(getattr(ctx.room, "name", None))

    @session.on("conversation_item_added")
    def _on_conversation_item(ev) -> None:
        # Fires when the agent finishes a turn. We only publish assistant
        # turns — user turns are already covered by _on_user_transcript.
        item = getattr(ev, "item", None)
        if not item or getattr(item, "role", None) != "assistant":
            return
        text = (getattr(item, "text_content", None) or "").strip()
        if not text:
            return
        _pub_debug({"node": "llm_done", "label": f"💬 LLM reply ready ({len(text)} chars)"})
        async def _send_agent_turn():
            try:
                await ctx.room.local_participant.publish_data(
                    _json.dumps({"role": "assistant", "text": text}).encode("utf-8"),
                    reliable=True,
                    topic="transcript",
                )
            except Exception as exc:
                logger.debug("Failed to publish agent transcript: %s", exc)
        asyncio.ensure_future(_send_agent_turn())

    # ------------------------------------------------------------------
    # 11. Start the agent session
    # session.start() attaches the pipeline to the room and begins the
    # STT → LLM → TTS loop.
    #
    # noise_cancellation.BVC() applies Krisp's flagship Background Voice
    # Cancellation model. It runs a deep neural network that identifies the
    # dominant near-field voice and SUPPRESSES OTHER HUMAN VOICES in the same
    # audio stream — solving the bystander-voice problem (TV, family members,
    # office chatter) that BVCTelephony does not address. Also removes
    # typing, doors, AC hum, traffic. Adds <30 ms latency.
    #
    # Replaced BVCTelephony() — that model targets narrowband telephony
    # artifacts (line hum, codec noise) but does NOT remove competing human
    # voices. Live calls showed the agent generating false turns from
    # background speech while the primary user was silent.
    #
    # If you ever route calls through PSTN-only narrowband (8 kHz) and hear
    # voice quality degrade, switch back to BVCTelephony() — it's tuned for
    # that codec. For broadband / VoIP / WebRTC (the default LiveKit path),
    # BVC() is strictly better.
    #
    # NOISE_CANCELLATION env override — bisect tool, not a permanent
    # toggle. Set NOISE_CANCELLATION=off to skip BVC for one test call
    # when the symptom is "transcripts arrive but content is wrong on
    # clean audio." BVC has been observed to over-suppress voiced
    # frames when the noise floor is unusually quiet (lab / studio /
    # local mic test), leaving Deepgram with chopped fragments that
    # the model fills in with filler-word priors. If transcripts get
    # correct with BVC off, BVC tuning is the issue. Default stays
    # BVC so production behavior is unchanged.
    # ------------------------------------------------------------------
    _nc_mode = os.getenv("NOISE_CANCELLATION", "bvc").strip().lower()
    if _nc_mode == "off":
        _nc_for_room = None
        logger.warning(
            "NOISE_CANCELLATION=off — BVC disabled for this run. "
            "Prod default is BVC; revert by unsetting the env var."
        )
    elif _nc_mode == "bvc_telephony":
        _nc_for_room = noise_cancellation.BVCTelephony()
        logger.info("NOISE_CANCELLATION=bvc_telephony — narrowband BVC variant.")
    else:
        _nc_for_room = noise_cancellation.BVC()
    # ------------------------------------------------------------------
    # Persistence callback for action flows. Records bookings/cancellations
    # to Airtable on the same table used for call logs, with a "kind" tag so
    # downstream queries can filter. Wrapped in try/except so a logging
    # failure can never break a live booking flow.
    # ------------------------------------------------------------------
    async def _persist_action(record: dict) -> None:
        if not AIRTABLE_PAT or not AIRTABLE_BASE_ID:
            logger.info("Action record (Airtable disabled): %s", record)
            return
        url = f"https://api.airtable.com/v0/{AIRTABLE_BASE_ID}/{AIRTABLE_TABLE_NAME}"
        headers = {
            "Authorization": f"Bearer {AIRTABLE_PAT}",
            "Content-Type": "application/json",
        }
        payload = {
            "fields": {
                "kind": record.get("kind", "action"),
                "transcript": str(record),
                "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            }
        }
        try:
            # §5.1 — tightened from 10s to 2s. Airtable normally responds in
            # well under 500ms; anything beyond 2s is a hang and should not
            # be allowed to occupy a slot in the manager's task registry.
            timeout = aiohttp.ClientTimeout(total=2)
            async with aiohttp.ClientSession(timeout=timeout) as http:
                async with http.post(url, headers=headers, json=payload) as resp:
                    if resp.status >= 400:
                        body = await resp.text()
                        logger.warning(
                            "Airtable rejected action record | status=%d | body=%s",
                            resp.status, body,
                        )
        except asyncio.TimeoutError:
            logger.warning("Persist action to Airtable timed out (>2s) | kind=%s", record.get("kind", "?"))
        except Exception:
            logger.exception("Persist action to Airtable failed (non-fatal)")

    voice_agent = VoiceAgent(
        intent_classifier=get_intent_classifier(),
        faq_matcher=get_faq_matcher(),
        persistence_callback=_persist_action,
        route_observer=_record_route,
        # Iteration-2 echo-drop input — return the live overlap_ms_total in
        # seconds. Frozen into _current_turn at EOU, so by the time
        # on_user_turn_completed runs this reflects the just-finished turn.
        overlap_provider=lambda: float(_state_clock.get("overlap_ms_total") or 0.0),
        # Iteration-3 Step 0 — call_id used as the prompt_graph_*.json filename.
        # Room name is the canonical per-call identifier (already in the metric
        # publish stream).
        call_id_provider=lambda: getattr(ctx.room, "name", "unknown"),
    )
    # Wire the Deepgram kwargs the agent needs for the stale-transcript
    # escalation soft-reset path. Kept off the constructor signature so the
    # VoiceAgent class stays decoupled from Deepgram-specific config.
    voice_agent._deepgram_kwargs = deepgram_kwargs

    # 2026-05-09 — mirror the framework's min_delay onto the agent so the
    # turn-dispatch watchdog can compute its wait window correctly. MUST
    # match the literal expression at the AgentSession() construction site
    # above (search for "STT_MIN_DELAY_PER_LANG"). If you change one, change
    # both — there's no shared constant yet.
    voice_agent._min_endpointing_delay = (
        (0.9 if stt_language == "en" else 1.1)
        if os.getenv("STT_MIN_DELAY_PER_LANG", "0") == "1"
        else 1.2
    )

    # STT epoch hook — fires on every Deepgram WS (re)connect via the
    # class-level patch installed at module import time. The first call
    # advances the epoch from 0 → 1 (initial connect); subsequent calls
    # mark each reconnect after a WS failure. See VoiceAgent._advance_stt_epoch
    # for what the hook does and why this state-scoping fix is necessary.
    stt._on_ws_open = voice_agent._advance_stt_epoch

    await session.start(
        room=ctx.room,
        agent=voice_agent,
        room_input_options=RoomInputOptions(
            noise_cancellation=_nc_for_room,
        ),
    )

    # STT-stall watchdog. Detects the failure mode seen on 2026-05-05 where
    # the Deepgram WS stayed open and acknowledged 5s audio chunks for 54s
    # while emitting zero transcripts — total dead air to the caller.
    # Two-stage recovery: try a soft swap (new STT instance) first; on any
    # failure escalate to session.aclose() so the frontend reconnects.
    #
    # Phase 4 — gated by LEGACY_WATCHDOG_ENABLED. Default OFF; the new
    # RecoveryEngine + active watchdog runner own recovery once Phase 4
    # canary stages have rolled out. Set the env var =1 to re-arm the
    # original loop as a belt-and-suspenders fallback during early
    # canary stages (RECOVERY_MODE=log_only or =soft).
    if LEGACY_WATCHDOG_ENABLED:
        _stt_watchdog_task_holder[0] = asyncio.create_task(
            _stt_watchdog_loop(voice_agent, session, ctx, deepgram_kwargs)
        )
        logger.info("Phase 4: legacy _stt_watchdog_loop is ENABLED (LEGACY_WATCHDOG_ENABLED=1)")
    else:
        logger.info("Phase 4: legacy _stt_watchdog_loop is disabled (default).")

    # Phase 2 — turn-state tick. Re-evaluates the derived TurnState on a
    # fixed interval so time-based transitions (specifically cooldown
    # expiry) fire even when no Deepgram/VAD/agent events are arriving.
    # Pure observability in this phase: the loop only calls
    # _maybe_transition_state, which logs but does not change behaviour.
    async def _turn_state_tick_loop(agent_ref, room_name: Optional[str]) -> None:
        period_s = TURN_STATE_TICK_MS / 1000.0
        while True:
            try:
                await asyncio.sleep(period_s)
            except asyncio.CancelledError:
                return
            try:
                if agent_ref is None:
                    continue
                agent_ref._maybe_transition_state(room_name)
            except Exception:
                logger.debug("turn_state_tick: maybe_transition raised", exc_info=True)

    _state_tick_task_holder[0] = asyncio.create_task(
        _turn_state_tick_loop(voice_agent, getattr(ctx.room, "name", None))
    )

    # Phase 3 — shadow watchdog. Constructs the three evaluators with
    # env-configured thresholds and runs them on a 2-second tick.
    #
    # Phase 4 — when ACTIVE_RECOVERY_ENABLED=1, also constructs a
    # RecoveryEngine and tells the runner which watchdogs may drive
    # active recovery. The runner stays trace-only for any watchdog
    # NOT in the active set. RECOVERY_MODE controls how aggressive the
    # engine is when it does fire (shadow|log_only|soft|active).
    #
    # Disable cleanly via env: SHADOW_WATCHDOG_ENABLED=0
    if SHADOW_WATCHDOG_ENABLED:
        try:
            _shadow_watchdogs = build_default_watchdogs(
                hard_timeout_s=WATCHDOG_HARD_TIMEOUT_S,
                warning_timeout_s=WATCHDOG_WARNING_TIMEOUT_S,
                vad_mismatch_s=WATCHDOG_VAD_MISMATCH_S,
                partial_freeze_rate=WATCHDOG_PARTIAL_FREEZE_RATE,
                cooldown_s=WATCHDOG_COOLDOWN_S,
                freeze_sustained_speech_s=WATCHDOG_FREEZE_SUSTAINED_SPEECH_S,
                freeze_sustained_low_rate_s=WATCHDOG_FREEZE_SUSTAINED_LOW_RATE_S,
            )
            # Tier-3 follow-up — append STTNoFinalWatchdog. Built outside the
            # legacy factory so the factory signature stays unchanged for
            # tests, and so we can pass agent_ref for the recovered-counter
            # back-channel.
            from watchdogs import STTNoFinalWatchdog
            _shadow_watchdogs.append(
                STTNoFinalWatchdog(
                    timeout_s=STT_NO_FINAL_TIMEOUT_S,
                    cooldown_s=WATCHDOG_NO_FINAL_COOLDOWN_S,
                    agent_ref=voice_agent,
                    max_plausible_speech_s=STT_NO_FINAL_MAX_PLAUSIBLE_SPEECH_S,
                    tts_tail_window_s=STT_NO_FINAL_TTS_TAIL_WINDOW_S,
                )
            )
            # KeepaliveTimeoutWatchdog — fallback for when the
            # _DeepgramKeepaliveHandler log match misses or the upstream
            # plugin's warning never fires. Two-tier evaluation: a fast
            # path when VAD confirms audio is flowing locally, a slow
            # path otherwise. Both reasons route into the same
            # RecoveryEngine cascade.
            from watchdogs import KeepaliveTimeoutWatchdog
            _shadow_watchdogs.append(
                KeepaliveTimeoutWatchdog(
                    cooldown_s=WATCHDOG_COOLDOWN_S,
                )
            )
            _shadow_watchdogs_holder[0] = _shadow_watchdogs

            # Phase 4 — build the active-watchdog set and the engine.
            _active_watchdog_names: set = set()
            _recovery_engine = None
            if ACTIVE_RECOVERY_ENABLED:
                if WATCHDOG_ACTIVE_AUDIO_FLOW:
                    _active_watchdog_names.add("audio_flow")
                if WATCHDOG_ACTIVE_STT_FREEZE:
                    _active_watchdog_names.add("stt_freeze")
                if WATCHDOG_ACTIVE_VAD_MISMATCH:
                    _active_watchdog_names.add("vad_mismatch")
                if WATCHDOG_ACTIVE_STT_NO_FINAL:
                    _active_watchdog_names.add("stt_no_final")
                if WATCHDOG_ACTIVE_KEEPALIVE_TIMEOUT:
                    _active_watchdog_names.add("keepalive_timeout")
                _recovery_engine = RecoveryEngine(
                    session=session,
                    agent_ref=voice_agent,
                    deepgram_kwargs=deepgram_kwargs,
                    emit_voice_trace=emit_voice_trace,
                    room_name=getattr(ctx.room, "name", None),
                    soft_reset_probe_s=RECOVERY_SOFT_RESET_PROBE_S,
                    prompt_probe_s=RECOVERY_PROMPT_PROBE_S,
                    prompt_text_en=RECOVERY_PROMPT_TEXT_EN,
                    prompt_text_ar=RECOVERY_PROMPT_TEXT_AR,
                    max_per_window=MAX_RECOVERIES_PER_WINDOW,
                    window_s=RECOVERIES_WINDOW_S,
                    mode=RECOVERY_MODE,
                    soft_reset_callable=_stt_soft_reset,
                    force_close_after_n_escalated=RECOVERY_FORCE_CLOSE_AFTER_N,
                )
                logger.info(
                    "Phase 4 RecoveryEngine constructed | mode=%s active=%s max_per_window=%d window_s=%.0f",
                    RECOVERY_MODE, sorted(_active_watchdog_names) or "[]",
                    MAX_RECOVERIES_PER_WINDOW, RECOVERIES_WINDOW_S,
                )
                # Upgrade the keepalive log handler so it routes through
                # the cascade (storm guard, probe, telemetry) instead of
                # the bare _stt_soft_reset fallback configured at session
                # creation. Idempotent: just rebinds the references.
                keepalive_log_handler.configure(
                    engine=_recovery_engine,
                    session=session,
                    deepgram_kwargs=deepgram_kwargs,
                )
                # Why: AudioFlowWatchdog Scenario A's sustained-speech gate
                # (default 1.5 s) deliberately doesn't cover short utterances
                # like "yes"/"no" — STTFreezeWatchdog (no sustained gate, only
                # rate threshold) is the peer that owns that case. If
                # AudioFlow is active for recovery but STTFreeze is NOT, the
                # short-utterance class is uncovered. Loud warning at boot,
                # not raise — operators may intentionally disable STTFreeze
                # in dev.
                if (
                    "audio_flow" in _active_watchdog_names
                    and "stt_freeze" not in _active_watchdog_names
                ):
                    logger.warning(
                        "AudioFlowWatchdog short-utterance coverage relies on "
                        "STTFreezeWatchdog being active. With STTFreeze "
                        "disabled, callers saying short replies (e.g. 'yes', "
                        "'no') during a true STT freeze will not trigger "
                        "recovery until they speak >= %.1f s. Set "
                        "WATCHDOG_ACTIVE_STT_FREEZE=1 to close the gap.",
                        1.5,
                    )
            else:
                logger.info("Phase 4: ACTIVE_RECOVERY_ENABLED=0 — runner stays trace-only.")

            _shadow_watchdog_task_holder[0] = asyncio.create_task(
                shadow_watchdog_loop(
                    agent_ref=voice_agent,
                    room_name=getattr(ctx.room, "name", None),
                    watchdogs=_shadow_watchdogs,
                    emit_voice_trace=emit_voice_trace,
                    tick_s=WATCHDOG_TICK_S,
                    recovery_engine=_recovery_engine,
                    active_watchdog_names=_active_watchdog_names if _active_watchdog_names else None,
                )
            )
            logger.info(
                "Phase 3 shadow watchdog started | tick=%.1fs hard=%.1fs warn=%.1fs vad_mismatch=%.1fs",
                WATCHDOG_TICK_S, WATCHDOG_HARD_TIMEOUT_S,
                WATCHDOG_WARNING_TIMEOUT_S, WATCHDOG_VAD_MISMATCH_S,
            )
        except Exception:
            logger.exception("Phase 3 shadow watchdog failed to start (continuing without it)")

    # ------------------------------------------------------------------
    # 12. Opening greeting
    # generate_reply() injects an instruction directly into the LLM for
    # this one turn — it is NOT stored in the conversation history.
    # We greet in both English and Arabic in a single short sentence so
    # the caller immediately knows the agent speaks their language,
    # whichever that is, without making them wait or press any key.
    # The agent then stops and listens for the caller's response.
    # ------------------------------------------------------------------
    await session.say(
        "Hi, thanks for calling BioHealth. How can I help you today?",
        allow_interruptions=True,
    )


# ---------------------------------------------------------------------------
# prewarm — runs once per worker process before any calls arrive.
# Loads three singletons via rag.tool.prewarm_retriever():
#   1. ChromaRetriever  — KB matrix + Cohere client + embedding-LRU cache
#   2. IntentClassifier — prototype embeddings for dual-signal routing
#   3. FaqMatcher       — FAQ shortcut prototypes
# Also pre-seeds 16 common AR/EN queries into the embed cache so the first
# real caller turn never pays the OpenAI embedding round-trip cold-start.
#
# §7 cold-start coverage map:
#   ✓ OpenAI /v1/embeddings — warmed by retriever / intent / FAQ preload above
#   ✓ OpenAI /v1/chat/completions — warmed by _llm_warmup_ping below (different
#     endpoint than embeddings, separate stream in the HTTP/2 pool)
#   ✓ Cartesia TTS — warmed by the bilingual greeting at session start
#     (agent.py session.say after session.start), so a separate prewarm ping
#     is redundant per §7.3 of the plan. Re-evaluate if §1 baseline shows
#     a TTS-TTFB spike on the first turn.
#   — Deepgram WS — NOT prewarmed: opening a streaming WS without audio is
#     prone to NAT / proxy timeouts before the first call arrives. Warmed
#     naturally as soon as the caller's first utterance starts.
# ---------------------------------------------------------------------------
def prewarm(proc) -> None:
    prewarm_retriever()
    _llm_warmup_ping()
    _embed_warmup_ping()
    _tts_warmup_ping()
    _vad_warmup_load()


# ---------------------------------------------------------------------------
# Silero VAD process-wide singleton.
# silero.VAD.load() takes ~50-150 ms because it materializes an ONNX graph
# from disk and initialises a runtime session. Doing that once per worker
# (during prewarm) instead of once per call keeps the entrypoint hot path
# free of synchronous model-load work and removes the cold-load contribution
# to the "Silero inference is slower than realtime" warnings observed at the
# start of fresh workers. The detector is stateless across calls — every job
# uses the exact same parameters — so sharing a single instance is safe.
# ---------------------------------------------------------------------------
_VAD_SINGLETON: silero.VAD | None = None


def _vad_warmup_load() -> silero.VAD:
    """Load Silero VAD once and cache it as a process-wide singleton.

    Tuning rationale for each parameter:

    - min_speech_duration=0.1 — was 0.05 s. 50 ms was triggering on clicks,
      breaths, and mic bumps which created spurious speech-start events that
      confused the turn detector and clipped the real onset. 100 ms still
      catches short affirmatives ("yes" / "نعم" / "أيوه") cleanly.
    - min_silence_duration=0.4 — 350 ms closed segments during natural
      thinking pauses ("umm…", "let me see…") and truncated utterances
      mid-thought; 500 ms made turn-taking feel sluggish. 400 ms keeps
      responsiveness tight while preserving most natural pauses; the
      turn-detector model is the semantic floor for the rest.
    - prefix_padding_duration=0.5 — bumped from 0.2 s. After turn N ended,
      Silero only had 200 ms of pre-roll for turn N+1, which clipped the
      leading phoneme on rapid-reply turns. 0.5 s costs zero perceived
      latency (padding is captured *before* EOU fires) and gives Silero
      enough headroom on every turn.
    - activation_threshold=0.5 — middle ground that lets soft-spoken callers
      register without false-triggering on background noise. Raising to 0.7
      was tested and rejected because it dropped legitimate quiet speech.
    """
    global _VAD_SINGLETON
    if _VAD_SINGLETON is not None:
        return _VAD_SINGLETON
    try:
        # activation_threshold=0.45 (env-tunable). Was 0.6 — too high for
        # laptop testing where the user's voice level after AEC can drop
        # below 0.6 confidence, especially on the FIRST utterance after
        # the agent finishes a long TTS reply (echo-suppression aftermath
        # leaves residual gain reduction). Real-call evidence (2026-05-05)
        # showed 3 consecutive sessions where the user spoke after a long
        # reply and VAD never armed — Deepgram received audio but never
        # transcribed it, watchdog stayed quiet by design (VAD-anchored).
        # 0.45 is below Silero's published 0.5 default — slightly more
        # sensitive — chosen because empirically the failed utterances
        # in the 13:10/13:13/13:15 calls were just below 0.6 not 0.5.
        _VAD_SINGLETON = silero.VAD.load(
            min_speech_duration=0.2,
            min_silence_duration=0.5,
            prefix_padding_duration=0.5,
            activation_threshold=float(os.getenv("VAD_ACTIVATION_THRESHOLD", "0.45")),
        )
        logger.info("Prewarm: Silero VAD model loaded.")
    except Exception as exc:
        logger.warning("Prewarm Silero VAD load failed (non-fatal, will retry per-call): %s", exc)
        _VAD_SINGLETON = None
    return _VAD_SINGLETON  # type: ignore[return-value]


def _llm_warmup_ping() -> None:
    """Issue a 1-token chat completion to populate the LLM HTTP/2 pool for
    /v1/chat/completions. Costs ~$0 per worker startup. Cuts the first
    knowledge-route turn's TTFT by ~150-300 ms on cold workers. Tolerant:
    any failure here logs and the worker still accepts calls (lazy warm).
    Routes through Azure when AZURE_OPENAI_ENDPOINT is set.
    """
    try:
        azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        azure_llm_deployment = os.getenv("AZURE_OPENAI_LLM_DEPLOYMENT")
        if azure_endpoint and azure_llm_deployment:
            from openai import AzureOpenAI
            client = AzureOpenAI(
                azure_endpoint=azure_endpoint,
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
                api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            )
            client.chat.completions.create(
                model=azure_llm_deployment,
                messages=[{"role": "user", "content": "."}],
                max_tokens=1,
                temperature=0,
            )
            logger.info("Prewarm: Azure OpenAI chat-completions endpoint warmed.")
        else:
            from openai import OpenAI
            client = OpenAI()
            client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4.1-nano"),
                messages=[{"role": "user", "content": "."}],
                max_tokens=1,
                temperature=0,
            )
            logger.info("Prewarm: LLM chat-completions endpoint warmed.")
    except Exception as exc:
        logger.warning("Prewarm LLM ping failed (non-fatal): %s", exc)


def _embed_warmup_ping() -> None:
    """Embed a single short string through the shared HTTP/2 client to populate
    the embeddings TLS session ticket cache and HTTP/2 connection. The first
    knowledge-route turn then skips the cold TLS handshake.
    Tolerant: any failure logs and the worker still accepts calls.
    """
    try:
        from rag.tool import get_retriever

        retriever = get_retriever()

        async def _ping() -> None:
            await retriever.aembed_cached("warmup")

        asyncio.run(_ping())
        logger.info("Prewarm: embeddings endpoint warmed.")
    except Exception as exc:
        logger.warning("Prewarm embeddings ping failed (non-fatal): %s", exc)


def _tts_warmup_ping() -> None:
    """Warm DNS/TCP/TLS to api.cartesia.ai so the first session.say() skips
    the cold connection handshake. Tolerant: any failure logs and the worker
    still accepts calls.
    """
    try:
        import urllib.request
        api_key = os.getenv("CARTESIA_API_KEY", "")
        req = urllib.request.Request(
            "https://api.cartesia.ai/voices",
            method="HEAD",
            headers={
                "X-API-Key": api_key,
                "Cartesia-Version": "2026-03-01",
            },
        )
        try:
            urllib.request.urlopen(req, timeout=3)
        except Exception:
            pass
        logger.info("Prewarm: Cartesia TTS endpoint warmed.")
    except Exception as exc:
        logger.warning("Prewarm TTS ping failed (non-fatal): %s", exc)


# ---------------------------------------------------------------------------
# CLI entry point
# Running `python agent.py dev` starts a local development worker.
# Running `python agent.py start` connects to LiveKit Cloud in production.
# WorkerOptions wires the LiveKit worker to our entrypoint function.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Naming the agent disables LiveKit's automatic dispatch — the worker will
    # only accept jobs that explicitly target "biohealth-voice-agent".
    # The dispatch rule in the LiveKit Cloud dashboard must reference this exact
    # name, case-sensitive, or inbound calls will never reach this worker.
    cli.run_app(WorkerOptions(
        entrypoint_fnc=entrypoint,
        prewarm_fnc=prewarm,
        agent_name="biohealth-voice-agent",
        # Keep one warmed process ready so incoming jobs attach instantly.
        # Without this, every call paid the ~2 s prewarm cost as the worker
        # span up on demand ("no warmed process available for job").
        num_idle_processes=1,
    ))
