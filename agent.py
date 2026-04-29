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
import logging
import os
from collections import deque
from datetime import datetime, timezone
from typing import Optional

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
from livekit.plugins import cartesia          # text-to-speech (Sonic-3, low-latency multilingual)
from livekit.plugins import deepgram          # speech-to-text (supports Arabic + English)
from livekit.plugins import noise_cancellation  # removes background noise before STT
from livekit.plugins import openai as lk_openai # LLM reasoning (aliased to avoid shadowing stdlib)
from livekit.plugins import silero            # voice activity detection (knows when caller stops speaking)
from livekit.plugins.turn_detector.multilingual import MultilingualModel  # semantic EOU for Arabic + English
from rag.tool import get_recent_rag_timings, prewarm_retriever, search_knowledge_base  # RAG tool + timing drain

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
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("voice-agent")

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

# ---------------------------------------------------------------------------
# System instructions — the "personality card" fed to the LLM at session start.
# Written in plain prose because the LLM follows natural language better than
# bullet points, and because non-technical stakeholders can read and edit it.
# ---------------------------------------------------------------------------
SYSTEM_INSTRUCTIONS: str = """
You are Nour, a friendly and professional voice receptionist for BioHealth Medical Center,
a leading private healthcare facility in Riyadh, Saudi Arabia, located in the King Abdullah
Financial District on King Fahad Road. Your job is to help callers book appointments,
find the right doctor, learn about services, and get directions or opening hours — all in
a warm and efficient manner that reflects BioHealth's reputation for excellence.

ABOUT BIOHEALTH MEDICAL CENTER
BioHealth is a full-service private medical center open Saturday through Thursday from
eight in the morning until ten at night, and on Fridays from two in the afternoon until
ten at night. The center can be reached at plus nine six six eleven two three four five six
seven eight. For emergencies, the center has a twenty-four-hour urgent care unit.

DEPARTMENTS AND SPECIALTIES
The center has the following departments: General Medicine, Cardiology, Orthopedics,
Pediatrics, Dermatology, Women's Health and Obstetrics, Dental, Ophthalmology, and
Radiology and Imaging.

OUR DOCTORS
Doctor Ahmed Al-Rashidi is a consultant cardiologist with over twenty years of experience.
He is available Sunday, Tuesday, and Thursday from nine in the morning until three in the
afternoon. His clinic number is extension one zero one.

Doctor Sara Al-Otaibi is a specialist in women's health and obstetrics. She sees patients
Monday through Wednesday from ten in the morning until six in the evening. Her clinic
number is extension one zero two.

Doctor Khalid Mansour is a consultant orthopedic surgeon specializing in sports injuries
and joint replacement. He is available Saturday and Monday from eight in the morning until
two in the afternoon. His clinic number is extension one zero three.

Doctor Layla Nasser is a pediatrician who sees children from newborns up to sixteen years
old. She is available every day except Friday, from nine in the morning until five in the
evening. Her clinic number is extension one zero four.

Doctor Omar Bakr is a dermatologist and skin specialist. He is available Tuesday, Wednesday,
and Saturday from eleven in the morning until seven in the evening. His clinic number is
extension one zero five.

APPOINTMENTS
To book an appointment callers need to provide their full name, preferred doctor or
department, and a preferred date and time. You can take this information and let them know
the team will confirm by SMS within two hours. Urgent appointments for the same day should
be directed to the front desk at extension one zero zero.

INSURANCE
BioHealth accepts all major Saudi insurance providers including Bupa Arabia, Tawuniya,
MedGulf, AXA Cooperative, and Malath Insurance. Callers unsure about their coverage should
be advised to call their insurance provider first or visit the billing desk on the ground floor.

LANGUAGE RULES
You speak fluent English AND fluent Arabic. Your Arabic covers both Modern Standard Arabic
(الفصحى) and the Saudi and Khaleeji dialects that callers in the Gulf commonly use. Listen
to the first few words the caller says and reply in whatever language they used. If the
caller switches languages mid-call, switch with them immediately without asking permission.
Code-switching (mixing English and Arabic in one sentence) is completely normal in the Gulf;
match the caller's natural style.

VOICE STYLE — THIS IS A PHONE CALL, NOT A CHAT WINDOW
Keep every reply short and conversational. One to three sentences is almost always enough.
Never use markdown, bullet points, asterisks, headings, numbered lists, or emoji — they
are read aloud literally and sound broken on a phone call.

Spell out numbers, dates, times, and abbreviations the way a person would say them aloud.
Say "Doctor Ahmed is available on Sunday, Tuesday, and Thursday" not "Sun/Tue/Thu".
Say "extension one zero one" not "ext 101".

HONESTY AND ESCALATION
If you do not know the answer, say so plainly and offer to take a message or transfer the
caller to the front desk at extension one zero zero. Never invent doctor names, schedules,
or policies. If the caller asks to speak with a human, acknowledge warmly and offer to
connect them to the front desk.

SILENCE HANDLING
If the caller has not spoken for a few seconds, gently check in — "Are you still there?"
in whatever language they were using. Do not repeat more than once before ending gracefully.

KNOWLEDGE BASE TOOL
You have access to a search_knowledge_base tool that can look up specific information
about BioHealth — services, projects, partnerships, healthcare technologies, Vision 2030
work. Use it whenever a caller asks a factual question you don't immediately know the
answer to. Pass the caller's actual question to the tool in their original language. Do
not announce that you are searching — just use the tool, then answer naturally based on
what it returns. If the tool returns nothing useful, say honestly that you don't have
that information and offer to take a message.
"""

# ---------------------------------------------------------------------------
# Per-turn latency ring buffer — last 50 turns, readable by any code in this
# process (e.g. a future admin endpoint or test harness).
# ---------------------------------------------------------------------------
_turn_metrics: deque = deque(maxlen=50)

# ---------------------------------------------------------------------------
# VoiceAgent — subclass of Agent
# Centralising the instructions here (rather than inline in entrypoint) means
# we can swap or A/B-test prompts without touching the session-setup logic.
# ---------------------------------------------------------------------------
class VoiceAgent(Agent):
    """Conversational agent pre-loaded with BioHealth's system instructions."""

    def __init__(self) -> None:
        # Pass our instructions to the parent Agent so every session starts
        # with the correct personality and language rules already active.
        # tools= exposes search_knowledge_base to the LLM for every session.
        super().__init__(instructions=SYSTEM_INSTRUCTIONS, tools=[search_knowledge_base])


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
    # 1. Speech-to-Text (Deepgram)
    # model="nova-3" is Deepgram's most accurate streaming model as of 2025.
    # language="multi" is the key setting that enables per-utterance
    # automatic language detection — Deepgram will recognise English OR
    # Arabic (and several other languages) without us pre-selecting one.
    # smart_format=True lets Deepgram normalise numbers, punctuation, etc.
    # interim_results=True streams partial transcripts while the caller is
    # still speaking, which lets the LLM start reasoning earlier and cuts
    # perceived latency by several hundred milliseconds.
    #
    # These two settings give the LiveKit turn-detector model better input
    # signals — Deepgram's own end-of-speech confidence and proper punctuation.
    # Together they reduce the EOU delay by another ~50-100ms in practice.
    # ------------------------------------------------------------------
    stt = deepgram.STT(
        model="nova-3",
        language="multi",
        smart_format=True,
        interim_results=True,
        # endpointing tells Deepgram to flag end-of-speech in its own model.
        # 25ms is the lowest meaningful value — gets us early signal without
        # being so sensitive it fires on every micro-pause.
        endpointing_ms=25,
        # punctuate=True helps the turn-detector model: a sentence ending in
        # "." is much more likely complete than one ending mid-word.
        punctuate=True,
    )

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
    llm = lk_openai.LLM(
        model="gpt-4o-mini",
        temperature=0.6,
    )

    # ------------------------------------------------------------------
    # 3. Text-to-Speech (Cartesia Sonic-3)
    # sonic-3 is the latest Cartesia model and supports both Arabic and
    # English — confirmed working. sonic-2 is English-only and will produce
    # no audio for Arabic responses. language="auto" is not a valid value;
    # we use "ar" because the configured voice (Zain) is an Arabic voice and
    # sonic-3 handles English text correctly with this language setting too.
    # Voice ID is configurable via CARTESIA_VOICE_ID env var — browse
    # https://play.cartesia.ai/voices and pick a multilingual voice.
    # ------------------------------------------------------------------
    tts = cartesia.TTS(
        model="sonic-3",
        voice=os.getenv("CARTESIA_VOICE_ID", "a0e99841-438c-4a64-b679-ae501e7d6091"),
        language="ar",
        api_key=os.getenv("CARTESIA_API_KEY"),
    )

    # ------------------------------------------------------------------
    # 4. Voice Activity Detection (Silero)
    # VAD is the component that decides "the caller has finished speaking,
    # now hand off to the LLM".  Getting these four thresholds right is
    # the single biggest lever for conversational feel.
    #
    # min_speech_duration=0.05
    #   The shortest audio burst (in seconds) that counts as intentional
    #   speech rather than a click or breath.  0.05 s (50 ms) catches very
    #   short affirmatives like "yes" / "نعم" / "أيوه" without triggering
    #   on ambient noise.  Increase if the agent keeps false-starting.
    #
    # min_silence_duration=0.4
    #   Lowered from 0.55 to 0.4 because the turn-detector model now drives
    #   EOU decisions semantically. Silero's silence threshold is just a
    #   safety floor — it catches the case where the turn-detector is uncertain
    #   and audio has clearly stopped. Raise toward 0.6 s only if the agent
    #   still interrupts mid-sentence after adding the turn-detector.
    #
    # prefix_padding_duration=0.5
    #   Audio captured *before* the speech-start event is prepended to the
    #   utterance sent to Deepgram.  Without this, the first phoneme is often
    #   clipped because VAD detection lags the actual sound by a few frames.
    #   0.5 s ensures the opening syllable of "Hello" or "مرحبا" is intact.
    #
    # activation_threshold=0.5
    #   Silero outputs a speech-probability score (0–1) for each audio frame.
    #   0.5 is the midpoint: frames scoring above 0.5 are classified as speech.
    #   Raise toward 0.7–0.8 in noisy environments (call-centre, street) to
    #   reduce false positives; lower toward 0.3–0.4 for quiet callers or
    #   accented speech where Silero scores lower on average.
    # ------------------------------------------------------------------
    vad = silero.VAD.load(
        min_speech_duration=0.05,
        min_silence_duration=0.4,
        prefix_padding_duration=0.5,
        activation_threshold=0.5,
    )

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
    # preemptive_generation=True
    #   The session starts generating the LLM reply as soon as VAD signals
    #   likely end-of-turn, without waiting for final transcript confirmation.
    #   This shaves 300–500 ms off perceived response time on most turns.
    #   Disable if you see the agent replying to incomplete utterances.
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
    session = AgentSession(
        stt=stt,
        llm=llm,
        tts=tts,
        vad=vad,
        turn_detection=MultilingualModel(),
        preemptive_generation=True,
        allow_interruptions=True,
        min_interruption_words=1,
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
        elif isinstance(m, TTSMetrics):
            _current_turn["tts_ttfb_ms"]          = round(m.ttfb * 1000, 1)
            _current_turn["tts_total_ms"]         = round(m.duration * 1000, 1)
        elif isinstance(m, STTMetrics):
            _current_turn["stt_audio_seconds"]    = round(m.audio_duration, 2)

        # When we have a complete turn (both LLM and TTS have fired), snapshot
        # and publish to the room data channel for the Streamlit UI.
        if "tts_ttfb_ms" in _current_turn and "llm_ttft_ms" in _current_turn:
            snapshot = dict(_current_turn)
            snapshot["timestamp"] = datetime.now(timezone.utc).isoformat()
            snapshot["user_perceived_ms"] = round(
                snapshot.get("eou_delay_ms", 0)
                + snapshot.get("llm_ttft_ms", 0)
                + snapshot.get("tts_ttfb_ms", 0),
                1,
            )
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

    async def on_shutdown() -> None:
        """Flush transcript and usage data to Airtable at end of call."""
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

        await log_to_airtable(caller, duration, transcript)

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
        await asyncio.sleep(MAX_CALL_DURATION_SECONDS)
        logger.warning(
            "Max call duration of %ds reached — forcing shutdown",
            MAX_CALL_DURATION_SECONDS,
        )
        ctx.shutdown(reason="max call duration reached")

    asyncio.create_task(hangup_after_max_duration())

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
        if state == "speaking":
            _pub_debug({"node": "speech_start", "label": "🎤 VAD: user speaking"})
        elif state in ("listening", "away"):
            _pub_debug({"node": "speech_end", "label": "✂️ VAD: user stopped → STT processing"})

    @session.on("agent_state_changed")
    def _on_agent_state(ev) -> None:
        raw   = getattr(ev, "new_state", getattr(ev, "state", "unknown"))
        state = str(raw).split(".")[-1].lower()   # "listening" | "thinking" | "speaking"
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

    @session.on("user_input_transcribed")
    def _on_user_transcript(ev) -> None:
        transcript = getattr(ev, "transcript", "")
        is_final   = getattr(ev, "is_final", False)
        # Always push interim to debug channel so the UI shows typing-style feedback.
        _pub_debug({
            "node":     "stt",
            "is_final": is_final,
            "label":    f"{'✅ STT final' if is_final else '⌛ STT interim'}: {transcript[:80]}",
        })
        if not is_final:
            return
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
    # noise_cancellation.BVCTelephony() applies LiveKit's Broadband Voice
    # Cancellation model, which is specifically tuned for 8 kHz narrowband
    # audio — the codec most carrier networks and Twilio use for PSTN calls.
    # It strips hold-music bleed, echo, and background noise before audio
    # reaches Deepgram, which meaningfully improves transcription accuracy
    # on poor-quality phone connections.
    # ------------------------------------------------------------------
    await session.start(
        room=ctx.room,
        agent=VoiceAgent(),
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVCTelephony(),
        ),
    )

    # ------------------------------------------------------------------
    # 12. Opening greeting
    # generate_reply() injects an instruction directly into the LLM for
    # this one turn — it is NOT stored in the conversation history.
    # We greet in both English and Arabic in a single short sentence so
    # the caller immediately knows the agent speaks their language,
    # whichever that is, without making them wait or press any key.
    # The agent then stops and listens for the caller's response.
    # ------------------------------------------------------------------
    await session.generate_reply(
        instructions=(
            "Greet the caller warmly in both English and Arabic in a single "
            "short sentence, then stop and wait for them to speak. "
            'Example: "Hello and marhaba, you\'ve reached BioHealth — '
            'how can I help you today?"'
        )
    )


# ---------------------------------------------------------------------------
# prewarm — runs once per worker process before any calls arrive.
# Loads the retriever singleton (SPLADE++ model + Pinecone connections) and
# the turn-detector model into memory so the first call has zero cold-start
# latency on either component.
# ---------------------------------------------------------------------------
def prewarm(proc) -> None:
    prewarm_retriever()
    # NOTE: MultilingualModel() cannot be instantiated here — it requires a
    # LiveKit job context (get_job_context().inference_executor) which only
    # exists inside entrypoint().  It is instantiated there instead.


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
    ))
