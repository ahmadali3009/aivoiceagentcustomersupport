"""
Local testing UI for the BioHealth voice agent.
Run with: streamlit run local_test.py
Make sure agent.py is also running in a separate terminal: python agent.py dev
"""

import asyncio
import io
import json
import os
import queue
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import sounddevice as sd
import streamlit as st
from dotenv import load_dotenv
from livekit import api, rtc

from rag.ingest import ingest_documents

load_dotenv()

LIVEKIT_URL        = os.getenv("LIVEKIT_URL", "")
LIVEKIT_API_KEY    = os.getenv("LIVEKIT_API_KEY", "")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "")
ROOM_PREFIX        = os.getenv("LOCAL_TEST_ROOM_PREFIX", "local-test-")
IDENTITY           = os.getenv("LOCAL_TEST_IDENTITY", "laptop-tester")
AGENT_NAME         = "biohealth-voice-agent"

SAMPLE_RATE    = 48000
NUM_CHANNELS   = 1
SAMPLES_PER_CH = 960   # 20 ms frames at 48 kHz

DATA_DIR      = Path("data")
KB_STATE_FILE = Path(".kb_state.json")
DATA_DIR.mkdir(exist_ok=True)

# Latency targets (ms) — used in the targets reference table
_TARGETS = {
    "eou_delay_ms":      500,
    "llm_ttft_ms":       500,
    "tts_ttfb_ms":       300,
    "user_perceived_ms": 1500,
}


def _load_kb_state() -> tuple[bool, dict | None]:
    """Return (kb_ready, kb_summary) from the state file, or (False, None)."""
    try:
        if KB_STATE_FILE.exists():
            data = json.loads(KB_STATE_FILE.read_text(encoding="utf-8"))
            return True, data
    except Exception:
        pass
    return False, None


def _save_kb_state(summary: dict) -> None:
    KB_STATE_FILE.write_text(json.dumps(summary), encoding="utf-8")


def _clear_kb_state() -> None:
    if KB_STATE_FILE.exists():
        KB_STATE_FILE.unlink()


# ── session state bootstrap ───────────────────────────────────────────────────
def _init_state():
    if "kb_ready" not in st.session_state:
        kb_ready, kb_summary = _load_kb_state()
        st.session_state["kb_ready"]   = kb_ready
        st.session_state["kb_summary"] = kb_summary

    defaults = {
        "kb_ready":              False,
        "kb_summary":            None,
        "ingestion_in_progress": False,
        "confirm_reingest":      False,
        "mic_level":             0.0,
        "mic_history":           [],
        "last_recording":        None,
        "selected_device":       None,
        "call_active":           False,
        "agent_state":           "idle",
        "pipeline_log":          [],
        "room_name":             "",
        "caller_language":       "en",
        "transcript":            [],
        "metrics_log":           [],     # list of per-turn metric dicts from agent
        "rag_metrics_log":       [],     # list of per-RAG-call timing dicts from agent
        "events":                [],
        "msg_queue":             queue.Queue(),
        "stop_event":            None,
        "bg_thread":             None,
        "status":                "idle",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── helpers ───────────────────────────────────────────────────────────────────

def _log_event(msg: str):
    st.session_state.events.append(f"{time.strftime('%H:%M:%S')} {msg}")
    st.session_state.events = st.session_state.events[-10:]


def _input_devices() -> list[tuple[int, str]]:
    devices = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            devices.append((i, f"{d['name']}  (in:{d['max_input_channels']} ch, {int(d['default_samplerate'])} Hz)"))
    return devices


def _test_mic(duration: float = 1.5, device: int | None = None) -> tuple[float, float, np.ndarray]:
    frames = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=NUM_CHANNELS,
        dtype="int16",
        device=device,
    )
    sd.wait()
    arr  = frames.astype(np.float32)
    rms  = float(np.sqrt(np.mean(arr ** 2))) / 32768.0
    peak = float(np.max(np.abs(arr))) / 32768.0
    return rms, peak, frames


def _rms_chunks(frames: np.ndarray, chunk_ms: int = 50) -> list[float]:
    chunk_size = int(SAMPLE_RATE * chunk_ms / 1000)
    arr = frames.astype(np.float32).flatten()
    out = []
    for i in range(0, len(arr), chunk_size):
        chunk = arr[i : i + chunk_size]
        if len(chunk):
            out.append(float(np.sqrt(np.mean(chunk ** 2))) / 32768.0)
    return out


def _play_back(frames: np.ndarray, device: int | None = None) -> None:
    sd.play(frames, samplerate=SAMPLE_RATE, device=device)
    sd.wait()


def _data_files() -> list[tuple[str, int]]:
    result = []
    for p in sorted(DATA_DIR.iterdir()):
        if p.is_file() and p.name != ".gitkeep":
            result.append((p.name, p.stat().st_size))
    return result


def _data_dir_empty() -> bool:
    return len(_data_files()) == 0


def generate_access_token(room_name: str) -> str:
    grants = api.VideoGrants(
        room_join=True,
        room=room_name,
        can_publish=True,
        can_subscribe=True,
    )
    return (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(IDENTITY)
        .with_name("Laptop Tester")
        .with_grants(grants)
        .to_jwt()
    )


async def dispatch_agent(room_name: str, msg_q: queue.Queue, caller_language: str = "en"):
    """Dispatch the agent to the given room, telling it which language the
    caller selected on the UI. The agent reads this from ctx.job.metadata
    in entrypoint() and configures Deepgram STT for that language.
    """
    metadata_payload = json.dumps({"caller_language": caller_language})
    lk_api = api.LiveKitAPI(LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
    try:
        await lk_api.agent_dispatch.create_dispatch(
            api.CreateAgentDispatchRequest(
                agent_name=AGENT_NAME,
                room=room_name,
                metadata=metadata_payload,
            )
        )
        msg_q.put({"_event": f"agent dispatched to {room_name} (lang={caller_language})"})
    finally:
        await lk_api.aclose()


# ── background asyncio thread ─────────────────────────────────────────────────

def _run_livekit(room_name: str, token: str, msg_q: queue.Queue,
                 stop_evt: threading.Event, device: int | None,
                 caller_language: str = "en"):
    asyncio.run(_livekit_main(room_name, token, msg_q, stop_evt, device, caller_language))


async def _livekit_main(room_name: str, token: str, msg_q: queue.Queue,
                        stop_evt: threading.Event, device: int | None,
                        caller_language: str = "en"):
    room = rtc.Room()

    audio_source = rtc.AudioSource(SAMPLE_RATE, NUM_CHANNELS)
    local_track  = rtc.LocalAudioTrack.create_audio_track("mic", audio_source)

    _mic_frame_counter = 0
    _loop = asyncio.get_running_loop()

    def mic_callback(indata, frames, time_info, status):
        nonlocal _mic_frame_counter
        if status:
            msg_q.put({"_event": f"mic status: {status}"})
        frame = rtc.AudioFrame(
            data=bytes(indata),
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
            samples_per_channel=frames,
        )
        asyncio.run_coroutine_threadsafe(
            audio_source.capture_frame(frame),
            _loop,
        )
        _mic_frame_counter += 1
        if _mic_frame_counter % 10 == 0:
            rms = float(np.sqrt(np.mean(indata.astype(np.float32) ** 2))) / 32768.0
            msg_q.put({"_mic_level": min(rms * 8, 1.0)})

    speaker_stream: rtc.AudioStream | None = None
    speaker_out:    sd.OutputStream | None = None

    async def play_remote_audio(track: rtc.Track):
        nonlocal speaker_stream, speaker_out
        speaker_stream = rtc.AudioStream(track, sample_rate=SAMPLE_RATE, num_channels=NUM_CHANNELS)
        speaker_out = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=NUM_CHANNELS,
            dtype="int16",
        )
        speaker_out.start()
        async for frame_event in speaker_stream:
            if stop_evt.is_set():
                break
            speaker_out.write(frame_event.frame.data)

    @room.on("track_subscribed")
    def on_track_subscribed(track, publication, participant):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            msg_q.put({"_event": f"subscribed to audio from {participant.identity}"})
            asyncio.ensure_future(play_remote_audio(track))

    @room.on("data_received")
    def on_data(data_packet):
        try:
            payload = json.loads(data_packet.data.decode("utf-8"))
        except Exception:
            return

        topic = getattr(data_packet, "topic", "")

        if payload.get("type") == "rag_metrics":
            msg_q.put({"_rag_metrics": payload})
        elif payload.get("type") == "metrics":
            msg_q.put({"_metrics": payload})
        elif topic == "debug" or "node" in payload:
            msg_q.put({"_debug": payload})
        elif payload.get("role") in ("user", "assistant"):
            msg_q.put({"transcript": payload})

    @room.on("participant_connected")
    def on_participant_connected(participant):
        msg_q.put({"_event": f"participant joined: {participant.identity}"})

    @room.on("participant_disconnected")
    def on_participant_disconnected(participant):
        msg_q.put({"_event": f"participant left: {participant.identity}"})

    @room.on("disconnected")
    def on_disconnected(reason):
        msg_q.put({"_event": f"room disconnected: {reason}"})
        stop_evt.set()

    try:
        await room.connect(LIVEKIT_URL, token)
        msg_q.put({"_event": f"connected to room {room_name}"})

        pub_opts = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        await room.local_participant.publish_track(local_track, pub_opts)
        msg_q.put({"_event": "mic track published"})

        await dispatch_agent(room_name, msg_q, caller_language=caller_language)

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=NUM_CHANNELS,
            dtype="int16",
            blocksize=SAMPLES_PER_CH,
            callback=mic_callback,
            device=device,
        ):
            while not stop_evt.is_set():
                await asyncio.sleep(0.1)

    except Exception as exc:
        msg_q.put({"_error": str(exc)})
    finally:
        if speaker_out:
            speaker_out.stop()
            speaker_out.close()
        await room.disconnect()


# ── Streamlit UI ──────────────────────────────────────────────────────────────

st.set_page_config(page_title="BioHealth Local Test", page_icon="🩺", layout="wide")
st.title("BioHealth Voice Agent — Local Test")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Knowledge Base
# ═════════════════════════════════════════════════════════════════════════════
st.header("📚 Step 1 — Upload knowledge documents")

st.markdown(
    "Upload PDFs, Word docs, Markdown, or text files. "
    "Re-uploading the same file will **update the existing chunks** (idempotent — "
    "chunk IDs are deterministic hashes of filename + position, so upserts never create duplicates). "
    "Use **Replace existing knowledge base** only if you want to wipe Pinecone and rebuild from scratch."
)

uploaded_files = st.file_uploader(
    "Drop PDF, DOCX, Markdown, or plain-text files here",
    accept_multiple_files=True,
    type=["pdf", "docx", "md", "txt"],
)

btn_col, check_col, clear_col = st.columns([2, 2, 1])

with check_col:
    replace_existing = st.checkbox(
        "Replace existing knowledge base",
        value=False,
        help="When checked, both Pinecone indexes are deleted and rebuilt from scratch. "
             "When unchecked (default), new content is upserted into the existing indexes.",
    )

with clear_col:
    if st.button("Clear data folder", type="secondary", use_container_width=True):
        for p in DATA_DIR.iterdir():
            if p.is_file() and p.name != ".gitkeep":
                p.unlink()
            elif p.is_dir():
                shutil.rmtree(p)
        _clear_kb_state()
        st.session_state.kb_ready   = False
        st.session_state.kb_summary = None
        st.rerun()

with btn_col:
    process_clicked = st.button(
        "Process documents",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.ingestion_in_progress,
    )

def _run_ingestion(files, replace: bool) -> None:
    for uf in files:
        (DATA_DIR / uf.name).write_bytes(uf.getbuffer())

    st.session_state.ingestion_in_progress = True
    progress_bar = st.progress(0.0, text="Starting…")
    status_label = st.empty()

    def _progress_cb(label: str, frac: float):
        progress_bar.progress(min(frac, 1.0), text=label)
        status_label.text(label)

    try:
        with st.spinner("Ingesting documents into Pinecone…"):
            summary = asyncio.run(
                ingest_documents(
                    data_dir=str(DATA_DIR),
                    progress_callback=_progress_cb,
                    replace_existing=replace,
                )
            )
        st.session_state.kb_ready   = True
        st.session_state.kb_summary = summary
        _save_kb_state(summary)
        st.success(
            f"Knowledge base ready — "
            f"{summary['chunks_created']} chunks from "
            f"{summary['docs_loaded']} document(s), "
            f"{summary['embedding_tokens']:,} tokens, "
            f"{summary['elapsed_seconds']}s elapsed."
        )
    except Exception as exc:
        st.error(f"Ingestion failed: {exc}")
        with st.expander("Full traceback"):
            st.code(traceback.format_exc())
    finally:
        st.session_state.ingestion_in_progress = False


if process_clicked:
    if not uploaded_files and _data_dir_empty():
        st.error("Please upload at least one document or place files in the data/ folder.")
    elif st.session_state.call_active:
        st.session_state.confirm_reingest = True
        st.rerun()
    else:
        _run_ingestion(uploaded_files, replace_existing)

if st.session_state.confirm_reingest:
    st.warning(
        "A call is in progress. Re-ingesting now will not affect the live call "
        "but may cause inconsistent retrieval until the call ends. Continue?"
    )
    yes_col, cancel_col = st.columns(2)
    with yes_col:
        if st.button("Yes, continue", type="primary", use_container_width=True):
            st.session_state.confirm_reingest = False
            _run_ingestion(uploaded_files, replace_existing)
    with cancel_col:
        if st.button("Cancel", type="secondary", use_container_width=True):
            st.session_state.confirm_reingest = False
            st.rerun()

if st.session_state.kb_ready and st.session_state.kb_summary:
    s = st.session_state.kb_summary
    st.info(
        f"✅ Knowledge base ready: {s['chunks_created']} chunks across "
        f"{s['docs_loaded']} document(s). You can now start a call."
    )

with st.expander("Documents currently in the knowledge base", expanded=False):
    files = _data_files()
    if not files:
        st.write("No documents found in data/")
    else:
        for fname, fsize in files:
            st.text(f"  {fname}  ({fsize / 1024:.1f} KB)")

st.divider()

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Voice agent
# ═════════════════════════════════════════════════════════════════════════════
st.header("🎙️ Step 2 — Talk to the agent")

call_disabled = st.session_state.ingestion_in_progress or not st.session_state.kb_ready

if not st.session_state.kb_ready:
    st.warning("Upload and process documents first (Step 1) before starting a call.")

left_col, right_col = st.columns([1, 2])

with left_col:
    input_devs = _input_devices()
    dev_labels = ["System default"] + [label for _, label in input_devs]
    dev_index  = st.selectbox(
        "Input device (microphone)",
        options=range(len(dev_labels)),
        format_func=lambda i: dev_labels[i],
        index=0,
        help="If your voice isn't being captured, try a different device here.",
    )
    selected_device = None if dev_index == 0 else input_devs[dev_index - 1][0]
    st.session_state.selected_device = selected_device

    t1, t2 = st.columns(2)
    with t1:
        if st.button("🎤 Test Mic", use_container_width=True,
                     disabled=st.session_state.call_active):
            with st.spinner("Recording 2 s… speak now"):
                try:
                    rms, peak, raw = _test_mic(duration=2.0, device=selected_device)
                    st.session_state.mic_level      = min(rms * 8, 1.0)
                    st.session_state.last_recording = raw
                    if peak < 0.01:
                        st.warning("No audio detected. Try a different device or check Windows mic privacy settings.")
                    elif rms < 0.02:
                        st.warning(f"Very low signal (RMS {rms:.4f}). Speak louder.")
                    else:
                        st.success(f"Captured — RMS {rms:.4f}  peak {peak:.4f}")
                except Exception as exc:
                    st.error(f"Mic test failed: {exc}")

    with t2:
        play_disabled = st.session_state.last_recording is None or st.session_state.call_active
        if st.button("▶ Play Back", use_container_width=True, disabled=play_disabled):
            with st.spinner("Playing back…"):
                try:
                    _play_back(st.session_state.last_recording, device=None)
                    st.success("Playback done. Did you hear yourself?")
                except Exception as exc:
                    st.error(f"Playback failed: {exc}")

    st.markdown("**Live mic level**")
    st.progress(
        float(st.session_state.mic_level),
        text="silent" if st.session_state.mic_level < 0.02 else "capturing audio",
    )

    if st.session_state.last_recording is not None:
        chunks = _rms_chunks(st.session_state.last_recording, chunk_ms=50)
        if chunks:
            st.markdown("**Last recording waveform** (RMS per 50 ms)")
            st.bar_chart({"level": chunks}, height=80, use_container_width=True)

    if st.session_state.call_active and st.session_state.mic_history:
        st.markdown("**Live input (rolling)**")
        st.line_chart({"mic": st.session_state.mic_history}, height=80,
                      use_container_width=True)

    st.divider()

    # Language picker — sets the STT model the agent will load for this call.
    # Must be picked BEFORE Start Call because Deepgram nova-3 attaches to one
    # acoustic model per WebSocket and cannot switch mid-call.
    lang_options = {"English": "en", "العربية (Arabic)": "ar"}
    lang_label = st.radio(
        "Call language",
        options=list(lang_options.keys()),
        index=0 if st.session_state.caller_language == "en" else 1,
        horizontal=True,
        disabled=st.session_state.call_active,
        help="Pick the language you'll speak in. The agent locks to this language for the whole call. Restart a new call to switch.",
    )
    st.session_state.caller_language = lang_options[lang_label]

    if not st.session_state.call_active:
        if st.button(
            "Start Call",
            type="primary",
            use_container_width=True,
            disabled=call_disabled,
        ):
            if not all([LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET]):
                st.error("LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET not set in .env")
            else:
                room_name = f"{ROOM_PREFIX}{uuid.uuid4().hex[:8]}"
                token     = generate_access_token(room_name)
                stop_evt  = threading.Event()
                msg_q     = st.session_state.msg_queue
                caller_language = st.session_state.caller_language

                while not msg_q.empty():
                    msg_q.get_nowait()
                st.session_state.transcript   = []
                st.session_state.events       = []
                st.session_state.pipeline_log = []
                st.session_state.metrics_log     = []
                st.session_state.rag_metrics_log = []
                st.session_state.agent_state     = "idle"
                st.session_state.room_name    = room_name
                st.session_state.stop_event   = stop_evt
                st.session_state.status       = "connecting…"

                t = threading.Thread(
                    target=_run_livekit,
                    args=(room_name, token, msg_q, stop_evt,
                          st.session_state.selected_device, caller_language),
                    daemon=True,
                )
                t.start()
                st.session_state.bg_thread  = t
                st.session_state.call_active = True
                st.rerun()
    else:
        if st.button("End Call", type="secondary", use_container_width=True):
            if st.session_state.stop_event:
                st.session_state.stop_event.set()
            st.session_state.call_active = False
            st.session_state.status      = "idle"
            st.rerun()

    st.divider()
    status_color = {"idle": "gray", "connecting…": "orange", "live": "green"}.get(
        st.session_state.status, "gray"
    )
    st.markdown(f"**Status:** :{status_color}[{st.session_state.status}]")
    if st.session_state.room_name:
        st.markdown(f"**Room:** `{st.session_state.room_name}`")

    st.divider()
    with st.expander("Debug info", expanded=False):
        st.text(f"Identity : {IDENTITY}")
        st.text(f"Agent    : {AGENT_NAME}")
        st.text(f"LiveKit  : {LIVEKIT_URL}")
        st.text("── Recent events ──")
        for ev in st.session_state.events:
            st.text(ev)

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Pipeline debug + live transcript
# ═════════════════════════════════════════════════════════════════════════════
with right_col:
    if st.session_state.call_active:
        st.subheader("🔬 Pipeline debug")

        state = st.session_state.agent_state
        badge = {
            "listening": "🟢 **Listening** — waiting for you to speak",
            "thinking":  "🟡 **Thinking** — LLM is generating a reply",
            "speaking":  "🔵 **Speaking** — TTS is playing the response",
            "idle":      "⚪ **Idle** — not yet active",
        }.get(state, f"⚪ **{state}**")
        st.markdown(badge)

        if st.session_state.pipeline_log:
            with st.expander("Pipeline event log (newest first)", expanded=True):
                for entry in reversed(st.session_state.pipeline_log):
                    st.text(entry)
        else:
            st.caption("No pipeline events yet. Speak after clicking Start Call.")

        st.divider()

    if st.session_state.call_active or st.session_state.transcript:
        st.subheader("Live Transcript")

        # Drain the message queue and update state
        if st.session_state.call_active:
            q = st.session_state.msg_queue
            while not q.empty():
                item = q.get_nowait()
                if "transcript" in item:
                    st.session_state.transcript.append(item["transcript"])
                elif "_rag_metrics" in item:
                    st.session_state.rag_metrics_log.append(item["_rag_metrics"])
                    st.session_state.rag_metrics_log = st.session_state.rag_metrics_log[-50:]
                elif "_metrics" in item:
                    st.session_state.metrics_log.append(item["_metrics"])
                    st.session_state.metrics_log = st.session_state.metrics_log[-50:]
                elif "_mic_level" in item:
                    st.session_state.mic_level = item["_mic_level"]
                    st.session_state.mic_history.append(item["_mic_level"])
                    st.session_state.mic_history = st.session_state.mic_history[-30:]
                elif "_debug" in item:
                    d  = item["_debug"]
                    ts = time.strftime("%H:%M:%S")
                    st.session_state.pipeline_log.append(f"{ts}  {d.get('label', str(d))}")
                    st.session_state.pipeline_log = st.session_state.pipeline_log[-30:]
                    if d.get("node") == "agent_state":
                        st.session_state.agent_state = d.get("state", "")
                elif "_event" in item:
                    _log_event(item["_event"])
                    if "connected" in item["_event"]:
                        st.session_state.status = "live"
                elif "_error" in item:
                    st.session_state.status      = "idle"
                    st.session_state.call_active = False
                    st.error(f"LiveKit error: {item['_error']}")

        if not st.session_state.transcript:
            st.info("Transcript will appear here once the call starts.")
        else:
            for msg in st.session_state.transcript:
                role   = msg.get("role", "user")
                text   = msg.get("text", "")
                avatar = "🧑" if role == "user" else "🤖"
                with st.chat_message(role, avatar=avatar):
                    st.write(text)

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Latency Dashboard
# ═════════════════════════════════════════════════════════════════════════════
if st.session_state.metrics_log:
    st.divider()
    st.header("📊 Latency Dashboard")

    log = st.session_state.metrics_log
    latest = log[-1]
    prev   = log[-2] if len(log) >= 2 else None

    def _delta(key: str) -> float | None:
        if prev is None:
            return None
        return round(latest.get(key, 0) - prev.get(key, 0), 1)

    # ── Big metric cards ──────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            "End-to-end (user-perceived)",
            f"{latest.get('user_perceived_ms', '—')} ms",
            delta=_delta("user_perceived_ms"),
            delta_color="inverse",
            help="Time from end of your speech to first audio out. Sum of EOU + LLM TTFT + TTS TTFB.",
        )
    with c2:
        st.metric(
            "STT end-of-utterance",
            f"{latest.get('eou_delay_ms', '—')} ms",
            delta=_delta("eou_delay_ms"),
            delta_color="inverse",
            help="Delay between when you stopped talking and when the agent committed the transcript.",
        )
    with c3:
        st.metric(
            "LLM first token",
            f"{latest.get('llm_ttft_ms', '—')} ms",
            delta=_delta("llm_ttft_ms"),
            delta_color="inverse",
            help="Time from sending the prompt to receiving the first token from the LLM.",
        )
    with c4:
        st.metric(
            "TTS first audio",
            f"{latest.get('tts_ttfb_ms', '—')} ms",
            delta=_delta("tts_ttfb_ms"),
            delta_color="inverse",
            help="Time from sending text to TTS to receiving the first audio chunk.",
        )

    # ── Turn history table ────────────────────────────────────────────────────
    _TABLE_COLS = [
        "timestamp", "user_perceived_ms", "eou_delay_ms",
        "llm_ttft_ms", "tts_ttfb_ms", "llm_total_ms", "tts_total_ms",
        "llm_prompt_tokens", "llm_completion_tokens",
    ]

    df = pd.DataFrame(log[-20:])
    for col in _TABLE_COLS:
        if col not in df.columns:
            df[col] = None
    df = df[[c for c in _TABLE_COLS if c in df.columns]]

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.strftime("%H:%M:%S")

    with st.expander("Turn history (last 20)", expanded=True):
        st.dataframe(df, use_container_width=True, hide_index=True)

    # ── Trend chart ───────────────────────────────────────────────────────────
    chart_data = pd.DataFrame(log)[["user_perceived_ms"]].rename(
        columns={"user_perceived_ms": "end-to-end (ms)"}
    )
    st.markdown("**End-to-end latency trend**")
    st.line_chart(chart_data, use_container_width=True, height=180)

    # ── Targets reference table ───────────────────────────────────────────────
    st.markdown("**Latency targets**")

    _STAGE_LABELS = {
        "eou_delay_ms":      "STT end-of-utterance",
        "llm_ttft_ms":       "LLM first token",
        "tts_ttfb_ms":       "TTS first audio",
        "user_perceived_ms": "End-to-end",
    }

    def _color_avg(avg: float, target: float) -> str:
        if avg <= target:
            return "🟢"
        elif avg <= target * 1.5:
            return "🟡"
        else:
            return "🔴"

    df_all = pd.DataFrame(log)
    targets_rows = []
    for key, label in _STAGE_LABELS.items():
        target = _TARGETS[key]
        if key in df_all.columns and df_all[key].notna().any():
            avg = round(df_all[key].dropna().mean(), 1)
            icon = _color_avg(avg, target)
            avg_str = f"{icon} {avg} ms"
        else:
            avg_str = "— (no data)"
        targets_rows.append({
            "Stage":       label,
            "Target":      f"< {target} ms",
            "Current avg": avg_str,
        })

    st.table(pd.DataFrame(targets_rows))

    # ── RAG Pipeline Breakdown ────────────────────────────────────────────────
    if st.session_state.rag_metrics_log:
        st.markdown("---")
        st.subheader("🔍 RAG Pipeline Breakdown")

        latest_rag = st.session_state.rag_metrics_log[-1]
        q_preview  = (latest_rag.get("query", "") or "")[:60]
        total_ms   = latest_rag.get("total", latest_rag.get("tool_total_ms", "—"))
        st.caption(f"Last RAG call: query='{q_preview}' → total {total_ms} ms")

        _RAG_STAGES = ["dense_embed", "sparse_embed", "pinecone", "rrf", "rerank", "total"]
        stage_data = {
            stage: latest_rag.get(stage)
            for stage in _RAG_STAGES
            if latest_rag.get(stage) is not None
        }

        if stage_data:
            st.bar_chart(
                pd.DataFrame({"ms": stage_data}),
                use_container_width=True,
                height=220,
            )

        rag_total = latest_rag.get("total")
        if rag_total is not None:
            if rag_total <= 400:
                st.success(f"RAG total {rag_total} ms — within the <400 ms target.")
            else:
                st.warning(
                    f"RAG total {rag_total} ms — above the 400 ms target. "
                    "[Tuning suggestions](#rag-tuning-tips)"
                )
        st.markdown(
            "<a name='rag-tuning-tips'></a>"
            "**Tuning tips:** slow `dense_embed` → cache embeddings or switch to a smaller model; "
            "slow `pinecone` → reduce `top_k_retrieval`; slow `rerank` → reduce `top_k_retrieval` "
            "or switch to `rerank-english-v3.0` for English-only traffic.",
            unsafe_allow_html=True,
        )

    # ── CSV download ──────────────────────────────────────────────────────────
    csv_buf = io.StringIO()
    pd.DataFrame(log).to_csv(csv_buf, index=False)
    st.download_button(
        label="Download metrics CSV",
        data=csv_buf.getvalue().encode("utf-8"),
        file_name=f"rag_metrics_{time.strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )

# ── auto-refresh while call is active ────────────────────────────────────────
if st.session_state.call_active:
    time.sleep(1)
    st.rerun()
