# BioHealth Voice Agent

A self-hosted, bilingual inbound voice agent for BioHealth, an industrial healthcare accelerator in Riyadh, Saudi Arabia. When someone calls your Twilio phone number, they are connected in real time to an AI assistant that speaks fluent English and Arabic — including the Saudi and Khaleeji dialects — and automatically responds in whichever language the caller uses. The agent is powered by Deepgram (speech recognition), OpenAI (reasoning), and ElevenLabs (voice), orchestrated by LiveKit Agents. At the end of every call, a summary is automatically logged to an Airtable table including the caller's number, the full transcript, and the call duration.

---

## Pre-flight setup checklist

Complete every item below before running any code. Each service requires its own account.

- [ ] **LiveKit Cloud** — create an account at [livekit.io](https://livekit.io), create a new project, and copy the **WebSocket URL**, **API Key**, and **API Secret** from the project settings.
- [ ] **Deepgram** — create an account at [deepgram.com](https://deepgram.com) and generate an **API Key** from the dashboard. The free tier includes enough credits for testing.
- [ ] **OpenAI** — create an account at [platform.openai.com](https://platform.openai.com), add a payment method, and generate an **API Key**. Confirm your account has access to `gpt-4o-mini` (available on all paid tiers).
- [ ] **ElevenLabs** — create an account at [elevenlabs.io](https://elevenlabs.io), browse the Voice Library, and pick a voice that supports the `eleven_multilingual_v2` model. Copy the **Voice ID** from the voice detail page.
  - **Important:** audition each candidate voice speaking Arabic before committing. ElevenLabs lists many voices as "multilingual", but the Arabic pronunciation quality varies significantly between them. Play a sample Arabic sentence in the voice editor before saving your choice.
- [ ] **LiveKit Phone Numbers**: Bought a US number in **LiveKit Cloud → Telephony → Phone Numbers**. Created a dispatch rule under **Telephony → Dispatch Rules** that targets the agent named `biohealth-voice-agent` and routes incoming calls to a unique room (e.g. `roomPrefix: "call-"`). The number is assigned to that dispatch rule.

  Use this JSON in the dispatch rule editor:
  ```json
  {
    "name": "BioHealth inbound",
    "agent_name": "biohealth-voice-agent",
    "rule": {
      "dispatchRuleIndividual": {
        "roomPrefix": "call-"
      }
    }
  }
  ```
- [ ] **Airtable** — create an account at [airtable.com](https://airtable.com), create a new base, and add a table named exactly `call_logs` with the following fields:

  | Field name | Field type |
  |---|---|
  | `caller_number` | Single line text |
  | `duration_seconds` | Number |
  | `transcript` | Long text |
  | `created_at` | Date (enable "Include time") |

  Then go to **Account → Developer Hub → Personal Access Tokens**, create a token, and grant it the `data.records:write` scope scoped to that specific base only. Copy the token — it is only shown once.

---

## Environment variables

Copy `.env.example` to `.env` and fill in every value. The table below explains each key.

| Variable | What it is | Where to find it | Expected format |
|---|---|---|---|
| `LIVEKIT_URL` | The WebSocket address of your LiveKit Cloud project | LiveKit dashboard → project settings | `wss://your-project.livekit.cloud` |
| `LIVEKIT_API_KEY` | Public API key for authenticating the worker | LiveKit dashboard → project settings | String starting with `API` |
| `LIVEKIT_API_SECRET` | Secret paired with the API key — keep private | LiveKit dashboard → project settings | Long alphanumeric string |
| `DEEPGRAM_API_KEY` | Authenticates requests to Deepgram's transcription API | Deepgram dashboard → API Keys | Long alphanumeric string |
| `OPENAI_API_KEY` | Authenticates requests to OpenAI's chat API | platform.openai.com → API Keys | String starting with `sk-` |
| `ELEVENLABS_API_KEY` | Authenticates requests to ElevenLabs' TTS API | ElevenLabs dashboard → Profile → API Key | Long alphanumeric string |
| `ELEVENLABS_VOICE_ID` | Selects which ElevenLabs voice the agent speaks with | ElevenLabs Voice Library → voice detail page | Short alphanumeric ID, e.g. `21m00Tcm4TlvDq8ikWAM` |
| `AIRTABLE_PAT` | Personal Access Token for writing call logs | Airtable → Developer Hub → Personal Access Tokens | String starting with `pat` |
| `AIRTABLE_BASE_ID` | Identifies which Airtable base to write to | The URL of your base: `airtable.com/YOUR_BASE_ID/...` | String starting with `app` |
| `AIRTABLE_TABLE_NAME` | The table inside the base to write rows to | Must match exactly — default is `call_logs` | Plain text, default: `call_logs` |
| `TWILIO_AUTH_TOKEN` | Used by the optional webhook server to verify Twilio requests | Twilio console → Account Info | Long alphanumeric string |
| `MAX_CALL_DURATION_SECONDS` | Hard cutoff to prevent runaway API costs | Set this yourself | Integer in seconds, default: `600` (10 minutes) |

---

## RAG setup (Pinecone)

The agent uses Pinecone for vector search and Cohere for multilingual reranking. Both are fully managed cloud services — no Docker required.

### One-time setup

- [ ] Sign up at [app.pinecone.io](https://app.pinecone.io) and create a new project. Copy the API key into `PINECONE_API_KEY` in `.env`.
- [ ] Pick a cloud and region close to your VPS (e.g. `aws` / `us-east-1`) and set `PINECONE_CLOUD` and `PINECONE_REGION` in `.env`.
- [ ] Sign up at [dashboard.cohere.com](https://dashboard.cohere.com) and copy the API key into `COHERE_API_KEY` in `.env`.
- [ ] Drop your knowledge documents (PDF, DOCX, MD, TXT) into the `data/` folder.

### Build the knowledge base

```bash
python -m rag.ingest
```

This will:
1. Create two Pinecone indexes (dense + sparse) if they don't exist
2. Load all documents from `data/`
3. Chunk them semantically
4. Embed each chunk with OpenAI (dense) and SPLADE++ (sparse, runs locally)
5. Upsert into both indexes

The script is idempotent — re-running it overwrites existing chunks with the same ID, so updating documents and re-running is safe. To fully replace the knowledge base, delete both indexes in the Pinecone dashboard first, then re-run.

### Updating the knowledge base

1. Add, remove, or edit files in `data/`
2. Re-run `python -m rag.ingest`

### Production cost monitoring

Watch these three metrics:
- **Cohere rerank usage** ([dashboard.cohere.com](https://dashboard.cohere.com)) — biggest variable cost per call
- **OpenAI embedding token spend** — only billed at ingest time, not per call
- **Pinecone read units per query** — visible in the Pinecone dashboard under your index

---

## Local testing

These steps run the agent on your own machine. You will need Python 3.11 or newer.

**1. Create and activate a virtual environment**

On macOS / Linux:
```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows (Command Prompt):
```bat
python -m venv .venv
.venv\Scripts\activate
```

On Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Create your `.env` file**
```bash
cp .env.example .env
```
Open `.env` in any text editor and fill in every value from the table above.

**3.5. Drop your knowledge documents into `data/`**

Copy any PDFs, DOCX, Markdown, or plain-text files you want the agent to know about into the `data/` folder. The folder is gitignored so documents are never committed.

**3.6. Build the knowledge base (one-time, or whenever docs change)**
```bash
python -m rag.ingest
```
Wait for the completion banner before starting the agent. This only needs to be re-run when you add or update documents.

**4. Start the agent in development mode**
```bash
python agent.py dev
```
The `dev` command connects to your LiveKit Cloud project and prints log output to the terminal. You should see a line confirming the worker is registered.

**5. Place a test call**

Run `python agent.py dev`, wait for the `registered worker` log line, then call your LiveKit phone number from any phone. The agent should answer, greet you in English and Arabic, and the conversation will appear in your terminal logs. After you hang up, check your Airtable `call_logs` table for the logged row.

---

## Local testing without a phone call (with RAG document upload)

The Streamlit UI lets you:
1. Upload knowledge documents (PDF, DOCX, MD, TXT)
2. Watch them get chunked, embedded, and pushed to Pinecone in real time
3. Then talk to the agent through your laptop mic — no phone call required
4. See the live transcript of every turn as it happens

### Run it

Two terminals:

Terminal 1 — start the agent:
```bash
python agent.py dev
```

Terminal 2 — start the UI:
```bash
streamlit run local_test.py
```

Then open [http://localhost:8501](http://localhost:8501).

Or on Windows, double-click `run_local_test.bat` — it opens both terminals for you.

### Workflow

1. **Upload documents** in Section 1. Drag and drop or click to browse. Multiple files at once is fine.
2. Click **Process documents**. A progress bar shows each stage: loading → chunking → embedding (dense + sparse) → upserting to Pinecone. Typical time: ~15 seconds for a 20-page PDF.
3. Once you see "✅ Knowledge base ready", the **Start call** button in Section 2 becomes active.
4. Click **Start call**, allow mic access, and start talking. Watch the transcript in Section 3 update live.

### Re-ingesting

- Re-uploading the same filename overwrites existing chunks (deterministic chunk IDs). Safe to do anytime.
- Tick **Replace existing knowledge base** if you want to wipe Pinecone and rebuild from scratch — useful when you've removed documents.
- Use **Clear data folder** to delete local copies in `data/` (does NOT touch Pinecone).

### Costs of local testing

Per call you pay:
- OpenAI LLM (`gpt-4o-mini`): ~$0.001/minute
- OpenAI TTS: ~$0.015/minute
- Deepgram STT: ~$0.005/minute
- Cohere reranker: ~$0.001 per RAG search
- Pinecone reads: negligible on serverless

Per ingestion you pay:
- OpenAI `text-embedding-3-large`: ~$0.13 per million tokens (one-time per chunk batch)

Total: well under $0.10 per local test session. No telephony cost.

---

## VPS deployment

The agent is a long-running process, not a serverless function. It must stay alive continuously to answer calls. The recommended way to manage it on a Linux VPS (Ubuntu, Debian, etc.) is with **systemd**.

**Create the service file**

Create the file `/etc/systemd/system/voice-agent.service` with the content below. Replace the placeholder paths and username with your actual values.

```ini
[Unit]
Description=BioHealth Voice Agent
After=network-online.target
Wants=network-online.target

[Service]
# The user account that owns the project files.
# Create a dedicated user rather than running as root.
User=youruser

# Full path to the directory containing agent.py.
WorkingDirectory=/home/youruser/voice-agent

# Full path to the Python interpreter inside the virtual environment.
ExecStart=/home/youruser/voice-agent/.venv/bin/python agent.py start

# Restart the process automatically if it crashes.
Restart=always
RestartSec=5

# Load environment variables from the .env file.
# The file must exist and be readable by User= above.
EnvironmentFile=/home/youruser/voice-agent/.env

# Send all output to the systemd journal (readable with journalctl).
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

**Enable and start the service**

Run these commands in order:
```bash
# Tell systemd to pick up the new service file.
sudo systemctl daemon-reload

# Start the service automatically on every boot.
sudo systemctl enable voice-agent

# Start it now.
sudo systemctl start voice-agent

# Confirm it is running.
sudo systemctl status voice-agent

# Stream live logs (Ctrl+C to stop).
journalctl -u voice-agent -f
```

> **Region tip:** host your VPS in the same geographic region as your LiveKit Cloud project (e.g. both in `eu-west` or both in `us-east`). A VPS in Frankfurt connecting to a LiveKit project in Singapore adds unnecessary round-trip latency to every audio packet.

---

## VAD tuning guide

VAD (Voice Activity Detection) is the component that decides when the caller has finished speaking and it is the agent's turn to reply. The four thresholds in `agent.py` control how it behaves. If the conversation feels unnatural, adjust one value at a time and test by calling the number.

**Agent cuts callers off mid-sentence**
The agent is ending the turn too quickly. Raise `min_silence_duration` — try `0.7` first, then `0.85` if the problem persists. This gives callers who pause briefly while thinking more time before the agent jumps in.

**Awkward dead air after the caller stops talking**
The agent is waiting too long before replying. Lower `min_silence_duration` — try `0.4`. Do not go below `0.35` or the agent will start cutting people off.

**Agent triggers on background noise, music, or echoes**
The agent is treating non-speech sounds as speech. Raise `activation_threshold` — try `0.6` or `0.7`. This makes Silero more conservative about what it classifies as a human voice.

**Agent misses quiet callers or callers with strong accents**
Silero is scoring their speech too low to cross the threshold. Lower `activation_threshold` — try `0.35`. Test that background noise does not start triggering false turns before deploying.

---

## Troubleshooting

**Agent doesn't pick up**: Check that the agent terminal shows `registered worker` before you call. Verify in **LiveKit Cloud → Telephony → Calls** that the inbound call actually arrived. If the call arrived but no agent joined, the dispatch rule's `agent_name` doesn't match the `agent_name` in `agent.py` — both must be exactly `biohealth-voice-agent` (case-sensitive).

**Arabic sounds robotic or unnatural**
The chosen ElevenLabs voice may not render Arabic well even if it is listed as multilingual. Try a different `ELEVENLABS_VOICE_ID` — audition several voices in the ElevenLabs voice editor by typing an Arabic sentence. Alternatively, switch `model` in `agent.py` from `eleven_multilingual_v2` to `eleven_turbo_v2_5`, which uses a different synthesis path that some voices sound better on.

**High latency — noticeable delay before the agent replies**
First check the VPS region. Open the LiveKit dashboard, find your project's region, and compare it to your VPS provider's region. If they are far apart (e.g. VPS in the US, LiveKit in Asia), migrating the VPS closer will have the largest impact. If regions already match, check your Deepgram and ElevenLabs response times in the logs — the `metrics_collected` events print per-turn timing.

**Airtable is not logging calls**
Check the agent logs immediately after a call ends — there will be an explicit error line if Airtable rejected the write. The most common causes are: the PAT does not have `data.records:write` scope, the PAT was scoped to a different base than `AIRTABLE_BASE_ID`, or the table name in Airtable does not exactly match `AIRTABLE_TABLE_NAME`. Airtable returns a descriptive error body that is printed to the log.
