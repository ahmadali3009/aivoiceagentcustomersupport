"""
Quick sanity check for ElevenLabs credentials and voice ID.
Run before starting the agent: python check_elevenlabs.py
"""
import os
import sys
import urllib.request
import urllib.error
import json
from dotenv import load_dotenv

load_dotenv()

api_key   = os.getenv("ELEVENLABS_API_KEY", "")
voice_id  = os.getenv("ELEVENLABS_VOICE_ID", "")

print(f"ELEVENLABS_API_KEY : {'SET (' + api_key[:8] + '...)' if api_key else 'MISSING'}")
print(f"ELEVENLABS_VOICE_ID: {voice_id if voice_id else 'MISSING'}")

if not api_key:
    print("\nERROR: ELEVENLABS_API_KEY is not set in .env — rename ELEVEN_API_KEY to ELEVENLABS_API_KEY")
    sys.exit(1)

if not voice_id:
    print("\nERROR: ELEVENLABS_VOICE_ID is not set in .env")
    sys.exit(1)

def elevenlabs_get(path):
    req = urllib.request.Request(
        f"https://api.elevenlabs.io/v1{path}",
        headers={"xi-api-key": api_key},
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())

# 1. Check API key and account credits
print("\n[1] Checking API key and account credits...")
try:
    user = elevenlabs_get("/user")
    sub = user.get("subscription", {})
    used      = sub.get("character_count", 0)
    limit     = sub.get("character_limit", 0)
    remaining = limit - used
    tier      = sub.get("tier", "unknown")
    print(f"    OK — tier: {tier} | characters used: {used}/{limit} | remaining: {remaining}")
    if remaining < 50:
        print("    WARNING — very few characters remaining. Top up credits before making calls.")
except urllib.error.HTTPError as e:
    if e.code == 401:
        print("    FAIL — API key rejected (401). Paste a fresh key into ELEVENLABS_API_KEY in .env.")
        sys.exit(1)
    print(f"    FAIL — HTTP {e.code}: {e.read().decode()}")
    sys.exit(1)

# 2. Check voice ID exists
print(f"\n[2] Checking voice ID '{voice_id}'...")
try:
    voice = elevenlabs_get(f"/voices/{voice_id}")
    print(f"    OK — voice found: '{voice.get('name')}'")
except urllib.error.HTTPError as e:
    if e.code == 404:
        print(f"    FAIL — voice ID '{voice_id}' not found. Update ELEVENLABS_VOICE_ID in .env.")
    else:
        print(f"    FAIL — HTTP {e.code}: {e.read().decode()}")
    sys.exit(1)

# 3. Test actual TTS synthesis with eleven_multilingual_v2
print(f"\n[3] Testing TTS synthesis (eleven_multilingual_v2)...")
try:
    tts_req = urllib.request.Request(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
        data=json.dumps({
            "text": "Hello, BioHealth.",
            "model_id": "eleven_multilingual_v2",
        }).encode(),
        headers={"xi-api-key": api_key, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(tts_req) as resp:
        audio_bytes = len(resp.read())
        print(f"    OK — received {audio_bytes} bytes of audio. TTS is working.")
        print("\nAll checks passed. Safe to run the agent.")
except urllib.error.HTTPError as e:
    body = e.read().decode()
    print(f"    FAIL — HTTP {e.code}: {body}")
    if e.code == 401:
        print("    Hint: API key rejected at synthesis time.")
    elif e.code == 422:
        print("    Hint: model 'eleven_multilingual_v2' may not be available on your tier.")
        print("    Try changing the model in agent.py to 'eleven_turbo_v2_5' and re-run this check.")
    sys.exit(1)
