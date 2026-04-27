"""
Quick sanity check for OpenAI TTS before running the agent.
Run: python check_openai_tts.py
Saves a test audio file (test_tts.mp3) you can play to hear the voice.
"""
import os
import sys
import urllib.request
import urllib.error
import json
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY", "")

print(f"OPENAI_API_KEY: {'SET (' + api_key[:8] + '...)' if api_key else 'MISSING'}")

if not api_key:
    print("\nERROR: OPENAI_API_KEY is not set in .env")
    sys.exit(1)

# Test English
print("\n[1] Testing English TTS (voice=nova, model=tts-1)...")
payload = json.dumps({
    "model": "tts-1",
    "voice": "nova",
    "input": "Hello and marhaba, you've reached BioHealth Medical Center. How can I help you today?",
}).encode()

req = urllib.request.Request(
    "https://api.openai.com/v1/audio/speech",
    data=payload,
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    },
    method="POST",
)
try:
    with urllib.request.urlopen(req) as resp:
        audio = resp.read()
        with open("test_tts_english.mp3", "wb") as f:
            f.write(audio)
        print(f"    OK — {len(audio)} bytes — saved to test_tts_english.mp3")
except urllib.error.HTTPError as e:
    body = e.read().decode()
    print(f"    FAIL — HTTP {e.code}: {body}")
    sys.exit(1)

# Test Arabic
print("\n[2] Testing Arabic TTS (voice=nova, model=tts-1)...")
payload = json.dumps({
    "model": "tts-1",
    "voice": "nova",
    "input": "مرحباً، وصلتم إلى مركز بايو هيلث الطبي. كيف أقدر أساعدك اليوم؟",
}).encode()

req = urllib.request.Request(
    "https://api.openai.com/v1/audio/speech",
    data=payload,
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    },
    method="POST",
)
try:
    with urllib.request.urlopen(req) as resp:
        audio = resp.read()
        with open("test_tts_arabic.mp3", "wb") as f:
            f.write(audio)
        print(f"    OK — {len(audio)} bytes — saved to test_tts_arabic.mp3")
except urllib.error.HTTPError as e:
    body = e.read().decode()
    print(f"    FAIL — HTTP {e.code}: {body}")
    sys.exit(1)

print("\nAll checks passed. OpenAI TTS is working.")
print("Play test_tts_english.mp3 and test_tts_arabic.mp3 to audition the voice.")
print("Safe to run: .venv/Scripts/python agent.py dev")
