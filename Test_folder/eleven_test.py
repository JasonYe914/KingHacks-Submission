import requests
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

API_KEY = os.getenv("ELEVEN_API_KEY")
if not API_KEY:
    raise RuntimeError("ELEVEN_API_KEY not found. Check your .env file.")

VOICE_ID = "21m00Tcm4TlvDq8ikWAM"  # Rachel (default ElevenLabs voice)

url = f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE_ID}"

headers = {
    "xi-api-key": API_KEY,
    "Content-Type": "application/json"
}

payload = {
    "text": "Hello. This is a test of the Eleven Labs text to speech API.",
    "voice_settings": {
        "stability": 0.4,
        "similarity_boost": 0.75
    }
}

print("Requesting audio from ElevenLabs...")

response = requests.post(url, json=payload, headers=headers)
response.raise_for_status()

with open("test_audio.mp3", "wb") as f:
    f.write(response.content)

print("Success! Audio saved as test_audio.mp3")
