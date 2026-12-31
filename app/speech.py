"""Reads replies aloud with Gemini's text-to-speech models. Each agent has its own voice."""
import base64
import io
import logging
import os
import re
import wave

import httpx

log = logging.getLogger("zaytoona")
VOICES = {"reception": "Kore", "advisor": "Charon", "registration": "Leda"}
STYLE = "warm, friendly customer service. For Arabic, a natural Egyptian (Cairo) accent"
API = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiSpeech:
    def __init__(self, client: httpx.Client | None = None):
        self._key = os.environ["LLM_API_KEY"]
        # The first model that answers is used.
        self._models = os.getenv("TTS_MODELS", "gemini-3.8-flash-lite-tts,gemini-3.8-flash-tts").split(",")
        self._client = client or httpx.Client(timeout=40)

    def speak(self, text: str, agent: str) -> bytes:
        """Return a WAV file."""
        body = {
            "contents": [{"role": "user", "parts": [{"text": text, "speechMetadata": {"style": STYLE}}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"voice": VOICES[agent]}},
            },
        }
        problem = "no speech model is set"
        for model in self._models:
            response = self._client.post(
                f"{API}/{model.strip()}:generateContent", json=body, headers={"x-goog-api-key": self._key}
            )
            if response.is_success:
                return _wav(response.json())
            problem = f"{model}: {response.status_code} {response.text[:300]}"
            log.warning("Speech model failed: %s", problem)
        raise RuntimeError(problem)


def _wav(data: dict) -> bytes:
    parts = [p["inlineData"] for p in data["candidates"][0]["content"]["parts"] if "inlineData" in p]
    audio = b"".join(base64.b64decode(p["data"]) for p in parts)
    if not audio:
        raise RuntimeError("The speech model returned no audio")
    if audio[:4] == b"RIFF":
        return audio
    # Some models return raw samples, with the rate in the type: audio/L16;rate=24000
    rate = re.search(r"rate=(\d+)", parts[0].get("mimeType", ""))
    file = io.BytesIO()
    with wave.open(file, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(int(rate.group(1)) if rate else 24000)
        out.writeframes(audio)
    return file.getvalue()
