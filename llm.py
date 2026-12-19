import os, json
from groq import Groq

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

def ask(system, user, as_json=False):
    client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=5)
    extra = {"response_format": {"type": "json_object"}} if as_json else {}
    if "gpt-oss" in MODEL:
        extra["reasoning_effort"] = "low"
    r = client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}], **extra)
    text = r.choices[0].message.content
    return json.loads(text) if as_json else text

def transcribe(audio_bytes, filename="speech.wav"):
    """Speech to text with Groq Whisper. Drops segments Whisper itself marks as unlikely to be speech."""
    client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=3)
    r = client.audio.transcriptions.create(
        file=(filename, audio_bytes), model="whisper-large-v3-turbo", language="en",
        response_format="verbose_json", temperature=0.0)
    data = r.model_dump() if hasattr(r, "model_dump") else {}
    segments = data.get("segments") or []
    if segments:
        keep = [s for s in segments
                if s.get("no_speech_prob", 0) < 0.5 and s.get("avg_logprob", 0) > -1.2]
        return " ".join(str(s.get("text", "")).strip() for s in keep)
    return getattr(r, "text", "") or ""