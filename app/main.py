"""Web server: the chat page, the chat API and the limits that protect a public demo."""
import hashlib
import hmac
import logging
import os
import time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from .agents import OpenAICompatibleLLM, Orchestrator, Session
from .speech import GeminiSpeech
from .store import ChatBusy, MemoryStore, PostgresStore
from .tools import Center

log = logging.getLogger("zaytoona")
STATIC = Path(__file__).parent / "static"
RETRY_DATABASE_AFTER = 60  # seconds
MAX_AUDIO = 1_000_000  # bytes, about 30 seconds of the audio the page sends
LANGUAGES = {"ar": "Egyptian Arabic", "en": "English"}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    session_id: str | None = Field(default=None, max_length=64)


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1500)
    agent: Literal["reception", "advisor", "registration"]
    ticket: str = Field(max_length=64)


class Stores:
    """Uses the database when it answers, and memory when it doesn't."""

    def __init__(self, database=None):
        self.memory = MemoryStore()
        self.database = database
        self._down_until = 0.0

    def run(self, action):
        """Call action(store). If the database can't be reached, run it with memory instead."""
        if self.database and time.time() >= self._down_until:
            import psycopg

            try:
                return self.database, action(self.database)
            except psycopg.Error:
                log.exception("Database problem: using memory for %s seconds", RETRY_DATABASE_AFTER)
                self._down_until = time.time() + RETRY_DATABASE_AFTER
        return self.memory, action(self.memory)


def visitor(request: Request) -> str:
    """A scrambled address, so that raw IP addresses are never saved."""
    address = request.client.host if request.client else "unknown"
    if os.getenv("VERCEL"):  # Vercel sets this header itself, so visitors can't fake it
        address = request.headers.get("x-forwarded-for", address).split(",")[0].strip()
    day = time.strftime("%Y-%m-%d", time.gmtime())
    secret = os.getenv("CRON_SECRET", "local").encode()
    return hmac.new(secret, f"{day}:{address}".encode(), hashlib.sha256).hexdigest()[:20]


def speech_ticket(text: str, agent: str) -> str:
    """Proves that a reply came from our agents, so /api/speak can't be used to read out anything else."""
    secret = os.getenv("CRON_SECRET", "") + os.getenv("LLM_API_KEY", "")
    return hmac.new(secret.encode(), f"{agent}:{text}".encode(), hashlib.sha256).hexdigest()


def check_limits(store, who: str, kind: str = "chat") -> None:
    """Caps on use, so that strangers cannot run up the API bill. Chat, listening and speaking count separately."""
    minute, day = int(time.time() // 60), time.strftime("%Y-%m-%d", time.gmtime())
    if store.count(f"minute:{kind}:{who}:{minute}", 60) > int(os.getenv("MAX_PER_MINUTE", "10")):
        raise HTTPException(429, "Too many messages. Please wait a minute.")
    if store.count(f"day:{kind}:{day}", 86400) > int(os.getenv("MAX_PER_DAY", "300")):
        raise HTTPException(429, "The demo has reached today's limit. Please come back tomorrow.")


def create_app(llm=None, database=None, speech=None) -> FastAPI:
    app = FastAPI(title="Zaytoona agents")
    if llm is None and os.getenv("LLM_API_KEY"):
        llm = OpenAICompatibleLLM()
        if speech is None and "googleapis.com" in str(llm.client.base_url):
            speech = GeminiSpeech()
    if database is None and os.getenv("DATABASE_URL"):
        database = PostgresStore(os.environ["DATABASE_URL"])
    stores = Stores(database)

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "model_ready": llm is not None, "database_configured": database is not None}

    @app.get("/api/cleanup")
    def cleanup(request: Request):
        """Called by the cron jobs in vercel.json. Deletes old demo data."""
        secret = os.getenv("CRON_SECRET")
        given = request.headers.get("authorization", "")
        if not secret or not hmac.compare_digest(given.encode(), f"Bearer {secret}".encode()):
            raise HTTPException(401, "Not allowed.")
        store, result = stores.run(lambda s: s.cleanup())
        if database and store is not database:
            raise HTTPException(503, "The database did not answer.")  # shows up as a failed cron job
        return {"store": store.name, **result}

    @app.post("/api/chat")
    def chat(body: ChatRequest, request: Request):
        if llm is None:
            raise HTTPException(503, "The demo has no API key yet. Set LLM_API_KEY and restart.")
        text = body.message.strip()
        if not text:
            raise HTTPException(422, "Please type a message.")
        who = visitor(request)

        def begin(store):
            check_limits(store, who)
            return store.open_chat(body.session_id)

        try:
            store, (chat_id, saved) = stores.run(begin)
        except ChatBusy as error:
            raise HTTPException(409, "Still answering your last message. Please wait a moment.") from error

        session = Session.load(chat_id, saved)
        started = time.perf_counter()
        try:
            result = Orchestrator(llm, Center(store)).reply(session, text)
            store.close_chat(chat_id, session.dump())
        except Exception as error:  # the provider or the database can fail in many ways
            log.exception("Reply failed")
            try:
                store.close_chat(chat_id, None)
            except Exception:
                log.exception("Could not unlock the chat")
            raise HTTPException(502, "The AI service did not answer. Please try again.") from error
        return {
            "session_id": chat_id,
            "seconds": round(time.perf_counter() - started, 2),
            "speech_ticket": speech_ticket(result["reply"], result["agent"]),
            **result,
        }

    @app.post("/api/transcribe")
    async def transcribe(request: Request, lang: str = "ar"):
        """Speech to text. The recording is sent to the AI provider and not saved here."""
        if llm is None:
            raise HTTPException(503, "The demo has no API key yet. Set LLM_API_KEY and restart.")
        audio = b""
        async for part in request.stream():
            audio += part
            if len(audio) > MAX_AUDIO:
                raise HTTPException(413, "That recording is too long. Please keep it under 25 seconds.")
        if audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
            raise HTTPException(422, "The recording could not be read.")
        who = visitor(request)
        await run_in_threadpool(stores.run, lambda store: check_limits(store, who, "listen"))
        try:
            text = await run_in_threadpool(llm.transcribe, audio, LANGUAGES.get(lang, LANGUAGES["ar"]))
        except Exception as error:
            log.exception("Transcription failed")
            raise HTTPException(502, "The AI service could not listen right now. Please type instead.") from error
        return {"text": text[:500]}

    @app.post("/api/speak")
    def speak(body: SpeakRequest, request: Request):
        """Read one of the agents' own replies aloud. The page uses the browser's voice if this fails."""
        if not hmac.compare_digest(body.ticket.encode(), speech_ticket(body.text, body.agent).encode()):
            raise HTTPException(403, "Only the agents' replies can be read aloud.")
        if speech is None:
            raise HTTPException(503, "No speech model is set.")
        who = visitor(request)
        stores.run(lambda store: check_limits(store, who, "speak"))
        try:
            return Response(speech.speak(body.text, body.agent), media_type="audio/wav")
        except Exception as error:
            log.exception("Speech failed")
            raise HTTPException(502, "The speech service did not answer.") from error

    return app


load_dotenv()  # reads .env when it exists; on a host, use its environment settings
app = create_app()
