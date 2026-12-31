from fastapi.testclient import TestClient

from app.main import create_app
from app.retrieval import KnowledgeBase, normalize
from app.store import PostgresStore
from evals.run_retrieval import CASES, score


class EchoLLM:
    def complete(self, messages, tools):
        users = [m["content"] for m in messages if m["role"] == "user"]
        return {"role": "assistant", "content": f"{len(users)}: {users[-1]}"}


class BrokenLLM:
    def complete(self, messages, tools):
        raise RuntimeError("secret provider detail")


def test_chat_keeps_the_conversation_across_copies_of_the_app(store):
    """On Vercel, each message may reach a different copy. They share only the store."""
    if store.name == "memory":
        client = other_copy = TestClient(create_app(EchoLLM()))
    else:
        client, other_copy = (TestClient(create_app(EchoLLM(), store)) for _ in range(2))
    first = client.post("/api/chat", json={"message": "hi"}).json()
    second = other_copy.post("/api/chat", json={"message": "again", "session_id": first["session_id"]}).json()
    assert second["session_id"] == first["session_id"]
    assert second["reply"] == "2: again"


def test_unknown_session_gets_a_new_id():
    client = TestClient(create_app(EchoLLM()))
    data = client.post("/api/chat", json={"message": "hi", "session_id": "guess"}).json()
    assert data["session_id"] != "guess"


def test_input_limits():
    client = TestClient(create_app(EchoLLM()))
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/chat", json={"message": "   "}).status_code == 422
    assert client.post("/api/chat", json={"message": "x" * 501}).status_code == 422


def test_rate_limit(monkeypatch):
    monkeypatch.setenv("MAX_PER_MINUTE", "2")
    client = TestClient(create_app(EchoLLM()))
    codes = [client.post("/api/chat", json={"message": "hi"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_provider_errors_are_hidden():
    response = TestClient(create_app(BrokenLLM())).post("/api/chat", json={"message": "hi"})
    assert response.status_code == 502 and "secret" not in response.text


def test_page_and_health_work_without_a_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    client = TestClient(create_app())
    assert "Zaytoona" in client.get("/").text
    assert client.get("/health").json()["model_ready"] is False
    assert client.post("/api/chat", json={"message": "hi"}).status_code == 503


class FlakyLLM(EchoLLM):
    fail = False

    def complete(self, messages, tools):
        if self.fail:
            raise RuntimeError("down")
        return super().complete(messages, tools)


def test_chat_continues_after_a_failed_reply():
    llm = FlakyLLM()
    client = TestClient(create_app(llm))
    chat_id = client.post("/api/chat", json={"message": "one"}).json()["session_id"]
    llm.fail = True
    assert client.post("/api/chat", json={"message": "lost", "session_id": chat_id}).status_code == 502
    llm.fail = False
    data = client.post("/api/chat", json={"message": "two", "session_id": chat_id}).json()
    assert data["reply"] == "2: two"  # the failed message is not in the history


def test_chat_still_works_when_the_database_is_down():
    app = create_app(EchoLLM(), PostgresStore("postgresql://nobody@127.0.0.1:1/none"))
    client = TestClient(app)
    first = client.post("/api/chat", json={"message": "hi"}).json()
    second = client.post("/api/chat", json={"message": "again", "session_id": first["session_id"]}).json()
    assert second["reply"] == "2: again"


def test_cleanup_needs_the_secret(monkeypatch):
    client = TestClient(create_app(EchoLLM()))
    monkeypatch.delenv("CRON_SECRET", raising=False)
    assert client.get("/api/cleanup").status_code == 401
    monkeypatch.setenv("CRON_SECRET", "s3cret-value-for-tests")
    assert client.get("/api/cleanup", headers={"Authorization": "Bearer wrong"}).status_code == 401
    good = client.get("/api/cleanup", headers={"Authorization": "Bearer s3cret-value-for-tests"})
    assert good.json() == {"store": "memory", "chats_deleted": 0}


def test_cron_job_fails_loudly_when_the_database_is_down(monkeypatch):
    monkeypatch.setenv("CRON_SECRET", "s3cret-value-for-tests")
    client = TestClient(create_app(EchoLLM(), PostgresStore("postgresql://nobody@127.0.0.1:1/none")))
    assert client.get("/api/cleanup", headers={"Authorization": "Bearer s3cret-value-for-tests"}).status_code == 503


WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 100


class ListeningLLM(EchoLLM):
    def transcribe(self, wav, language):
        return f"{language}, {len(wav)} bytes"


def test_speech_to_text():
    client = TestClient(create_app(ListeningLLM()))
    assert client.post("/api/transcribe?lang=en", content=WAV).json() == {"text": f"English, {len(WAV)} bytes"}
    assert client.post("/api/transcribe?lang=ar", content=WAV).json()["text"].startswith("Egyptian Arabic")


def test_bad_recordings_are_refused():
    client = TestClient(create_app(ListeningLLM()))
    assert client.post("/api/transcribe", content=b"not audio").status_code == 422
    assert client.post("/api/transcribe", content=WAV + b"0" * 1_000_000).status_code == 413


def test_recordings_count_towards_the_limit(monkeypatch):
    monkeypatch.setenv("MAX_PER_MINUTE", "1")
    client = TestClient(create_app(ListeningLLM()))
    assert client.post("/api/transcribe", content=WAV).status_code == 200
    assert client.post("/api/chat", json={"message": "hi"}).status_code == 429


def test_arabic_spelling_variants_match():
    assert normalize("الأيلتس") == normalize("الايلتس")
    assert normalize("٢٤٠٠") == normalize("2,400")


def test_unrelated_text_finds_nothing():
    assert KnowledgeBase().search("zzz qqq") == []


def test_search_quality_does_not_drop():
    _, top3 = score(KnowledgeBase(), "letters", CASES)
    assert top3 / len(CASES) >= 0.8
