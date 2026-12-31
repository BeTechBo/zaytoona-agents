"""Where chats, bookings and usage counts are kept.

PostgresStore is shared by every copy of the app, so it works on Vercel.
MemoryStore is used on a laptop, in tests, and when the database cannot be reached.
Both have the same methods.
"""
import json
import secrets
import threading
import time
import uuid
from pathlib import Path

CLASSES = {
    c["class_id"]: c
    for c in json.loads((Path(__file__).resolve().parent.parent / "data" / "classes.json").read_text(encoding="utf-8"))
}
KEEP_HOURS = 24  # chats and bookings are deleted after this
BUSY_SECONDS = 90  # a chat is unlocked after this, even if the server stopped halfway


class ChatBusy(Exception):
    """The previous message in this chat is still being answered."""


def new_code() -> str:
    return "ZT-" + secrets.token_hex(3).upper()


class MemoryStore:
    name = "memory"

    def __init__(self, max_chats: int = 500):
        self._chats: dict[str, dict] = {}
        self._bookings: dict[str, dict] = {}
        self._usage: dict[str, list] = {}
        self._max_chats = max_chats
        self._lock = threading.Lock()

    def open_chat(self, chat_id: str | None) -> tuple[str, dict | None]:
        """Lock a chat and return its saved state. An unknown id starts a new chat."""
        self.cleanup()
        with self._lock:
            chat = self._chats.get(chat_id) if chat_id else None
            if chat:
                if chat["busy_until"] > time.time():
                    raise ChatBusy
                chat["busy_until"] = time.time() + BUSY_SECONDS
                return chat_id, json.loads(chat["state"])
            if len(self._chats) >= self._max_chats:
                self._delete(min(self._chats, key=lambda key: self._chats[key]["updated"]))
            chat_id = uuid.uuid4().hex
            self._chats[chat_id] = {
                "state": "null", "busy_until": time.time() + BUSY_SECONDS, "updated": time.time()
            }
            return chat_id, None

    def close_chat(self, chat_id: str, state: dict | None) -> None:
        """Unlock a chat. Passing None keeps the last saved state."""
        with self._lock:
            chat = self._chats.get(chat_id)
            if chat:
                chat["busy_until"] = 0
                chat["updated"] = time.time()
                if state is not None:
                    chat["state"] = json.dumps(state, ensure_ascii=False)

    def free_seats(self, class_id: str) -> int:
        with self._lock:
            return self._free(class_id)

    def _free(self, class_id: str) -> int:
        taken = sum(b["class_id"] == class_id for b in self._bookings.values())
        return max(CLASSES[class_id]["seats"] - taken, 0)

    def book(self, chat_id: str, class_id: str, first_name: str) -> str | None:
        """Take a seat and return the code, or None when the class is full."""
        with self._lock:
            if self._free(class_id) < 1:
                return None
            code = new_code()
            self._bookings[code] = {"chat_id": chat_id, "class_id": class_id, "first_name": first_name}
            return code

    def booking_code(self, chat_id: str) -> str | None:
        with self._lock:
            return next((code for code, b in self._bookings.items() if b["chat_id"] == chat_id), None)

    def cancel(self, chat_id: str, code: str) -> bool:
        """Only the chat that made a booking can cancel it."""
        with self._lock:
            if self._bookings.get(code, {}).get("chat_id") != chat_id:
                return False
            del self._bookings[code]
            return True

    def count(self, key: str, seconds: int) -> int:
        """Add one to a counter that expires, and return the new total."""
        with self._lock:
            now = time.time()
            self._usage = {k: v for k, v in self._usage.items() if v[1] > now}
            entry = self._usage.setdefault(key, [0, now + seconds])
            entry[0] += 1
            return entry[0]

    def cleanup(self) -> dict:
        with self._lock:
            old = [k for k, c in self._chats.items() if c["updated"] < time.time() - KEEP_HOURS * 3600]
            for chat_id in old:
                self._delete(chat_id)
            return {"chats_deleted": len(old)}

    def _delete(self, chat_id: str) -> None:
        del self._chats[chat_id]
        self._bookings = {code: b for code, b in self._bookings.items() if b["chat_id"] != chat_id}


class PostgresStore:
    name = "postgres"

    def __init__(self, url: str):
        self._url = url

    def _connect(self):
        import psycopg

        # A short connection for each step: serverless copies come and go, and no connection
        # is held while the AI model is thinking. Supabase's pooler has no prepared statements.
        return psycopg.connect(self._url, connect_timeout=5, prepare_threshold=None)

    def open_chat(self, chat_id: str | None) -> tuple[str, dict | None]:
        with self._connect() as db:
            if chat_id:
                row = db.execute(
                    """update zaytoona.chats
                       set busy_until = now() + make_interval(secs => %s)
                       where id = %s and busy_until < now()
                       returning state""",
                    (BUSY_SECONDS, chat_id),
                ).fetchone()
                if row:
                    return chat_id, row[0]
                if db.execute("select 1 from zaytoona.chats where id = %s", (chat_id,)).fetchone():
                    raise ChatBusy
            chat_id = uuid.uuid4().hex
            db.execute(
                """insert into zaytoona.chats (id, state, busy_until)
                   values (%s, 'null', now() + make_interval(secs => %s))""",
                (chat_id, BUSY_SECONDS),
            )
            return chat_id, None

    def close_chat(self, chat_id: str, state: dict | None) -> None:
        new_state = None if state is None else json.dumps(state, ensure_ascii=False)
        with self._connect() as db:
            db.execute(
                """update zaytoona.chats
                   set state = coalesce(%s::jsonb, state), busy_until = '-infinity', updated_at = now()
                   where id = %s""",
                (new_state, chat_id),
            )

    def free_seats(self, class_id: str) -> int:
        with self._connect() as db:
            return self._free(db, class_id)

    @staticmethod
    def _free(db, class_id: str) -> int:
        taken = db.execute(
            "select count(*) from zaytoona.bookings where class_id = %s", (class_id,)
        ).fetchone()[0]
        return max(CLASSES[class_id]["seats"] - taken, 0)

    def book(self, chat_id: str, class_id: str, first_name: str) -> str | None:
        with self._connect() as db:  # one transaction
            # Bookings for the same class wait here for each other, so the last seat goes to one person.
            db.execute("select pg_advisory_xact_lock(hashtext(%s))", (f"zaytoona:{class_id}",))
            if self._free(db, class_id) < 1:
                return None
            code = new_code()
            db.execute(
                "insert into zaytoona.bookings (code, chat_id, class_id, first_name) values (%s, %s, %s, %s)",
                (code, chat_id, class_id, first_name),
            )
            return code

    def booking_code(self, chat_id: str) -> str | None:
        with self._connect() as db:
            row = db.execute("select code from zaytoona.bookings where chat_id = %s", (chat_id,)).fetchone()
            return row[0] if row else None

    def cancel(self, chat_id: str, code: str) -> bool:
        with self._connect() as db:
            return (
                db.execute(
                    "delete from zaytoona.bookings where code = %s and chat_id = %s", (code, chat_id)
                ).rowcount == 1
            )

    def count(self, key: str, seconds: int) -> int:
        with self._connect() as db:
            return db.execute(
                """insert into zaytoona.usage as u (key, count, expires_at)
                   values (%s, 1, now() + make_interval(secs => %s))
                   on conflict (key) do update set
                     count = case when u.expires_at < now() then 1 else u.count + 1 end,
                     expires_at = case when u.expires_at < now() then excluded.expires_at else u.expires_at end
                   returning count""",
                (key, seconds),
            ).fetchone()[0]

    def cleanup(self) -> dict:
        """Delete old chats, together with their bookings, and expired counters."""
        with self._connect() as db:
            chats = db.execute(
                "delete from zaytoona.chats where updated_at < now() - make_interval(hours => %s)", (KEEP_HOURS,)
            ).rowcount
            db.execute("delete from zaytoona.usage where expires_at < now()")
            return {"chats_deleted": chats}
