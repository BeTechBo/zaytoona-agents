import pytest

from app import store as store_module
from app.store import ChatBusy


def test_chat_is_saved_and_reopened(store):
    chat_id, saved = store.open_chat(None)
    assert saved is None
    store.close_chat(chat_id, {"agent": "advisor", "history": [{"role": "user", "content": "أهلاً"}]})
    same_id, saved = store.open_chat(chat_id)
    assert same_id == chat_id
    assert saved == {"agent": "advisor", "history": [{"role": "user", "content": "أهلاً"}]}


def test_two_messages_at_once_are_refused(store):
    chat_id, _ = store.open_chat(None)
    with pytest.raises(ChatBusy):
        store.open_chat(chat_id)
    store.close_chat(chat_id, None)
    store.open_chat(chat_id)


def test_failed_reply_keeps_the_last_saved_state(store):
    chat_id, _ = store.open_chat(None)
    store.close_chat(chat_id, {"turn": 1})
    store.open_chat(chat_id)
    store.close_chat(chat_id, None)
    assert store.open_chat(chat_id)[1] == {"turn": 1}


def test_unknown_id_starts_a_new_chat(store):
    chat_id, saved = store.open_chat("guess")
    assert chat_id != "guess" and saved is None


def test_counter_adds_up_and_expires(store):
    assert [store.count("a", 60) for _ in range(3)] == [1, 2, 3]
    assert store.count("b", 60) == 1
    store.count("short", 0)
    assert store.count("short", 60) == 1


def test_cleanup_deletes_old_chats_and_frees_their_seats(store, monkeypatch):
    before = store.free_seats("PY1")
    chat_id, _ = store.open_chat(None)
    store.close_chat(chat_id, {"turn": 1})
    store.book(chat_id, "PY1", "Sara")
    assert store.cleanup() == {"chats_deleted": 0}
    monkeypatch.setattr(store_module, "KEEP_HOURS", -1)  # everything now counts as old
    assert store.cleanup() == {"chats_deleted": 1}
    assert store.free_seats("PY1") == before
