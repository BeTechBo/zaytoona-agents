"""These tests use a scripted model, so they are free, fast and give the same result every time."""
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from app.agents import MAX_HISTORY, Orchestrator, Session, _trim
from app.tools import Center, ToolError


def call(name, call_id="c1", **args):
    return {
        "role": "assistant",
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        ],
    }


def say(text):
    return {"role": "assistant", "content": text}


class ScriptedLLM:
    def __init__(self, *messages):
        self.messages = list(messages)
        self.seen = []

    def complete(self, messages, tools):
        self.seen.append({"system": messages[0]["content"], "tools": [t["function"]["name"] for t in tools]})
        return self.messages.pop(0)


def test_handoff_changes_agent_prompt_and_tools():
    llm = ScriptedLLM(
        call("transfer_to_advisor", reason="price question"),
        call("search_knowledge", query="python price"),
        say("It costs 2,800 EGP."),
    )
    session = Session()
    result = Orchestrator(llm).reply(session, "How much is Python?")

    assert result["agent"] == session.agent == "advisor"
    assert [s["tool"] for s in result["trace"]] == ["transfer_to_advisor", "search_knowledge"]
    assert "search_knowledge" not in llm.seen[0]["tools"]
    assert "search_knowledge" in llm.seen[1]["tools"]
    assert "course advisor" in llm.seen[1]["system"]


def test_agent_cannot_use_another_agents_tool():
    llm = ScriptedLLM(call("prepare_trial", class_id="PY1", first_name="Sara"), say("Sorry"))
    session = Session()
    result = Orchestrator(llm).reply(session, "Book me now")

    assert result["trace"][0]["ok"] is False
    assert session.pending is None


def test_booking_needs_a_new_customer_message(store):
    """Even if the model tries to book right away, the code refuses until the customer replies."""
    llm = ScriptedLLM(
        call("prepare_trial", class_id="PY1", first_name="Sara"),
        call("confirm_trial"),
        say("Python on Saturday at 12:00, Garden branch. Shall I book it?"),
        call("confirm_trial"),
        say("Booked!"),
    )
    chat_id, _ = store.open_chat(None)
    bot, session = Orchestrator(llm, Center(store)), Session(chat_id=chat_id, agent="registration")
    before = store.free_seats("PY1")

    first = bot.reply(session, "Book Python for Sara")
    assert [s["ok"] for s in first["trace"]] == [True, False]
    assert store.free_seats("PY1") == before and store.booking_code(chat_id) is None

    second = bot.reply(session, "Yes please")
    assert second["trace"][0]["ok"] is True
    assert store.free_seats("PY1") == before - 1 and store.booking_code(chat_id)


def ready_to_confirm(store, class_id):
    """A chat in which the customer has seen the details and replied."""
    session = Session(chat_id=store.open_chat(None)[0], turn=1)
    Center(store).prepare_trial(session, class_id, "Sara")
    session.turn = 2
    return session


def test_last_seat_goes_to_one_person(store):
    """Twenty customers confirm the only seat at the same moment. Ten rounds, because races are a matter of luck."""
    center, start = Center(store), Barrier(20)

    def confirm(session):
        start.wait()
        try:
            return session, center.confirm_trial(session)["code"]
        except ToolError:
            return session, None

    with ThreadPoolExecutor(20) as pool:
        for _ in range(10):
            sessions = [ready_to_confirm(store, "PY2") for _ in range(20)]
            winners = [(s, code) for s, code in pool.map(confirm, sessions) if code]
            assert len(winners) == 1 and store.free_seats("PY2") == 0
            center.cancel_trial(*winners[0])


def test_full_class_and_unknown_class_are_refused(store):
    with pytest.raises(ToolError, match="full"):
        Center(store).prepare_trial(Session(), "GE2", "Sara")
    with pytest.raises(ToolError, match="does not exist"):
        Center(store).prepare_trial(Session(), "XX9", "Sara")


def test_only_one_trial_each(store):
    session = ready_to_confirm(store, "PY1")
    Center(store).confirm_trial(session)
    Center(store).prepare_trial(session, "KC1", "Sara")
    session.turn = 3
    with pytest.raises(ToolError, match="one free trial"):
        Center(store).confirm_trial(session)


def test_cancel_returns_the_seat_but_only_for_the_owner(store):
    before = store.free_seats("PY1")
    session, stranger = ready_to_confirm(store, "PY1"), Session(chat_id=store.open_chat(None)[0])
    code = Center(store).confirm_trial(session)["code"]
    with pytest.raises(ToolError):
        Center(store).cancel_trial(stranger, code)
    Center(store).cancel_trial(session, code)
    assert store.free_seats("PY1") == before and store.booking_code(session.chat_id) is None


def test_bad_arguments_are_reported_to_the_model():
    broken = call("find_classes")
    broken["tool_calls"][0]["function"]["arguments"] = "{not json"
    result = Orchestrator(ScriptedLLM(broken, say("Which course?"))).reply(Session(agent="registration"), "Times?")
    assert result["trace"][0]["ok"] is False and result["reply"] == "Which course?"


def test_endless_tool_calls_stop():
    llm = ScriptedLLM(*[call("find_classes", course="ielts") for _ in range(20)])
    result = Orchestrator(llm).reply(Session(agent="registration"), "Times?")
    assert "rephrase" in result["reply"]


def test_trimmed_history_starts_with_a_customer_message():
    history = []
    for i in range(30):
        history += [{"role": "user", "content": str(i)}, call("find_classes"), {"role": "tool"}, say("ok")]
    short = _trim(history)
    assert len(short) <= MAX_HISTORY and short[0]["role"] == "user"


@pytest.mark.parametrize(
    ("messages", "language"),
    [
        (["When are the IELTS classes?"], "English"),
        (["مواعيد الأيلتس إيه؟"], "Arabic"),
        (["عايز أحجز IELTS online"], "Arabic"),
        (["عايز أحجز حصة", "Ali"], "Arabic"),  # a bare name does not switch the language
        (["Book me a class", "Ali"], "English"),
        (["عايز أحجز حصة", "Actually, can we speak English?"], "English"),
    ],
)
def test_reply_language_is_decided_in_code(messages, language):
    llm = ScriptedLLM(*[say("ok") for _ in messages])
    session = Session()
    for text in messages:
        Orchestrator(llm).reply(session, text)
    assert f"The customer is writing in {language}." in llm.seen[-1]["system"]


def test_names_for_the_page_are_not_sent_to_the_model():
    llm = ScriptedLLM(call("transfer_to_registration"), call("find_classes", course="ielts"), say("Two classes."))
    session = Session()
    Orchestrator(llm).reply(session, "When are the IELTS classes?")
    assert "name_ar" not in json.dumps(session.history)
