"""The actions agents can take. Rules that must never be broken live here, in code, not in prompts."""
from functools import cache

from .retrieval import KnowledgeBase
from .store import CLASSES, MemoryStore

COURSES = ["general-english", "ielts", "python-teens", "kids-coding", "excel"]


class ToolError(Exception):
    """A problem the agent should explain to the customer. The page shows its own text for each code."""

    def __init__(self, message: str, code: str = "invalid"):
        super().__init__(message)
        self.code = code


@cache
def knowledge_base() -> KnowledgeBase:
    return KnowledgeBase()


class Center:
    """The made-up learning center: its knowledge base, timetable and trial bookings."""

    def __init__(self, store=None):
        self.store = store or MemoryStore()

    # Every tool receives the session first, then the arguments chosen by the model.

    def search_knowledge(self, session, query: str) -> dict:
        hits = knowledge_base().search(query)
        if not hits:
            return {"results": [], "note": "Nothing found. Say you don't know and offer a human."}
        return {"results": [{"title": h["title_en"], "title_ar": h["title_ar"], "text_en": h["text_en"], "text_ar": h["text_ar"]} for h in hits]}

    def find_classes(self, session, course: str) -> dict:
        if course not in COURSES:
            raise ToolError(f"Unknown course. Choose one of: {', '.join(COURSES)}")
        return {
            "classes": [
                {**c, "seats": self.store.free_seats(c["class_id"])} for c in CLASSES.values() if c["course"] == course
            ]
        }

    def prepare_trial(self, session, class_id: str, first_name: str) -> dict:
        """Hold the details, but book nothing until the customer says yes."""
        first_name = first_name.strip()
        if not first_name or len(first_name) > 40:
            raise ToolError("A first name of up to 40 characters is needed.")
        chosen = CLASSES.get(class_id)
        if not chosen:
            raise ToolError("That class does not exist. Use find_classes first.")
        if self.store.free_seats(class_id) < 1:
            raise ToolError("That class is full. Offer another one.", "full")
        details = {k: chosen[k] for k in ("class_id", "name", "name_ar", "branch", "day", "time")}
        session.pending = {"turn": session.turn, "first_name": first_name, **details}
        return {"status": "needs_confirmation", "details": session.pending}

    def confirm_trial(self, session) -> dict:
        pending = session.pending
        if not pending:
            raise ToolError("Nothing is waiting for confirmation. Use prepare_trial first.", "nothing_prepared")
        if session.turn <= pending["turn"]:
            raise ToolError(
                "The customer has not replied yet. Show the details and ask them to confirm.", "not_confirmed"
            )
        if self.store.booking_code(session.chat_id):
            raise ToolError("This customer already has a trial. Only one free trial is allowed.", "one_trial")
        code = self.store.book(session.chat_id, pending["class_id"], pending["first_name"])
        session.pending = None
        if code is None:
            raise ToolError("The last seat was just taken. Offer another class.", "full")
        return {"status": "booked", "code": code, "details": pending}

    def cancel_trial(self, session, code: str) -> dict:
        code = code.strip().upper()
        if not self.store.cancel(session.chat_id, code):
            raise ToolError("No booking with that code was made in this chat.", "wrong_code")
        return {"status": "cancelled", "code": code}

    def ask_human(self, session, reason: str) -> dict:
        """A real center would create a support ticket here. The demo only shows the message."""
        return {"status": "noted", "message": "Demo only: a real system would now alert a staff member."}


def _schema(name: str, description: str, **properties) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(properties)},
        },
    }


SCHEMAS = {
    "search_knowledge": _schema(
        "search_knowledge",
        "Search the center's information. Topics: opening hours, branches and address, each course and its price, "
        "placement test, free trial, payment and installments, discounts, refunds, missed classes, certificates, "
        "online classes.",
        query={
            "type": "string",
            "description": "The topic in a few words, not the customer's sentence. "
            "For 'when do you close?' search 'opening hours'.",
        },
    ),
    "find_classes": _schema(
        "find_classes",
        "List the timetable and free seats for one course.",
        course={"type": "string", "enum": COURSES},
    ),
    "prepare_trial": _schema(
        "prepare_trial",
        "Prepare a free trial class. This does not book it. Afterwards, show the details and ask for a yes.",
        class_id={"type": "string", "description": "From find_classes, for example PY1"},
        first_name={"type": "string"},
    ),
    "confirm_trial": _schema(
        "confirm_trial", "Book the prepared trial. Use only after the customer has clearly said yes."
    ),
    "cancel_trial": _schema(
        "cancel_trial", "Cancel a trial booked in this chat.", code={"type": "string"}
    ),
    "ask_human": _schema(
        "ask_human",
        "Use for complaints, special requests, or questions the information does not answer.",
        reason={"type": "string"},
    ),
    "transfer_to_advisor": _schema(
        "transfer_to_advisor",
        "Hand the customer to the course advisor, who answers questions.",
        reason={"type": "string"},
    ),
    "transfer_to_registration": _schema(
        "transfer_to_registration",
        "Hand the customer to registration, who handles timetables, seats and trial bookings.",
        reason={"type": "string"},
    ),
}
