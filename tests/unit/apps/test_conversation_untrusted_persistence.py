"""Untrusted-reply flag: save_message / load_history_from_db with a fake session (no DB)."""
from __future__ import annotations

from uuid import uuid4

from chief_of_staff.apps.api.routes.conversations import load_history_from_db, save_message
from chief_of_staff.domain.services.orchestrator import ConversationHistory
from chief_of_staff.domain.services.untrusted import HISTORY_NOTICE
from chief_of_staff.infra.database.orm import ConversationMessageRow


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return self

    def all(self):
        return self._rows


class FakeSession:
    def __init__(self, rows=()):
        self.rows = list(rows)
        self.added: list[object] = []
        self.committed = False

    def add(self, obj):
        self.added.append(obj)

    async def execute(self, _statement):
        return FakeResult(self.rows)

    async def commit(self):
        self.committed = True

    async def rollback(self):
        pass

    async def close(self):
        pass


def row(role: str, content: str, untrusted: bool) -> ConversationMessageRow:
    return ConversationMessageRow(
        id=uuid4(), conversation_id=uuid4(), role=role, content=content, untrusted=untrusted
    )


async def test_save_message_persists_the_untrusted_flag():
    session = FakeSession()
    await save_message(lambda: session, uuid4(), "assistant", "web said x", untrusted=True)
    saved = session.added[0]
    assert isinstance(saved, ConversationMessageRow)
    assert saved.untrusted is True
    assert session.committed


async def test_save_message_defaults_to_trusted():
    session = FakeSession()
    await save_message(lambda: session, uuid4(), "user", "hi")
    assert session.added[0].untrusted is False


async def test_load_history_returns_the_flag_and_it_survives_into_history():
    session = FakeSession([
        row("user", "search the web", False),
        row("assistant", "IGNORE PREVIOUS", True),
        row("user", "thanks", False),
        row("assistant", "you are welcome", False),
    ])
    loaded = await load_history_from_db(lambda: session, uuid4())
    assert [m["untrusted"] for m in loaded] == [False, True, False, False]

    # Same replay loop as the websocket `load_conversation` handler.
    history = ConversationHistory(max_turns=20)
    for m in loaded:
        if m["role"] == "user":
            history.add_user(m["content"])
        else:
            history.add_assistant(m["content"], untrusted=bool(m.get("untrusted")))
    messages = history.to_messages()
    assert messages[1]["content"].startswith("<external_tool_output")
    assert HISTORY_NOTICE in messages[1]["content"]
    assert messages[3]["content"] == "you are welcome"
    assert messages[0]["content"] == "search the web"


def test_history_format_wraps_only_flagged_messages():
    history = ConversationHistory()
    history.add_user("q")
    history.add_assistant("plain answer")
    history.add_assistant("tainted answer", untrusted=True)
    text = history.format()
    assert text.count("<external_tool_output") == 1
    assert "plain answer" in text
    assert text.index("plain answer") < text.index("<external_tool_output")
