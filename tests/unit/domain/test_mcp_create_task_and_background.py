import asyncio

import pytest

from chief_of_staff.domain.services import memory
from chief_of_staff.domain.services.agents import mcp_tools
from chief_of_staff.domain.services.memory import MemoryService, wait_for_background_tasks


class FakeNotes:
    def __init__(self, events):
        self.events = events

    async def save(self, note):
        self.events.append("save_note")


class FakeUow:
    def __init__(self, events):
        self.events = events
        self.notes = FakeNotes(events)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.events.append("exit")

    async def commit(self):
        self.events.append("commit")


@pytest.fixture
def events(monkeypatch):
    log: list[str] = []
    monkeypatch.setattr(mcp_tools, "SQLAlchemyUnitOfWork", lambda _factory: FakeUow(log))
    monkeypatch.setattr(
        MemoryService, "schedule_embedding", lambda self, note_id, text: log.append("embed")
    )
    return log


async def test_create_task_schedules_embedding_once_right_after_commit(events, monkeypatch):
    async def persist_ok(uow, note, extracted):
        events.append("persist_task")
        return {"task_id": "t1"}

    monkeypatch.setattr(mcp_tools, "persist_task", persist_ok)
    tools = mcp_tools.build_mcp_tools(session_factory=object(), embeddings=object())

    result = await tools["create_task"].handler(title="Pay rent")

    assert result["task_id"] == "t1"
    assert events == ["save_note", "persist_task", "commit", "embed", "exit"]


async def test_create_task_persist_failure_means_no_commit_and_no_embedding(events, monkeypatch):
    async def persist_fails(uow, note, extracted):
        raise RuntimeError("db down")

    monkeypatch.setattr(mcp_tools, "persist_task", persist_fails)
    tools = mcp_tools.build_mcp_tools(session_factory=object(), embeddings=object())

    with pytest.raises(RuntimeError, match="db down"):
        await tools["create_task"].handler(title="Pay rent")

    assert "commit" not in events
    assert "embed" not in events


async def test_wait_for_background_tasks_returns_when_tasks_complete():
    async def quick():
        await asyncio.sleep(0)

    task = asyncio.create_task(quick())
    memory._background_tasks.add(task)
    task.add_done_callback(memory._background_tasks.discard)

    await wait_for_background_tasks(timeout=1.0)

    assert task.done()
    assert not task.cancelled()


async def test_wait_for_background_tasks_warns_and_cancels_on_timeout(monkeypatch):
    warnings: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        memory.logger, "warning", lambda event, **kw: warnings.append((event, kw))
    )

    async def forever():
        await asyncio.sleep(60)

    task = asyncio.create_task(forever())
    memory._background_tasks.add(task)
    task.add_done_callback(memory._background_tasks.discard)

    await wait_for_background_tasks(timeout=0.01)

    assert task.cancelled()
    assert warnings and warnings[0][0] == "background_tasks_unfinished"
    assert warnings[0][1]["count"] == 1
