from datetime import UTC, datetime, timedelta

from chief_of_staff.domain.models.note import Note, NoteType
from chief_of_staff.domain.services.specialist import persist_task


class FakeSession:
    def __init__(self):
        self.rows = []

    def add(self, row):
        self.rows.append(row)

    async def flush(self):
        pass


class FakeUow:
    def __init__(self):
        self._session = FakeSession()


async def due_at_for(due_date: str) -> datetime | None:
    uow = FakeUow()
    note = Note(title="t", body="b", note_type=NoteType.TASK)
    await persist_task(uow, note, {"title": "t", "due_date": due_date})
    return uow._session.rows[0].due_at


async def test_aware_due_date_is_converted_to_utc():
    due = await due_at_for("2026-03-01T10:00:00-03:00")
    assert due == datetime(2026, 3, 1, 13, 0, tzinfo=UTC)
    assert due.utcoffset() == timedelta(0)


async def test_naive_due_date_is_assumed_utc():
    due = await due_at_for("2026-03-01T10:00:00")
    assert due == datetime(2026, 3, 1, 10, 0, tzinfo=UTC)


async def test_invalid_due_date_is_ignored():
    assert await due_at_for("not-a-date") is None
