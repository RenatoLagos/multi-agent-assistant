from __future__ import annotations

import asyncio

import structlog

from chief_of_staff.domain.models.base import EntityId
from chief_of_staff.domain.models.intent import Category, Intent
from chief_of_staff.domain.models.note import Note, NoteType
from chief_of_staff.domain.ports.embeddings import EmbeddingPort
from chief_of_staff.domain.ports.memory import MemoryMatch
from chief_of_staff.domain.ports.unit_of_work import UnitOfWork

logger = structlog.get_logger()

# Strong references so fire-and-forget tasks aren't garbage collected; also lets
# short-lived processes (MCP) wait for them before exiting.
_background_tasks: set[asyncio.Task[None]] = set()


async def wait_for_background_tasks(timeout: float = 10.0) -> None:
    """Wait (up to ``timeout`` seconds) for in-flight background embedding tasks."""
    if not _background_tasks:
        return
    _, pending = await asyncio.wait(set(_background_tasks), timeout=timeout)
    if pending:
        logger.warning("background_tasks_unfinished", count=len(pending), timeout=timeout)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

# Map intent categories to note types
_CATEGORY_TO_NOTE_TYPE: dict[Category, NoteType] = {
    Category.TASK: NoteType.TASK,
    Category.IDEA: NoteType.IDEA,
    Category.PROJECT: NoteType.PROJECT,
    Category.EXPENSE: NoteType.EXPENSE,
    Category.WORKOUT: NoteType.WORKOUT,
    Category.JOURNAL: NoteType.JOURNAL,
    Category.REMINDER: NoteType.REMINDER,
    Category.REFERENCE: NoteType.REFERENCE,
    Category.UNCATEGORIZED: NoteType.UNCATEGORIZED,
}


class MemoryService:
    def __init__(self, uow: UnitOfWork, embeddings: EmbeddingPort) -> None:
        self._uow = uow
        self._embeddings = embeddings

    async def store(
        self,
        *,
        text: str,
        intent: Intent,
        source_message_id: EntityId | None = None,
    ) -> Note:
        """Create a note from user input, generate embedding, store both."""
        note_type = _CATEGORY_TO_NOTE_TYPE.get(intent.category, NoteType.UNCATEGORIZED)

        # Prefer classifier-extracted title/description when available
        extracted = intent.extracted or {}
        title = (extracted.get("title") or "").strip()
        body = (extracted.get("description") or "").strip()

        if not title:
            lines = text.strip().split("\n")
            title = lines[0][:500]
        if not body:
            body = text

        note = Note(
            title=title,
            body=body,
            note_type=note_type,
            source_message_id=source_message_id,
        )

        async with self._uow:
            await self._uow.notes.save(note)
            await self._uow.commit()

        # Generate embedding in background — don't block the response
        self.schedule_embedding(note.id, text)

        logger.info(
            "note_stored",
            note_id=str(note.id),
            note_type=note_type,
            title=title[:80],
        )
        return note

    def schedule_embedding(self, note_id: EntityId, text: str) -> None:
        """Embed and store a note's vector in the background (fire-and-forget)."""
        task = asyncio.create_task(self._embed_note(note_id, text))
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)

    async def _embed_note(self, note_id: EntityId, text: str) -> None:
        """Background task: generate and store embedding for a note."""
        try:
            embedding = await self._embeddings.embed(text)
            # Need a fresh UoW since the original is closed
            from chief_of_staff.infra.database.repositories.unit_of_work import SQLAlchemyUnitOfWork
            uow = SQLAlchemyUnitOfWork(self._uow._session_factory)
            async with uow:
                await uow.memory.store_embedding(
                    object_type="note",
                    object_id=note_id,
                    embedding=embedding,
                    model="text-embedding-3-small",
                )
                await uow.commit()
        except Exception:
            logger.exception("background_embedding_failed", note_id=str(note_id))

    async def search(
        self, query: str, limit: int = 5, *, raise_on_error: bool = False
    ) -> list[MemoryMatch]:
        """Semantic search across stored notes.

        By default an embedding failure is logged and yields no results. With
        ``raise_on_error=True`` the failure is propagated to the caller.
        """
        try:
            query_embedding = await self._embeddings.embed(query)
        except Exception:
            logger.exception("query_embedding_failed")
            if raise_on_error:
                raise
            return []

        async with self._uow:
            matches = await self._uow.memory.search(query_embedding, limit=limit)

        logger.info(
            "memory_search",
            query=query[:80],
            results=len(matches),
            top_similarity=round(matches[0].similarity, 3) if matches else 0,
        )
        return matches
