"""Tools exposed through the MCP server on top of the read-only agent tools.

Unlike ``tools.build_tools`` (read-only, used by the in-app agents), these cover semantic
search and two narrow write operations. They reuse ``MemoryService`` and ``SpecialistService``
so the persistence rules stay in one place. There are intentionally no update/delete tools.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from typing import TYPE_CHECKING, Any

import structlog

from chief_of_staff.domain.models.intent import Action, Category, Intent
from chief_of_staff.domain.models.note import Note, NoteType
from chief_of_staff.domain.services.agents.base import Tool, ToolInputError
from chief_of_staff.domain.services.memory import MemoryService
from chief_of_staff.domain.services.specialist import TASK_DOMAINS, persist_task
from chief_of_staff.infra.database.repositories.unit_of_work import SQLAlchemyUnitOfWork

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import async_sessionmaker

    from chief_of_staff.domain.ports.embeddings import EmbeddingPort

logger = structlog.get_logger()

TASK_PRIORITIES = ("urgent", "high", "normal", "low")
NOTE_CATEGORIES = (
    Category.IDEA,
    Category.JOURNAL,
    Category.REFERENCE,
    Category.UNCATEGORIZED,
)
MAX_SEARCH_LIMIT = 20
MAX_QUERY_LENGTH = 1000
MAX_TEXT_LENGTH = 20_000
MAX_TITLE_LENGTH = 500  # notes.title / tasks.title are String(500)
MAX_DESCRIPTION_LENGTH = 5_000


def clamp_limit(limit: Any) -> int:
    try:
        return max(1, min(int(limit), MAX_SEARCH_LIMIT))
    except (TypeError, ValueError) as exc:
        raise ToolInputError("limit must be an integer") from exc


def _require_text(value: Any, field: str, max_length: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ToolInputError(f"{field} must be a non-empty string")
    if len(value) > max_length:
        raise ToolInputError(f"{field} is too long ({len(value)} > {max_length} characters)")
    return value


def _optional_text(value: Any, field: str, max_length: int) -> str | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _require_text(value, field, max_length).strip()


def validate_search_input(query: Any, limit: Any) -> tuple[str, int]:
    return _require_text(query, "query", MAX_QUERY_LENGTH).strip(), clamp_limit(limit)


def validate_note_input(text: Any, title: Any, category: Any) -> tuple[str, str | None, Category]:
    text = _require_text(text, "text", MAX_TEXT_LENGTH)
    title = _optional_text(title, "title", MAX_TITLE_LENGTH)
    try:
        note_category = Category(category)
    except ValueError:
        note_category = None
    if note_category not in NOTE_CATEGORIES:
        allowed = ", ".join(c.value for c in NOTE_CATEGORIES)
        raise ToolInputError(f"Invalid category {category!r}. Allowed: {allowed}")
    return text, title, note_category


def validate_task_input(
    title: Any, description: Any, due_date: Any, priority: Any, domain: Any
) -> dict[str, Any]:
    """Validate create_task arguments; returns the ``extracted`` payload for the task handler."""
    title = _require_text(title, "title", MAX_TITLE_LENGTH).strip()
    description = _optional_text(description, "description", MAX_DESCRIPTION_LENGTH)
    if priority not in TASK_PRIORITIES:
        raise ToolInputError(
            f"Invalid priority {priority!r}. Allowed: {', '.join(TASK_PRIORITIES)}"
        )
    if domain not in TASK_DOMAINS:
        raise ToolInputError(f"Invalid domain {domain!r}. Allowed: {', '.join(TASK_DOMAINS)}")
    extracted: dict[str, Any] = {"title": title, "priority": priority, "domain": domain}
    if description:
        extracted["description"] = description
    if due_date:
        try:
            datetime.fromisoformat(due_date)
        except (TypeError, ValueError) as exc:
            raise ToolInputError(
                f"Invalid due_date {due_date!r}. Use ISO format, e.g. 2026-01-31"
            ) from exc
        extracted["due_date"] = due_date
    return extracted


def build_mcp_tools(
    session_factory: async_sessionmaker, embeddings: EmbeddingPort
) -> dict[str, Tool]:
    """Build search/capture/create tools bound to a session factory and embeddings port."""

    def memory_service() -> MemoryService:
        return MemoryService(uow=SQLAlchemyUnitOfWork(session_factory), embeddings=embeddings)

    async def search_notes(query: str, limit: int = 5) -> list[dict[str, Any]]:
        query, limit = validate_search_input(query, limit)
        # Embedding failures must surface as errors, not look like "no results".
        matches = await memory_service().search(query, limit=limit, raise_on_error=True)
        return [
            {**asdict(m), "note_id": str(m.note_id), "similarity": round(m.similarity, 4)}
            for m in matches
        ]

    async def capture_note(
        text: str, title: str | None = None, category: str = Category.UNCATEGORIZED
    ) -> dict[str, Any]:
        text, title, note_category = validate_note_input(text, title, category)
        intent = Intent(
            action=Action.STORE,
            category=note_category,
            confidence=1.0,
            reasoning="Captured via MCP",
            extracted={"title": title} if title else {},
        )
        note = await memory_service().store(text=text, intent=intent)
        return {
            "note_id": str(note.id),
            "title": note.title,
            "note_type": note.note_type.value,
            "embedding": "queued",
        }

    async def create_task(
        title: str,
        description: str | None = None,
        due_date: str | None = None,
        priority: str = "normal",
        domain: str = "personal",
    ) -> dict[str, Any]:
        extracted = validate_task_input(title, description, due_date, priority, domain)
        body = extracted.get("description") or extracted["title"]
        note = Note(title=extracted["title"], body=body, note_type=NoteType.TASK)

        # Note and task share one unit of work: either both are stored or neither.
        uow = SQLAlchemyUnitOfWork(session_factory)
        async with uow:
            await uow.notes.save(note)
            result = await persist_task(uow, note, extracted)
            await uow.commit()
            # Scheduled right after a successful commit (never before, never skipped).
            memory_service().schedule_embedding(note.id, f"{extracted['title']}\n{body}")

        return {**result, "note_id": str(note.id), "title": extracted["title"], "domain": domain}

    return {
        "search_notes": Tool(
            name="search_notes",
            description="Semantic search over the user's stored notes. Returns the closest "
            "matches with similarity scores.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to look for",
                        "maxLength": MAX_QUERY_LENGTH,
                    },
                    "limit": {
                        "type": "integer",
                        "description": f"Max results (1-{MAX_SEARCH_LIMIT})",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
            handler=search_notes,
        ),
        "capture_note": Tool(
            name="capture_note",
            description="Store a new note in the user's memory. The note is embedded in the "
            "background so it becomes searchable shortly after.",
            parameters={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Note content",
                        "maxLength": MAX_TEXT_LENGTH,
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional title; defaults to the first line of text",
                        "maxLength": MAX_TITLE_LENGTH,
                    },
                    "category": {
                        "type": "string",
                        "enum": [c.value for c in NOTE_CATEGORIES],
                        "default": Category.UNCATEGORIZED.value,
                    },
                },
                "required": ["text"],
            },
            handler=capture_note,
        ),
        "create_task": Tool(
            name="create_task",
            description="Create a pending task (also stored as a note).",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "maxLength": MAX_TITLE_LENGTH},
                    "description": {"type": "string", "maxLength": MAX_DESCRIPTION_LENGTH},
                    "due_date": {"type": "string", "description": "ISO date, e.g. 2026-01-31"},
                    "priority": {
                        "type": "string",
                        "enum": list(TASK_PRIORITIES),
                        "default": "normal",
                    },
                    "domain": {
                        "type": "string",
                        "enum": list(TASK_DOMAINS),
                        "default": "personal",
                    },
                },
                "required": ["title"],
            },
            handler=create_task,
        ),
    }

