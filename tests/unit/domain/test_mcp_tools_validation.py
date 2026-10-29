import pytest

from chief_of_staff.domain.services.agents.base import ToolInputError
from chief_of_staff.domain.services.agents.mcp_tools import (
    MAX_DESCRIPTION_LENGTH,
    MAX_QUERY_LENGTH,
    MAX_SEARCH_LIMIT,
    MAX_TEXT_LENGTH,
    MAX_TITLE_LENGTH,
    build_mcp_tools,
    clamp_limit,
    validate_note_input,
    validate_search_input,
    validate_task_input,
)


class ExplodingFactory:
    """Fails loudly if a handler touches the database before validating input."""

    def __call__(self, *args, **kwargs):
        raise AssertionError("database must not be touched")


def test_limit_is_clamped():
    assert clamp_limit(0) == 1
    assert clamp_limit(-5) == 1
    assert clamp_limit(1000) == MAX_SEARCH_LIMIT
    assert clamp_limit("7") == 7
    with pytest.raises(ToolInputError):
        clamp_limit("many")


def test_search_input_validation():
    assert validate_search_input("  hello ", 3) == ("hello", 3)
    with pytest.raises(ToolInputError):
        validate_search_input("   ", 3)
    with pytest.raises(ToolInputError, match="too long"):
        validate_search_input("x" * (MAX_QUERY_LENGTH + 1), 3)


def test_note_input_validation():
    text, title, category = validate_note_input("body", " T ", "idea")
    assert (text, title, category.value) == ("body", "T", "idea")
    with pytest.raises(ToolInputError):
        validate_note_input("", None, "idea")
    with pytest.raises(ToolInputError, match="Invalid category"):
        validate_note_input("body", None, "task")
    with pytest.raises(ToolInputError, match="Invalid category"):
        validate_note_input("body", None, "bogus")
    with pytest.raises(ToolInputError, match="too long"):
        validate_note_input("x" * (MAX_TEXT_LENGTH + 1), None, "idea")
    with pytest.raises(ToolInputError, match="title"):
        validate_note_input("body", "x" * (MAX_TITLE_LENGTH + 1), "idea")


def test_task_input_validation():
    extracted = validate_task_input("Buy milk", None, "2026-01-31", "high", "health")
    assert extracted == {
        "title": "Buy milk",
        "priority": "high",
        "domain": "health",
        "due_date": "2026-01-31",
    }
    with pytest.raises(ToolInputError, match="priority"):
        validate_task_input("t", None, None, "asap", "personal")
    with pytest.raises(ToolInputError, match="domain"):
        validate_task_input("t", None, None, "normal", "work")
    with pytest.raises(ToolInputError, match="due_date"):
        validate_task_input("t", None, "tomorrow", "normal", "personal")
    with pytest.raises(ToolInputError):
        validate_task_input("  ", None, None, "normal", "personal")
    with pytest.raises(ToolInputError, match="too long"):
        validate_task_input("t" * (MAX_TITLE_LENGTH + 1), None, None, "normal", "personal")
    with pytest.raises(ToolInputError, match="description"):
        validate_task_input(
            "t", "d" * (MAX_DESCRIPTION_LENGTH + 1), None, "normal", "personal"
        )


async def test_handlers_validate_before_touching_the_database():
    tools = build_mcp_tools(ExplodingFactory(), embeddings=None)
    with pytest.raises(ToolInputError):
        await tools["search_notes"].handler(query="")
    with pytest.raises(ToolInputError):
        await tools["capture_note"].handler(text="  ")
    with pytest.raises(ToolInputError):
        await tools["create_task"].handler(title="t", priority="asap")


def test_schemas_declare_max_lengths():
    tools = build_mcp_tools(None, None)
    assert tools["search_notes"].parameters["properties"]["query"]["maxLength"] == MAX_QUERY_LENGTH
    assert tools["capture_note"].parameters["properties"]["text"]["maxLength"] == MAX_TEXT_LENGTH
    assert tools["create_task"].parameters["properties"]["title"]["maxLength"] == MAX_TITLE_LENGTH
