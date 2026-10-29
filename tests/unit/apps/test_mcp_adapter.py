import json

import pytest
from mcp import Client, MCPError

from chief_of_staff.apps.mcp.adapter import build_mcp_server, to_mcp_tool
from chief_of_staff.domain.services.agents.base import Tool, ToolInputError

SCHEMA = {
    "type": "object",
    "properties": {"n": {"type": "integer"}},
    "required": ["n"],
}


def make_tools() -> dict[str, Tool]:
    async def double(n: int) -> dict:
        return {"result": n * 2}

    async def greet(name: str = "world") -> str:
        return f"hello {name}"

    async def boom() -> None:
        raise RuntimeError("kaput")

    async def invalid() -> None:
        raise ToolInputError("priority must be low or high")

    return {
        "invalid": Tool("invalid", "Bad input", {"type": "object", "properties": {}}, invalid),
        "double": Tool("double", "Double a number", SCHEMA, double),
        "greet": Tool(
            "greet", "Greet", {"type": "object", "properties": {"name": {"type": "string"}}}, greet
        ),
        "boom": Tool("boom", "Always fails", {"type": "object", "properties": {}}, boom),
    }


def test_schema_mapping_is_one_to_one():
    mcp_tool = to_mcp_tool(make_tools()["double"])
    assert mcp_tool.name == "double"
    assert mcp_tool.description == "Double a number"
    assert mcp_tool.input_schema == SCHEMA


async def test_list_tools_round_trip():
    async with Client(build_mcp_server(make_tools())) as client:
        result = await client.list_tools()
    assert sorted(t.name for t in result.tools) == ["boom", "double", "greet", "invalid"]
    double = next(t for t in result.tools if t.name == "double")
    assert double.input_schema == SCHEMA


async def test_call_tool_serializes_non_string_results_as_json():
    async with Client(build_mcp_server(make_tools())) as client:
        result = await client.call_tool("double", {"n": 21})
    assert not result.is_error
    assert json.loads(result.content[0].text) == {"result": 42}


async def test_call_tool_returns_strings_verbatim():
    async with Client(build_mcp_server(make_tools())) as client:
        result = await client.call_tool("greet", {"name": "Ana"})
    assert result.content[0].text == "hello Ana"


async def test_unknown_tool_is_an_mcp_error():
    async with Client(build_mcp_server(make_tools())) as client:
        with pytest.raises(MCPError, match="Unknown tool: nope"):
            await client.call_tool("nope", {})


async def test_handler_exception_becomes_error_result():
    async with Client(build_mcp_server(make_tools())) as client:
        result = await client.call_tool("boom", {})
    assert result.is_error
    # Unexpected exceptions must not leak internals to the client.
    assert "kaput" not in result.content[0].text


async def test_tool_input_error_message_is_passed_through():
    async with Client(build_mcp_server(make_tools())) as client:
        result = await client.call_tool("invalid", {})
    assert result.is_error
    assert result.content[0].text == "priority must be low or high"


async def test_bad_arguments_become_error_result():
    async with Client(build_mcp_server(make_tools())) as client:
        result = await client.call_tool("greet", {"unexpected": 1})
    assert result.is_error


async def test_missing_required_argument_is_invalid_arguments():
    async with Client(build_mcp_server(make_tools())) as client:
        result = await client.call_tool("double", {})
    assert result.is_error
    assert result.content[0].text == "Invalid arguments for this tool"


async def test_type_error_inside_handler_is_a_generic_failure():
    async def buggy(n: int) -> int:
        return n + "x"  # TypeError raised inside the handler, not a binding problem

    tools = {"buggy": Tool("buggy", "Buggy", SCHEMA, buggy)}
    async with Client(build_mcp_server(tools)) as client:
        result = await client.call_tool("buggy", {"n": 1})
    assert result.is_error
    assert result.content[0].text == "Tool execution failed; see server logs"
