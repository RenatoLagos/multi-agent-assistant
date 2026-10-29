"""Tiny stdio MCP server used by the MCP client tests (low-level server API)."""
from __future__ import annotations

import asyncio
import os
from typing import Any

import anyio
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "properties": {"text": {"type": "string"}},
}


def _tool(name: str, description: str) -> types.Tool:
    return types.Tool(name=name, description=description, input_schema=SCHEMA)


TOOLS = [
    _tool("echo", "Echo the text back"),
    _tool("secret", "Not allowlisted in tests"),
    _tool("slow", "Sleeps past any test timeout"),
    _tool("boom", "Always returns an MCP error result"),
    _tool("env_probe", "Reports which env vars are visible"),
    _tool("pid", "Returns the server process id"),
]


async def on_list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
    return types.ListToolsResult(tools=TOOLS)


async def on_call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
    args = params.arguments or {}
    if params.name == "echo":
        text = f"echo: {args.get('text', '')}"
    elif params.name == "slow":
        await anyio.sleep(30)
        text = "too late"
    elif params.name == "boom":
        return types.CallToolResult(
            content=[types.TextContent(text="kaboom")], is_error=True
        )
    elif params.name == "pid":
        text = str(os.getpid())
    elif params.name == "env_probe":
        text = (
            f"sentinel={'COS_TEST_SENTINEL' in os.environ} "
            f"configured={os.environ.get('FIXTURE_CONFIGURED', 'unset')}"
        )
    else:
        text = f"called {params.name}"
    return types.CallToolResult(content=[types.TextContent(text=text)])


async def main() -> None:
    server = Server("fixture", on_list_tools=on_list_tools, on_call_tool=on_call_tool)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
