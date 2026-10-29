"""Adapter exposing domain ``Tool`` objects as an MCP server (low-level API)."""
from __future__ import annotations

import inspect
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import structlog
from mcp import MCPError, types
from mcp.server.lowlevel import Server

from chief_of_staff.domain.services.agents.base import ToolInputError

if TYPE_CHECKING:
    from mcp.server.lowlevel.server import ServerRequestContext

    from chief_of_staff.domain.services.agents.base import Tool

logger = structlog.get_logger()

INVALID_PARAMS = -32602


def to_mcp_tool(tool: Tool) -> types.Tool:
    """Map a domain Tool to an MCP tool definition (JSON Schema is passed through 1:1)."""
    return types.Tool(
        name=tool.name,
        description=tool.description,
        input_schema=tool.parameters,
    )


def _render(result: Any) -> str:
    if isinstance(result, str):
        return result
    return json.dumps(result, default=str, ensure_ascii=False, indent=2)


def _error(message: str) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(text=message)],
        is_error=True,
    )


def build_mcp_server(
    tools: Mapping[str, Tool] | list[Tool],
    *,
    name: str = "chief-of-staff",
    version: str = "0.1.0",
) -> Server:
    """Build a low-level MCP server whose tools dispatch to the given domain tools."""
    registry: dict[str, Tool] = (
        dict(tools) if isinstance(tools, Mapping) else {t.name: t for t in tools}
    )
    # Key by the tool's own name so a mismatched dict key can't desync list and call.
    registry = {t.name: t for t in registry.values()}

    async def on_list_tools(
        ctx: ServerRequestContext[Any], params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[to_mcp_tool(t) for t in registry.values()])

    async def on_call_tool(
        ctx: ServerRequestContext[Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        tool = registry.get(params.name)
        if tool is None:
            raise MCPError(INVALID_PARAMS, f"Unknown tool: {params.name}")
        arguments = params.arguments or {}
        try:
            # Bind first so only a client-side mismatch (wrong/missing names) is reported
            # as invalid arguments; a TypeError raised inside the handler is a server bug.
            inspect.signature(tool.handler).bind(**arguments)
        except TypeError as exc:
            logger.warning("mcp_tool_bad_arguments", tool=params.name, error=str(exc))
            return _error("Invalid arguments for this tool")
        try:
            result = await tool.handler(**arguments)
        except ToolInputError as exc:
            return _error(str(exc))
        except Exception:
            logger.exception("mcp_tool_failed", tool=params.name)
            return _error("Tool execution failed; see server logs")
        return types.CallToolResult(content=[types.TextContent(text=_render(result))])

    return Server(
        name,
        version=version,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )
