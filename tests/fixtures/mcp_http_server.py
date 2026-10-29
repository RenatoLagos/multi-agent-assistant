"""In-process streamable-HTTP MCP server for client tests (127.0.0.1, ephemeral port)."""
from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING, Any

import uvicorn
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPASGIApp, StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.routing import Route

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class HttpFixture:
    def __init__(self) -> None:
        self.auth_headers: list[str | None] = []
        self.port = 0
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task[None] | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    async def _list(self, ctx: Any, params: Any) -> types.ListToolsResult:
        schema = {"type": "object", "properties": {"text": {"type": "string"}}}
        return types.ListToolsResult(
            tools=[types.Tool(name="echo", description="Echo", input_schema=schema)]
        )

    async def _call(self, ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        text = (params.arguments or {}).get("text", "")
        return types.CallToolResult(content=[types.TextContent(text=f"http echo: {text}")])

    async def start(self) -> None:
        mcp_server = Server("http-fixture", on_list_tools=self._list, on_call_tool=self._call)
        manager = StreamableHTTPSessionManager(app=mcp_server, json_response=True)
        mcp_app = StreamableHTTPASGIApp(manager)

        recorder = self

        class Endpoint:
            # A class instance (not a function) so Starlette treats it as a raw ASGI app.
            async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
                auth = dict(scope["headers"]).get(b"authorization")
                recorder.auth_headers.append(auth.decode() if auth else None)
                await mcp_app(scope, receive, send)

        @contextlib.asynccontextmanager
        async def lifespan(_: Any) -> AsyncIterator[None]:
            async with manager.run():
                yield

        app = Starlette(routes=[Route("/mcp", endpoint=Endpoint())], lifespan=lifespan)
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on")
        self._server = uvicorn.Server(config)
        self._task = asyncio.create_task(self._server.serve())
        while not self._server.started:
            if self._task.done():
                self._task.result()
            await asyncio.sleep(0.02)
        self.port = self._server.servers[0].sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            await asyncio.wait_for(self._task, timeout=10)
