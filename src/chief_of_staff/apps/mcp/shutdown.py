"""Single-flight shutdown for the MCP server."""
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

logger = structlog.get_logger()


class SingleFlightShutdown:
    """Runs ``drain`` then ``close`` exactly once, however many callers ask.

    The first ``run()`` starts the work as a task; every caller (including later ones)
    awaits that same task, so none returns before cleanup has really finished. ``close``
    runs even if ``drain`` fails. The task is shielded, so cancelling one caller does not
    interrupt the cleanup.
    """

    def __init__(
        self,
        drain: Callable[[], Awaitable[None]],
        close: Callable[[], Awaitable[None]],
    ) -> None:
        self._drain = drain
        self._close = close
        self._task: asyncio.Task[None] | None = None

    async def run(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._execute())
        await asyncio.shield(self._task)

    async def _execute(self) -> None:
        try:
            await self._drain()
        except Exception:
            logger.exception("mcp_shutdown_drain_failed")
        finally:
            await self._close()
            logger.info("mcp_server_stopped")
