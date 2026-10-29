"""MCP server entrypoint (stdio). Run with ``cos-mcp``.

stdout is the JSON-RPC channel, so everything else (structlog, stdlib logging) must go to
stderr. Logging is configured before any service is built.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import sys

import structlog
from mcp.server.stdio import stdio_server

from chief_of_staff.apps.container import build_container
from chief_of_staff.apps.mcp.adapter import build_mcp_server
from chief_of_staff.apps.mcp.shutdown import SingleFlightShutdown
from chief_of_staff.domain.services.agents.mcp_tools import build_mcp_tools
from chief_of_staff.domain.services.agents.tools import build_tools
from chief_of_staff.domain.services.memory import wait_for_background_tasks
from chief_of_staff.settings import Settings

logger = structlog.get_logger()

_PENDING_TASKS_GRACE_SECONDS = 10.0


def configure_logging(level: str = "INFO", log_format: str = "console") -> None:
    """Send all logs to stderr; never touch stdout."""
    levelno = logging.getLevelNamesMapping().get(level.upper(), logging.INFO)
    logging.basicConfig(stream=sys.stderr, level=levelno, force=True)
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(levelno),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(colors=False)
            if log_format == "console"
            else structlog.processors.JSONRenderer(),
        ],
        cache_logger_on_first_use=False,
    )


async def run() -> None:
    settings = Settings()
    configure_logging(settings.log_level, settings.log_format)
    # SQLAlchemy echo attaches a stdout handler, which would corrupt the JSON-RPC stream.
    settings = settings.model_copy(update={"database_echo": False})

    container = await build_container(settings, with_audio=False)

    async def drain() -> None:
        await wait_for_background_tasks(_PENDING_TASKS_GRACE_SECONDS)

    shutdown = SingleFlightShutdown(drain, container.aclose)
    cleanup = shutdown.run
    # Strong references: the loop only keeps weak ones to tasks.
    terminate_tasks: set[asyncio.Task[None]] = set()

    async def terminate() -> None:
        # The stdio reader blocks in a worker thread, so cancelling the main task cannot
        # interrupt it. Clean up explicitly and exit the process.
        logger.info("mcp_server_sigterm")
        try:
            await cleanup()
        finally:
            sys.stderr.flush()
            os._exit(0)

    def on_sigterm() -> None:
        task = asyncio.get_running_loop().create_task(terminate())
        terminate_tasks.add(task)
        task.add_done_callback(terminate_tasks.discard)

    with contextlib.suppress(NotImplementedError, RuntimeError):
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, on_sigterm)

    try:
        tools = build_tools(container.session_factory, container.finance_insights)
        tools.update(build_mcp_tools(container.session_factory, container.embeddings))
        server = build_mcp_server(tools)
        logger.info("mcp_server_starting", tools=sorted(tools))
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())
    finally:
        await cleanup()


def main() -> None:
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run())


if __name__ == "__main__":
    main()
