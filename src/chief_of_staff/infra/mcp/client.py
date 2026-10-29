"""MCP client manager: connects to external MCP servers and exposes their tools as domain Tools.

Lifecycle (anyio gotcha): ``stdio_client``, ``streamable_http_client`` and ``ClientSession`` use
anyio task groups / cancel scopes, which MUST be entered and exited in the same task. So each
server gets its own long-lived runner task that enters every context, reports readiness and
then parks on a shutdown event. ``aclose()`` only sets that event and awaits the tasks; it never
exits a context itself.

There is no auto-reconnect: if a server dies after startup its tools keep returning a short
error string until the app restarts.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import unicodedata
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import structlog
from mcp import ClientSession, MCPError, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

from chief_of_staff.domain.services.agents.base import Tool, ToolTrust
from chief_of_staff.domain.services.untrusted import WRAP_TAG, neutralize
from chief_of_staff.infra.mcp.config import (
    HttpServerConfig,
    StdioServerConfig,
    isolation_violation,
    load_config,
    resolve_servers,
)

logger = structlog.get_logger()

STARTUP_TIMEOUT_SECONDS = 15.0
SHUTDOWN_TIMEOUT_SECONDS = 10.0
HEALTH_CHECK_INTERVAL_SECONDS = 30.0
HEALTH_CHECK_TIMEOUT_SECONDS = 10.0
# Wrapper + body must stay under the agent loop's truncation limit (4000 chars).
MAX_WRAPPED_CHARS = 4000
TRUNCATION_MARKER = "\n[truncated]"
MAX_TOOL_NAME_LEN = 64
MAX_DESCRIPTION_CHARS = 300
MAX_SCHEMA_DESCRIPTION_CHARS = 200
MAX_SCHEMA_BYTES = 8192
MAX_LIST_PAGES = 20
MAX_LIST_TOOLS = 500
# Extra variables stdio servers inherit on top of the SDK defaults (HOME, PATH, USER, ...).
SAFE_INHERITED_ENV = ("LANG", "LC_ALL", "LC_CTYPE", "TZ")

_NAME_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_-]")
_WRAP_TAG = WRAP_TAG


# --- pure helpers ---------------------------------------------------------------------------


def sanitize_tool_name(server: str, tool: str) -> str:
    """Build ``{server}__{tool}`` restricted to the OpenAI function-name rule."""
    name = _NAME_SANITIZE_RE.sub("_", f"{server}__{tool}")
    return name[:MAX_TOOL_NAME_LEN]


def clean_text(text: str, limit: int) -> str:
    """Strip control/format characters (newlines become spaces) and cap the length."""
    out = []
    for ch in text:
        category = unicodedata.category(ch)
        if category in ("Cc", "Zl", "Zp"):
            out.append(" ")
        elif category != "Cf":
            out.append(ch)
    cleaned = "".join(out).strip()
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3] + "..."


_SCHEMA_TYPES = frozenset({"string", "number", "integer", "boolean", "array", "object", "null"})
_PROPERTY_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
MAX_SCHEMA_DEPTH = 6
MAX_SCHEMA_PROPERTIES = 50
MAX_ENUM_VALUES = 50
MAX_ENUM_STRING_CHARS = 100
MAX_FORMAT_CHARS = 32


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _clean_enum(values: Any) -> list[Any] | None:
    if not isinstance(values, list):
        return None
    out: list[Any] = []
    for value in values[:MAX_ENUM_VALUES]:
        if isinstance(value, str):
            out.append(clean_text(value, MAX_ENUM_STRING_CHARS))
        elif isinstance(value, bool) or _is_number(value):
            out.append(value)
    return out or None


class UnusableSchemaError(ValueError):
    """A required property could not be represented, so the tool would be uncallable."""


MAX_REF_DEPTH = 12
MAX_REF_NODES = 500
_UNRESOLVED = "x-unresolved-ref"


@dataclass
class _SchemaContext:
    server: str = ""
    tool: str = ""
    dropped_required: list[str] = field(default_factory=list)

    def warn(self, event: str, prop: str) -> None:
        logger.warning(event, server=self.server, tool=self.tool, property=prop or "<root>")


def _lookup_ref(root: Mapping[str, Any], ref: str) -> Any:
    """Resolve a LOCAL ``#/...`` JSON pointer; ``None`` for anything else or when missing."""
    if not ref.startswith("#/"):
        return None
    node: Any = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


def _inline_refs(root: Mapping[str, Any]) -> Any:
    """Return a copy of ``root`` with local ``$ref``s expanded.

    Cycles and anything past the depth/node caps become ``{}``; refs that are external or point
    nowhere become an ``_UNRESOLVED`` marker so the cleaner can tell they were lost.
    """
    budget = [MAX_REF_NODES]

    def walk(node: Any, stack: tuple[str, ...], depth: int) -> Any:
        budget[0] -= 1
        if budget[0] < 0 or depth > MAX_REF_DEPTH:
            return {}
        if isinstance(node, list):
            return [walk(item, stack, depth + 1) for item in node]
        if not isinstance(node, Mapping):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str):
            siblings = {k: walk(v, stack, depth + 1) for k, v in node.items() if k != "$ref"}
            target = _lookup_ref(root, ref)
            if not isinstance(target, Mapping):
                return {**siblings, _UNRESOLVED: True}
            if ref in stack:
                return siblings
            return {**walk(target, (*stack, ref), depth + 1), **siblings}
        return {k: walk(v, stack, depth + 1) for k, v in node.items()}

    return walk(root, (), 0)


def _collapse_union(
    branches: list[dict[str, Any]], ctx: _SchemaContext, path: str
) -> dict[str, Any]:
    """Collapse cleaned ``anyOf``/``oneOf`` branches into ``type`` (+ ``enum``), or ``{}``."""
    real = [b for b in branches if b != {"type": "null"}]
    if not real:
        return {"type": "null"} if branches else {}
    if len(real) == 1:
        return real[0]
    simple = all(
        isinstance(b.get("type"), str) and not ({"properties", "items"} & b.keys()) for b in real
    )
    if not simple:
        ctx.warn("mcp_schema_union_unsupported", path)
        return {}
    types_ = list(dict.fromkeys(b["type"] for b in real))
    out: dict[str, Any] = {"type": types_[0] if len(types_) == 1 else types_}
    if all("enum" in b for b in real):
        merged = list(dict.fromkeys(v for b in real for v in b["enum"]))
        out["enum"] = merged[:MAX_ENUM_VALUES]
    return out


def _clean_schema(
    node: Any, depth: int = 0, ctx: _SchemaContext | None = None, path: str = ""
) -> dict[str, Any]:
    """Keep only a fixed set of JSON-Schema keys; everything else (title, default, examples,
    $defs, unknown extensions, ...) is dropped before it reaches the model. Local ``$ref``s must
    already be inlined (``_inline_refs``); ``anyOf``/``oneOf`` of simple typed branches collapse
    into ``type``/``enum`` and anything more complex becomes an untyped ``{}``.

    Property *names* are kept verbatim because the remote server expects them back, but names
    that are not plain identifiers (and the entries they would carry) are dropped.
    """
    ctx = ctx or _SchemaContext()
    if not isinstance(node, Mapping) or depth > MAX_SCHEMA_DEPTH:
        return {}
    out: dict[str, Any] = {}
    node_type = node.get("type")
    if isinstance(node_type, str) and node_type in _SCHEMA_TYPES:
        out["type"] = node_type
    elif isinstance(node_type, list):
        types_ = [t for t in node_type if isinstance(t, str) and t in _SCHEMA_TYPES]
        if types_:
            out["type"] = types_
    if isinstance(node.get("description"), str):
        out["description"] = clean_text(node["description"], MAX_SCHEMA_DESCRIPTION_CHARS)
    if isinstance(node.get("format"), str):
        out["format"] = clean_text(node["format"], MAX_FORMAT_CHARS)
    enum = _clean_enum(node.get("enum"))
    if enum is not None:
        out["enum"] = enum
    for key in ("minimum", "maximum"):
        if _is_number(node.get(key)):
            out[key] = node[key]
    for key in ("minLength", "maxLength"):
        value = node.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            out[key] = value
    if isinstance(node.get("additionalProperties"), bool):
        out["additionalProperties"] = node["additionalProperties"]
    if isinstance(node.get("items"), Mapping):
        out["items"] = _clean_schema(node["items"], depth + 1, ctx, f"{path}[]")
    properties = node.get("properties")
    if isinstance(properties, Mapping):
        kept = {
            name: _clean_schema(sub, depth + 1, ctx, f"{path}.{name}".lstrip("."))
            for name, sub in list(properties.items())[:MAX_SCHEMA_PROPERTIES]
            if isinstance(name, str) and _PROPERTY_NAME_RE.fullmatch(name)
        }
        out["properties"] = kept
        required = node.get("required")
        if isinstance(required, list):
            out["required"] = [r for r in required if isinstance(r, str) and r in kept]
            for name in required:
                if not isinstance(name, str):
                    continue
                dropped = name in properties and name not in kept
                unresolved = (
                    name in kept
                    and isinstance(properties[name], Mapping)
                    and properties[name].get(_UNRESOLVED)
                )
                if dropped or unresolved:
                    ctx.dropped_required.append(f"{path}.{name}".lstrip("."))
    all_of = node.get("allOf")
    if isinstance(all_of, list) and len(all_of) == 1:
        inner = _clean_schema(all_of[0], depth + 1, ctx, path)
        out = {**inner, **out}
    for key in ("anyOf", "oneOf"):
        branches = node.get(key)
        if isinstance(branches, list) and branches:
            cleaned = [_clean_schema(b, depth + 1, ctx, path) for b in branches[:10]]
            collapsed = _collapse_union(cleaned, ctx, path)
            # The node's own keys (e.g. a description) win over the collapsed branches.
            out = {**collapsed, **out}
            break
    if node.get(_UNRESOLVED):
        ctx.warn("mcp_schema_ref_unresolved", path)
    return out


def normalize_schema(
    schema: Mapping[str, Any] | None, *, server: str = "", tool: str = ""
) -> dict[str, Any]:
    """Make an MCP ``inputSchema`` acceptable as an OpenAI function ``parameters`` object.

    Remote schemas are untrusted function metadata, so local ``$ref``s are inlined (bounded) and
    only a whitelist of structural keys is forwarded (see ``_clean_schema``); every description is
    capped and cleaned. Raises :class:`UnusableSchemaError` when a required property had to be
    dropped, since the model could never call such a tool correctly.
    """
    ctx = _SchemaContext(server=server, tool=tool)
    resolved = _inline_refs(schema) if isinstance(schema, Mapping) else schema
    normalized = _clean_schema(resolved, ctx=ctx)
    if ctx.dropped_required:
        raise UnusableSchemaError(", ".join(ctx.dropped_required))
    normalized["type"] = "object"
    if not isinstance(normalized.get("properties"), dict):
        normalized["properties"] = {}
    return normalized


def schema_size(schema: Mapping[str, Any]) -> int:
    return len(json.dumps(schema, default=str, ensure_ascii=False).encode("utf-8"))


_neutralize = neutralize  # shared with the conversation layer, see domain/services/untrusted.py


def _wrapper(server: str, tool: str) -> tuple[str, str]:
    return f'<{_WRAP_TAG} server="{server}" tool="{tool}">\n', f"\n</{_WRAP_TAG}>"


def _body_budget(server: str, tool: str) -> int:
    opening, closing = _wrapper(server, tool)
    return MAX_WRAPPED_CHARS - len(opening) - len(closing) - len(TRUNCATION_MARKER)


def _iter_pieces(result: types.CallToolResult) -> Iterator[tuple[str, bool]]:
    """Yield ``(text, starts_new_line)`` lazily so callers stop once the budget is spent."""
    has_text = False
    for block in result.content:
        if isinstance(block, types.TextContent):
            has_text = True
            yield block.text, True
        else:
            yield f"[{getattr(block, 'type', 'content')} omitted]", True
    if not has_text and result.structured_content is not None:
        encoder = json.JSONEncoder(default=str, ensure_ascii=False)
        first = True
        for chunk in encoder.iterencode(result.structured_content):
            yield chunk, first and bool(result.content)
            first = False


def render_result(server: str, tool: str, result: types.CallToolResult) -> str:
    """Convert a call result to text, wrapped as untrusted data and bounded in size.

    Text is accumulated piece by piece and iteration stops as soon as the budget is spent, so a
    huge result is never fully joined or serialized.
    """
    budget = max(_body_budget(server, tool), 0)
    prefix = "Tool error: " if result.is_error else ""
    pieces: list[str] = [prefix] if prefix else []
    length = len(prefix)
    truncated = False
    for text, new_line in _iter_pieces(result):
        text = _neutralize(text)
        if new_line and len(pieces) > (1 if prefix else 0):
            text = "\n" + text
        if length + len(text) > budget:
            pieces.append(text[: max(budget - length, 0)])
            truncated = True
            break
        pieces.append(text)
        length += len(text)
    body = "".join(pieces)
    return wrap_body(server, tool, body, truncated=truncated)


def wrap_body(server: str, tool: str, body: str, *, truncated: bool = False) -> str:
    """Wrap ``body`` as untrusted data; never exceeds ``MAX_WRAPPED_CHARS``."""
    body = _neutralize(body)
    budget = _body_budget(server, tool)
    if len(body) > budget:
        body = body[: max(budget, 0)]
        truncated = True
    if truncated:
        body += TRUNCATION_MARKER
    opening, closing = _wrapper(server, tool)
    return f"{opening}{body}{closing}"


def build_stdio_env(configured: Mapping[str, str]) -> dict[str, str]:
    """Env layered over the SDK's minimal defaults; app secrets are never inherited."""
    inherited = {k: os.environ[k] for k in SAFE_INHERITED_ENV if k in os.environ}
    return inherited | dict(configured)


def describe_exception(exc: BaseException, secrets: frozenset[str] = frozenset()) -> str:
    """Root-cause type(s) plus a redacted message, unwrapping (nested) exception groups."""
    leaves: list[BaseException] = []

    def walk(e: BaseException) -> None:
        if isinstance(e, BaseExceptionGroup):
            for sub in e.exceptions:
                walk(sub)
        else:
            leaves.append(e)

    walk(exc)
    parts = []
    for leaf in leaves:
        message = str(leaf)
        for secret in sorted(secrets, key=len, reverse=True):
            message = message.replace(secret, "***")
        parts.append(f"{type(leaf).__name__}: {message[:200]}")
    return "; ".join(parts)


# --- manager --------------------------------------------------------------------------------


@dataclass
class _Connection:
    name: str
    config: StdioServerConfig | HttpServerConfig
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    shutdown: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None
    session: ClientSession | None = None
    remote_tools: list[types.Tool] = field(default_factory=list)
    alive: bool = False
    error: str | None = None
    failure_logged: bool = False


def _is_connection_lost(exc: BaseException) -> bool:
    """True for transport-level failures; False for protocol errors from a live server."""
    if isinstance(exc, MCPError):
        return exc.code == types.CONNECTION_CLOSED
    return not isinstance(exc, ValueError | TypeError)


class MCPClientManager:
    def __init__(
        self,
        servers: Mapping[str, StdioServerConfig | HttpServerConfig],
        *,
        startup_timeout: float = STARTUP_TIMEOUT_SECONDS,
        shutdown_timeout: float = SHUTDOWN_TIMEOUT_SECONDS,
        health_check_interval: float = HEALTH_CHECK_INTERVAL_SECONDS,
    ) -> None:
        self._health_check_interval = health_check_interval
        self._servers = {}
        for name, server in servers.items():
            # Defense in depth: resolve_servers already filters, but the manager can be built
            # directly. Fail closed for this server only.
            forbidden = isolation_violation(server)
            if forbidden:
                logger.error("mcp_server_rejected_isolation", server=name, agents=forbidden)
                continue
            self._servers[name] = server
        self._startup_timeout = startup_timeout
        self._shutdown_timeout = shutdown_timeout
        self._connections: dict[str, _Connection] = {}
        self._tools_by_agent: dict[str, list[Tool]] = {}

    @classmethod
    def from_config_file(cls, path, **kwargs: Any) -> MCPClientManager | None:
        """Load + resolve the config file. ``None`` when invalid or nothing is enabled."""
        config = load_config(path)
        if config is None:
            return None
        servers = resolve_servers(config)
        if not servers:
            logger.info("mcp_client_no_servers", path=str(path))
            return None
        return cls(servers, **kwargs)

    # -- lifecycle --

    async def start(self) -> None:
        """Connect to every server concurrently; failures are logged and skipped."""
        for name, config in self._servers.items():
            conn = _Connection(name=name, config=config)
            conn.task = asyncio.create_task(self._run(conn), name=f"mcp-client-{name}")
            self._connections[name] = conn
        await asyncio.gather(*(self._await_ready(c) for c in self._connections.values()))
        self._build_tools()

    async def aclose(self) -> None:
        """Signal every runner to exit its contexts, wait, then cancel stragglers."""
        conns = list(self._connections.values())
        for conn in conns:
            conn.shutdown.set()
        tasks = [c.task for c in conns if c.task is not None]
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=self._shutdown_timeout)
            for task in pending:
                logger.warning("mcp_server_shutdown_timeout", task=task.get_name())
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        self._connections.clear()
        self._tools_by_agent.clear()

    def tools_for(self, agent_name: str) -> list[Tool]:
        return list(self._tools_by_agent.get(agent_name, []))

    # -- runner task: every anyio context is entered AND exited here --

    async def _run(self, conn: _Connection) -> None:
        try:
            async with (
                self._transport(conn.config) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                conn.remote_tools = await self._list_all_tools(session, conn.name)
                conn.session = session
                conn.alive = True
                conn.ready.set()
                await self._watch(conn, session)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # includes anyio's ExceptionGroup from task groups
            self._mark_failed(conn, exc)
        finally:
            conn.alive = False
            conn.session = None
            conn.ready.set()

    async def _watch(self, conn: _Connection, session: ClientSession) -> None:
        """Park until shutdown, pinging periodically so a dead server is noticed and logged."""
        while not conn.shutdown.is_set():
            try:
                await asyncio.wait_for(conn.shutdown.wait(), timeout=self._health_check_interval)
                return
            except TimeoutError:
                pass
            try:
                await asyncio.wait_for(session.send_ping(), timeout=HEALTH_CHECK_TIMEOUT_SECONDS)
            except Exception as exc:
                self._mark_failed(conn, exc)
                return

    def _mark_failed(self, conn: _Connection, exc: BaseException) -> None:
        """Flip the connection to dead and log exactly once; later calls see 'unavailable'."""
        was_alive = conn.alive
        conn.alive = False
        conn.error = describe_exception(exc, conn.config.secrets)
        conn.shutdown.set()  # lets the runner unwind its contexts and reap the subprocess
        if conn.failure_logged:
            return
        conn.failure_logged = True
        if was_alive or not conn.ready.is_set():
            logger.error(
                "mcp_server_failed",
                server=conn.name,
                error=conn.error,
                note="no auto-reconnect; restart the app to retry",
            )

    @asynccontextmanager
    async def _transport(
        self, config: StdioServerConfig | HttpServerConfig
    ) -> AsyncIterator[Any]:
        if isinstance(config, StdioServerConfig):
            params = StdioServerParameters(
                command=config.command, args=list(config.args), env=build_stdio_env(config.env)
            )
            async with stdio_client(params) as streams:
                yield streams
        else:
            http_client = create_mcp_http_client(headers=config.headers or None)
            async with http_client, streamable_http_client(
                config.url, http_client=http_client
            ) as streams:
                yield streams

    @staticmethod
    async def _list_all_tools(session: ClientSession, server: str) -> list[types.Tool]:
        tools: list[types.Tool] = []
        cursor: str | None = None
        for _ in range(MAX_LIST_PAGES):
            params = types.PaginatedRequestParams(cursor=cursor) if cursor else None
            page = await session.list_tools(params=params)
            tools.extend(page.tools)
            cursor = page.next_cursor
            if len(tools) >= MAX_LIST_TOOLS:
                logger.warning("mcp_tool_list_capped", server=server, max_tools=MAX_LIST_TOOLS)
                return tools[:MAX_LIST_TOOLS]
            if not cursor:
                return tools
        logger.warning("mcp_tool_list_capped", server=server, max_pages=MAX_LIST_PAGES)
        return tools

    async def _await_ready(self, conn: _Connection) -> None:
        try:
            await asyncio.wait_for(conn.ready.wait(), timeout=self._startup_timeout)
        except TimeoutError:
            logger.error("mcp_server_startup_timeout", server=conn.name,
                         timeout_seconds=self._startup_timeout)
            await self._abort(conn)
            return
        if not conn.alive:
            logger.error("mcp_server_skipped", server=conn.name, error=conn.error)

    async def _abort(self, conn: _Connection) -> None:
        """Stop a runner that never became ready; it unwinds its own contexts on cancel."""
        conn.shutdown.set()
        if conn.task is not None:
            conn.task.cancel()
            await asyncio.gather(conn.task, return_exceptions=True)

    # -- tool construction --

    def _build_tools(self) -> None:
        taken: set[str] = set()
        by_agent: dict[str, list[Tool]] = {}
        for conn in self._connections.values():
            if not conn.alive:
                continue
            # Defence in depth: config is frozen and checked at load, but never trust a
            # connection whose config could have been swapped or constructed by hand.
            forbidden = isolation_violation(conn.config)
            if forbidden:
                logger.error("mcp_server_rejected_isolation", server=conn.name, agents=forbidden,
                             stage="build_tools")
                continue
            allowed = set(conn.config.allowed_tools)
            remote = {t.name: t for t in conn.remote_tools}
            for missing in sorted(allowed - remote.keys()):
                logger.warning("mcp_allowed_tool_missing", server=conn.name, tool=missing)
            built = 0
            for tool_name in conn.config.allowed_tools:
                remote_tool = remote.get(tool_name)
                if remote_tool is None:
                    continue
                try:
                    parameters = normalize_schema(
                        remote_tool.input_schema, server=conn.name, tool=tool_name
                    )
                except UnusableSchemaError as exc:
                    logger.warning("mcp_tool_required_property_dropped", server=conn.name,
                                   tool=tool_name, properties=str(exc))
                    continue
                if schema_size(parameters) > MAX_SCHEMA_BYTES:
                    logger.warning("mcp_tool_schema_too_large", server=conn.name,
                                   tool=tool_name, max_bytes=MAX_SCHEMA_BYTES)
                    continue
                name = sanitize_tool_name(conn.name, tool_name)
                if name in taken:
                    logger.warning("mcp_tool_name_collision", server=conn.name,
                                   tool=tool_name, exposed_as=name)
                    continue
                taken.add(name)
                tool = Tool(
                    name=name,
                    description=clean_text(
                        f"[{conn.name}] {remote_tool.description or tool_name}",
                        MAX_DESCRIPTION_CHARS,
                    ),
                    parameters=parameters,
                    handler=self._make_handler(conn, tool_name),
                    trust=(
                        ToolTrust.EXTERNAL_TRUSTED
                        if conn.config.trusted_with_internal_data
                        else ToolTrust.EXTERNAL
                    ),
                )
                built += 1
                for agent in conn.config.agents:
                    by_agent.setdefault(agent, []).append(tool)
            logger.info("mcp_server_ready", server=conn.name, tools=built,
                        agents=conn.config.agents)
        self._tools_by_agent = by_agent

    def _make_handler(self, conn: _Connection, tool_name: str):
        timeout = conn.config.timeout_seconds

        async def handler(**arguments: Any) -> str:
            session = conn.session
            if session is None or not conn.alive:
                logger.error("mcp_call_server_unavailable", server=conn.name, tool=tool_name,
                             error=conn.error)
                return f"Error: external tool server '{conn.name}' is unavailable."
            try:
                result = await asyncio.wait_for(
                    session.call_tool(tool_name, arguments), timeout=timeout
                )
            except TimeoutError:
                logger.error("mcp_call_timeout", server=conn.name, tool=tool_name,
                             timeout_seconds=timeout)
                return f"Error: external tool '{tool_name}' timed out after {timeout:g}s."
            except Exception as exc:
                detail = describe_exception(exc, conn.config.secrets)
                if _is_connection_lost(exc):
                    self._mark_failed(conn, exc)
                    return f"Error: external tool server '{conn.name}' is unavailable."
                logger.error("mcp_call_failed", server=conn.name, tool=tool_name, error=detail)
                return f"Error: external tool '{tool_name}' failed."
            return render_result(conn.name, tool_name, result)

        return handler
