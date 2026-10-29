"""Validated configuration for external MCP servers (``MCP_CLIENT_CONFIG`` JSON file)."""
from __future__ import annotations

import json
import os
import re
from typing import TYPE_CHECKING, Annotated, Literal

import structlog
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

logger = structlog.get_logger()

# Agents that may receive external tools (see domain/services/agents/specialists.py).
KNOWN_AGENTS = frozenset({"financial", "productivity", "health", "strategy", "external"})
# Untrusted servers may only feed the isolated agent that has no internal data tools.
EXTERNAL_AGENT = "external"
DEFAULT_AGENTS = (EXTERNAL_AGENT,)
SERVER_NAME_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class MissingEnvVarError(Exception):
    """A ``${VAR}`` placeholder referenced a variable that is not set (name only, no values)."""

    def __init__(self, variable: str) -> None:
        super().__init__(variable)
        self.variable = variable


class _ServerBase(BaseModel):
    # Frozen + tuples: the isolation check runs at load time, so nothing may be able to widen
    # ``agents`` or flip ``trusted_with_internal_data`` afterwards. (``MCPClientManager`` also
    # re-checks before building tools, as defence in depth.)
    model_config = ConfigDict(extra="forbid", frozen=True)

    # Explicit allowlist: no wildcard, and at least one tool.
    allowed_tools: tuple[str, ...] = Field(min_length=1)
    agents: tuple[str, ...] = Field(default_factory=lambda: DEFAULT_AGENTS, min_length=1)
    timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    enabled: bool = True
    # Opt-in: the user trusts this server with internal data (finances, tasks, notes). Lifts the
    # restriction to the isolated `external` agent and the per-turn exclusion guard.
    trusted_with_internal_data: bool = False

    # Values injected through ${VAR} expansion; used only to redact logs (never serialized).
    _secrets: frozenset[str] = PrivateAttr(default=frozenset())

    @property
    def secrets(self) -> frozenset[str]:
        return self._secrets

    @field_validator("allowed_tools")
    @classmethod
    def _no_wildcards(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for name in value:
            if not name or "*" in name:
                raise ValueError("allowed_tools must list exact tool names (no wildcards)")
        return value

    @field_validator("agents")
    @classmethod
    def _known_agents(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = sorted(set(value) - KNOWN_AGENTS)
        if unknown:
            raise ValueError(f"unknown agents {unknown}; known: {sorted(KNOWN_AGENTS)}")
        return value


class StdioServerConfig(_ServerBase):
    transport: Literal["stdio"]
    command: str = Field(min_length=1)
    args: tuple[str, ...] = ()
    env: dict[str, str] = Field(default_factory=dict)


class HttpServerConfig(_ServerBase):
    transport: Literal["http"]
    url: str = Field(min_length=1)
    headers: dict[str, str] = Field(default_factory=dict)


ServerConfig = Annotated[StdioServerConfig | HttpServerConfig, Field(discriminator="transport")]


class MCPClientConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    servers: dict[str, ServerConfig]

    @field_validator("servers")
    @classmethod
    def _valid_names(cls, value: dict) -> dict:
        for name in value:
            if not SERVER_NAME_RE.fullmatch(name):
                raise ValueError(f"invalid server name {name!r}: must match ^[a-z0-9_-]{{1,32}}$")
        return value


def expand(text: str, environ: Mapping[str, str], used: set[str] | None = None) -> str:
    """Replace ``${VAR}`` with values from ``environ``; raise on a missing variable.

    Every substituted value is added to ``used`` so callers can redact it from logs.
    """

    def repl(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in environ:
            raise MissingEnvVarError(name)
        if used is not None and environ[name]:
            used.add(environ[name])
        return environ[name]

    return _VAR_RE.sub(repl, text)


def isolation_violation(config: StdioServerConfig | HttpServerConfig) -> list[str]:
    """Agents an untrusted server may not target (always empty for a trusted server)."""
    if config.trusted_with_internal_data:
        return []
    return sorted(set(config.agents) - {EXTERNAL_AGENT})


def resolve_server(
    config: StdioServerConfig | HttpServerConfig, environ: Mapping[str, str]
) -> StdioServerConfig | HttpServerConfig:
    """Return a copy of ``config`` with ``${VAR}`` expanded in env, headers, url and args."""
    used: set[str] = set()
    if isinstance(config, StdioServerConfig):
        resolved = config.model_copy(
            update={
                "args": tuple(expand(a, environ, used) for a in config.args),
                "env": {k: expand(v, environ, used) for k, v in config.env.items()},
            }
        )
    else:
        resolved = config.model_copy(
            update={
                "url": expand(config.url, environ, used),
                "headers": {k: expand(v, environ, used) for k, v in config.headers.items()},
            }
        )
    resolved._secrets = frozenset(used)
    return resolved


def load_config(path: Path) -> MCPClientConfig | None:
    """Parse and validate the config file. Any problem is logged and yields ``None``."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return MCPClientConfig.model_validate(raw)
    except (OSError, ValueError) as exc:
        # json.JSONDecodeError and pydantic.ValidationError are both ValueErrors.
        detail = _describe(exc)
        logger.error("mcp_client_config_invalid", path=str(path), error=detail)
        return None


def resolve_servers(
    config: MCPClientConfig, environ: Mapping[str, str] | None = None
) -> dict[str, StdioServerConfig | HttpServerConfig]:
    """Expand placeholders and drop disabled servers or ones missing an env variable."""
    environ = os.environ if environ is None else environ
    resolved: dict[str, StdioServerConfig | HttpServerConfig] = {}
    for name, server in config.servers.items():
        if not server.enabled:
            logger.info("mcp_server_disabled", server=name)
            continue
        forbidden = isolation_violation(server)
        if forbidden:
            logger.error(
                "mcp_server_rejected_isolation",
                server=name,
                agents=forbidden,
                reason="untrusted servers may only target the 'external' agent; set "
                "trusted_with_internal_data=true only for servers you trust with your data",
            )
            continue
        try:
            resolved[name] = resolve_server(server, environ)
        except MissingEnvVarError as exc:
            logger.error("mcp_server_missing_env_var", server=name, variable=exc.variable)
    return resolved


def _describe(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        # Locations and messages only: `input` values could contain secrets.
        return "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
    return f"{type(exc).__name__}: {exc}"
