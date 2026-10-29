"""MCPClientManager end-to-end against a real stdio subprocess (no network, no DB)."""
import asyncio
import os
import signal
import sys
from pathlib import Path

import pytest

from chief_of_staff.infra.mcp.client import MCPClientManager, build_stdio_env
from chief_of_staff.infra.mcp.config import HttpServerConfig, StdioServerConfig
from tests.fixtures.mcp_http_server import HttpFixture

pytestmark = pytest.mark.timeout(60)

FIXTURE = str(Path(__file__).resolve().parents[2] / "fixtures" / "mcp_fixture_server.py")


def stdio(allowed=("echo",), **overrides) -> StdioServerConfig:
    data = {
        "transport": "stdio",
        "command": sys.executable,
        "args": [FIXTURE],
        "allowed_tools": list(allowed),
        "agents": ["external"],
        "timeout_seconds": 5,
    } | overrides
    return StdioServerConfig.model_validate(data)


def tool_map(manager, agent="external"):
    return {t.name: t for t in manager.tools_for(agent)}


async def test_start_call_and_clean_shutdown():
    manager = MCPClientManager({"fx": stdio(allowed=("echo", "boom"))}, startup_timeout=20)
    await manager.start()
    try:
        tools = tool_map(manager)
        assert set(tools) == {"fx__echo", "fx__boom"}  # `secret`, `slow` never exposed
        echo = tools["fx__echo"]
        assert echo.description.startswith("[fx] ")
        assert "$schema" not in echo.parameters
        assert echo.parameters["type"] == "object"

        out = await echo.handler(text="hi")
        assert 'server="fx" tool="echo"' in out
        assert "echo: hi" in out

        err = await tools["fx__boom"].handler()
        assert "Tool error: kaboom" in err
        conn = manager._connections["fx"]
        task = conn.task
    finally:
        await manager.aclose()
    assert task.done()
    assert task.exception() is None  # no "cancel scope in a different task" RuntimeError


async def test_agents_filter():
    manager = MCPClientManager(
        {"fx": stdio(agents=["productivity"], trusted_with_internal_data=True)}, startup_timeout=20
    )
    await manager.start()
    try:
        assert [t.name for t in manager.tools_for("productivity")] == ["fx__echo"]
        assert manager.tools_for("external") == []
        assert manager.tools_for("health") == []
    finally:
        await manager.aclose()


async def test_timeout_returns_error_string_and_session_survives():
    manager = MCPClientManager(
        {"fx": stdio(allowed=("echo", "slow"), timeout_seconds=0.5)}, startup_timeout=20
    )
    await manager.start()
    try:
        tools = tool_map(manager)
        out = await tools["fx__slow"].handler()
        assert out.startswith("Error:")
        assert "timed out" in out
        assert "echo: still-alive" in await tools["fx__echo"].handler(text="still-alive")
    finally:
        await manager.aclose()


async def test_missing_allowlisted_tool_warns_and_is_skipped():
    manager = MCPClientManager({"fx": stdio(allowed=("echo", "ghost"))}, startup_timeout=20)
    await manager.start()
    try:
        assert list(tool_map(manager)) == ["fx__echo"]
    finally:
        await manager.aclose()


async def test_nonexistent_command_is_skipped_others_work():
    broken = StdioServerConfig.model_validate(
        {
            "transport": "stdio",
            "command": "/nonexistent/definitely-not-a-binary",
            "allowed_tools": ["x"],
        }
    )
    manager = MCPClientManager({"broken": broken, "fx": stdio()}, startup_timeout=20)
    await manager.start()
    try:
        assert list(tool_map(manager)) == ["fx__echo"]
        assert manager._connections["broken"].alive is False
    finally:
        await manager.aclose()


async def test_startup_timeout_does_not_block_and_cleans_up():
    # `sleep` never speaks MCP, so initialize hangs until the startup timeout.
    hanging = StdioServerConfig.model_validate(
        {"transport": "stdio", "command": "sleep", "args": ["60"], "allowed_tools": ["x"]}
    )
    manager = MCPClientManager({"hang": hanging, "fx": stdio()}, startup_timeout=3)
    loop = asyncio.get_running_loop()
    started = loop.time()
    await manager.start()
    try:
        assert loop.time() - started < 15
        assert list(tool_map(manager)) == ["fx__echo"]
        assert manager._connections["hang"].task.done()
    finally:
        await manager.aclose()


async def test_env_isolation(monkeypatch):
    monkeypatch.setenv("COS_TEST_SENTINEL", "leaked")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    manager = MCPClientManager(
        {"fx": stdio(allowed=("env_probe",), env={"FIXTURE_CONFIGURED": "yes"})},
        startup_timeout=20,
    )
    await manager.start()
    try:
        out = await tool_map(manager)["fx__env_probe"].handler()
        assert "sentinel=False" in out
        assert "configured=yes" in out
    finally:
        await manager.aclose()


def test_build_stdio_env_never_includes_app_secrets(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    monkeypatch.setenv("LANG", "C.UTF-8")
    env = build_stdio_env({"A": "1"})
    assert env == {"LANG": "C.UTF-8", "A": "1"}


async def test_server_killed_mid_run_is_detected_once(capsys):
    manager = MCPClientManager(
        {"fx": stdio(allowed=("echo", "pid"))}, startup_timeout=20, health_check_interval=0.3
    )
    await manager.start()
    try:
        tools = tool_map(manager)
        pid = int(_payload(await tools["fx__pid"].handler()))
        os.kill(pid, signal.SIGKILL)
        conn = manager._connections["fx"]
        for _ in range(100):  # the periodic health check notices without any call
            if not conn.alive:
                break
            await asyncio.sleep(0.1)
        assert conn.alive is False
        out = await tools["fx__echo"].handler(text="x")
        assert out.startswith("Error:")
        assert "unavailable" in out
        await tools["fx__echo"].handler(text="again")
        captured = capsys.readouterr()
        assert (captured.out + captured.err).count("mcp_server_failed") == 1
        await asyncio.wait_for(conn.task, timeout=15)  # runner unwound after the failure
        assert conn.task.exception() is None
    finally:
        await manager.aclose()


async def test_server_killed_is_detected_by_the_call_itself(capsys):
    manager = MCPClientManager(
        {"fx": stdio(allowed=("echo", "pid"))}, startup_timeout=20, health_check_interval=3600
    )
    await manager.start()
    try:
        tools = tool_map(manager)
        os.kill(int(_payload(await tools["fx__pid"].handler())), signal.SIGKILL)
        await asyncio.sleep(0.5)
        first = await tools["fx__echo"].handler(text="x")
        assert "unavailable" in first
        assert manager._connections["fx"].alive is False
        assert "unavailable" in await tools["fx__echo"].handler(text="y")
        captured = capsys.readouterr()
        assert (captured.out + captured.err).count("mcp_server_failed") == 1
    finally:
        await manager.aclose()


async def test_concurrent_calls_on_one_session():
    manager = MCPClientManager({"fx": stdio()}, startup_timeout=20)
    await manager.start()
    try:
        echo = tool_map(manager)["fx__echo"]
        results = await asyncio.gather(*(echo.handler(text=str(i)) for i in range(20)))
        for i, out in enumerate(results):
            assert f"echo: {i}\n" in out
    finally:
        await manager.aclose()


def _payload(wrapped: str) -> str:
    return wrapped.split("\n")[1]


@pytest.fixture
async def http_server():
    server = HttpFixture()
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


def http_config(server: HttpFixture, **overrides) -> HttpServerConfig:
    data = {
        "transport": "http",
        "url": server.url,
        "headers": {"Authorization": "Bearer http-secret"},
        "allowed_tools": ["echo"],
        "timeout_seconds": 5,
    } | overrides
    return HttpServerConfig.model_validate(data)


async def test_http_list_call_and_header_propagation(http_server):
    manager = MCPClientManager({"web": http_config(http_server)}, startup_timeout=20)
    await manager.start()
    try:
        tools = tool_map(manager)
        assert set(tools) == {"web__echo"}
        out = await tools["web__echo"].handler(text="hello")
        assert "http echo: hello" in out
        assert http_server.auth_headers
        assert set(http_server.auth_headers) == {"Bearer http-secret"}
    finally:
        await manager.aclose()


async def test_http_server_going_away_returns_error_string(http_server):
    manager = MCPClientManager({"web": http_config(http_server)}, startup_timeout=20)
    await manager.start()
    try:
        echo = tool_map(manager)["web__echo"]
        await http_server.stop()
        out = await echo.handler(text="x")
        assert out.startswith("Error:")
    finally:
        await manager.aclose()


async def test_http_unreachable_server_is_skipped():
    server = HttpFixture()  # never started: nothing listens on the port
    server.port = 9
    manager = MCPClientManager({"web": http_config(server)}, startup_timeout=10)
    await manager.start()
    try:
        assert manager.tools_for("external") == []
        # secrets never reach the stored error
        assert "http-secret" not in (manager._connections["web"].error or "")
    finally:
        await manager.aclose()


async def test_name_collision_skips_second_tool():
    # Duplicate the remote tool so two entries sanitize to the same exposed name.
    manager = MCPClientManager({"fx": stdio()}, startup_timeout=20)
    await manager.start()
    try:
        conn = manager._connections["fx"]
        conn.remote_tools = [*conn.remote_tools, conn.remote_tools[0]]
        conn.config = conn.config.model_copy(update={"allowed_tools": ["echo", "echo"]})
        manager._build_tools()
        assert [t.name for t in manager.tools_for("external")] == ["fx__echo"]
    finally:
        await manager.aclose()


async def test_tool_with_unrepresentable_required_property_is_skipped():
    manager = MCPClientManager({"fx": stdio()}, startup_timeout=20)
    await manager.start()
    try:
        conn = manager._connections["fx"]
        broken = conn.remote_tools[0].model_copy(update={"input_schema": {
            "type": "object",
            "properties": {"bad name": {"type": "string"}},
            "required": ["bad name"],
        }})
        conn.remote_tools = [broken]
        manager._build_tools()
        assert manager.tools_for("external") == []
    finally:
        await manager.aclose()


def test_http_config_type_is_supported():
    cfg = HttpServerConfig.model_validate(
        {"transport": "http", "url": "https://x/mcp", "allowed_tools": ["t"]}
    )
    assert MCPClientManager({"web": cfg})._servers["web"] is cfg


async def test_aclose_without_start_is_noop():
    await MCPClientManager({}).aclose()


async def test_tool_trust_follows_the_server_flag():
    from chief_of_staff.domain.services.agents.base import ToolTrust

    untrusted = MCPClientManager({"fx": stdio()}, startup_timeout=20)
    trusted = MCPClientManager(
        {"fx": stdio(trusted_with_internal_data=True, agents=["strategy"])}, startup_timeout=20
    )
    await untrusted.start()
    await trusted.start()
    try:
        assert {t.trust for t in untrusted.tools_for("external")} == {ToolTrust.EXTERNAL}
        assert {t.trust for t in trusted.tools_for("strategy")} == {ToolTrust.EXTERNAL_TRUSTED}
    finally:
        await untrusted.aclose()
        await trusted.aclose()


async def test_manager_refuses_untrusted_server_targeting_internal_agents():
    manager = MCPClientManager({"fx": stdio(agents=["strategy"])}, startup_timeout=20)
    await manager.start()
    try:
        assert manager.tools_for("strategy") == []
        assert manager._connections == {}
    finally:
        await manager.aclose()


async def test_build_tools_rechecks_isolation_if_config_is_tampered_with():
    manager = MCPClientManager({"fx": stdio()}, startup_timeout=20)
    await manager.start()
    try:
        assert tool_map(manager)  # sanity: external tools exist
        conn = manager._connections["fx"]
        # Bypass the frozen model the way a determined caller would.
        object.__setattr__(conn.config, "agents", ("strategy", "external"))
        manager._build_tools()
        assert manager.tools_for("strategy") == []
        assert manager.tools_for("external") == []
    finally:
        await manager.aclose()
