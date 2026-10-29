import asyncio

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from chief_of_staff.apps.container import build_container
from chief_of_staff.settings import Settings

MAIN_URL = "postgresql+asyncpg://main:pw@localhost:5432/main_db"
FINANCE_URL = "postgresql+asyncpg://ro:pw@localhost:5432/main_db"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("FINANCE_QUERY_DATABASE_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", MAIN_URL)


def make_settings(**overrides) -> Settings:
    # _env_file=None: never read the developer's real .env.
    return Settings(_env_file=None, **overrides)


def patch_dispose(monkeypatch, container) -> list[str]:
    """Record which engines get disposed (AsyncEngine instances are read-only)."""
    disposed: list[str] = []
    original = AsyncEngine.dispose

    async def dispose(self, *args, **kwargs):
        disposed.append("main" if self is container.engine else "finance")
        await original(self, *args, **kwargs)

    monkeypatch.setattr(AsyncEngine, "dispose", dispose)
    return disposed


async def test_build_container_without_audio_skips_audio_components():
    # create_async_engine is lazy, so no database connection is attempted here.
    container = await build_container(make_settings(), with_audio=False)
    try:
        assert container.transcriber is None
        assert container.tts is None
        assert container.finance_engine is None
        assert container.finance_insights is not None
    finally:
        await container.aclose()


async def test_finance_insights_is_disabled_without_readonly_role():
    container = await build_container(make_settings(), with_audio=False)
    try:
        # Fail closed: the main connection is never used as a fallback.
        assert container.finance_insights._sf is None
    finally:
        await container.aclose()


async def test_build_container_uses_separate_engine_for_finance_when_configured():
    settings = make_settings(finance_query_database_url=FINANCE_URL)
    container = await build_container(settings, with_audio=False)
    try:
        assert container.finance_engine is not None
        assert container.finance_engine is not container.engine
        # Generated SQL must run on the least-privilege connection, not the main one.
        assert container.finance_insights._sf is not container.session_factory
        assert container.finance_insights._sf.kw["bind"] is container.finance_engine
    finally:
        await container.aclose()


async def test_aclose_disposes_both_engines(monkeypatch):
    settings = make_settings(finance_query_database_url=FINANCE_URL)
    container = await build_container(settings, with_audio=False)
    disposed = patch_dispose(monkeypatch, container)

    await container.aclose()

    assert sorted(disposed) == ["finance", "main"]


async def test_aclose_continues_when_a_step_fails(monkeypatch):
    settings = make_settings(finance_query_database_url=FINANCE_URL)
    container = await build_container(settings, with_audio=False)
    disposed = patch_dispose(monkeypatch, container)

    class BrokenGmail:
        async def close(self):
            raise RuntimeError("gmail down")

    container.gmail_client = BrokenGmail()

    await container.aclose()

    assert sorted(disposed) == ["finance", "main"]


async def test_mcp_clients_are_never_built_unless_requested(tmp_path, monkeypatch):
    from chief_of_staff.infra.mcp import client as mcp_client

    def boom(*args, **kwargs):
        raise AssertionError("MCPClientManager must not be built without with_mcp_clients")

    monkeypatch.setattr(mcp_client.MCPClientManager, "from_config_file", boom)
    config = tmp_path / "mcp.json"
    config.write_text('{"servers": {}}')
    container = await build_container(
        make_settings(mcp_client_config=config), with_audio=False
    )
    try:
        assert container.mcp_clients is None
    finally:
        await container.aclose()


async def test_mcp_clients_started_and_closed_when_requested(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path

    fixture = Path(__file__).resolve().parents[2] / "fixtures" / "mcp_fixture_server.py"
    config = tmp_path / "mcp.json"
    config.write_text(
        json.dumps(
            {
                "servers": {
                    "fx": {
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": [str(fixture)],
                        "allowed_tools": ["echo"],
                        "agents": ["health"],
                        "trusted_with_internal_data": True,
                    }
                }
            }
        )
    )
    container = await build_container(
        make_settings(mcp_client_config=config), with_audio=False, with_mcp_clients=True
    )
    try:
        assert container.mcp_clients is not None
        health = container.multi_agent._agents["health"]
        assert "fx__echo" in {t.name for t in health.tools}
        task = container.mcp_clients._connections["fx"].task
    finally:
        await container.aclose()
    assert task.done()


async def test_invalid_mcp_config_does_not_break_the_container(tmp_path):
    config = tmp_path / "mcp.json"
    config.write_text("{broken")
    container = await build_container(
        make_settings(mcp_client_config=config), with_audio=False, with_mcp_clients=True
    )
    try:
        assert container.mcp_clients is None
    finally:
        await container.aclose()


def test_blank_mcp_client_config_env_means_unset(monkeypatch):
    monkeypatch.setenv("MCP_CLIENT_CONFIG", "")
    assert make_settings().mcp_client_config is None


async def test_failure_after_mcp_start_does_not_leak_clients(tmp_path, monkeypatch):
    import json
    import subprocess
    import sys
    from pathlib import Path

    from chief_of_staff.apps import container as container_module
    from chief_of_staff.infra.mcp.client import MCPClientManager

    fixture = Path(__file__).resolve().parents[2] / "fixtures" / "mcp_fixture_server.py"
    config = tmp_path / "mcp.json"
    config.write_text(
        json.dumps(
            {
                "servers": {
                    "leakcheck": {
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": [str(fixture), "leakcheck-marker"],
                        "allowed_tools": ["echo"],
                    }
                }
            }
        )
    )
    managers: list[MCPClientManager] = []
    original_start = MCPClientManager.start

    async def spy_start(self):
        managers.append(self)
        await original_start(self)

    monkeypatch.setattr(MCPClientManager, "start", spy_start)

    class BoomError(Exception):
        pass

    def explode(*args, **kwargs):
        raise BoomError

    # A construction step that runs after the manager has started.
    monkeypatch.setattr(container_module, "MultiAgentOrchestrator", explode)
    with pytest.raises(BoomError):
        await build_container(
            make_settings(mcp_client_config=config), with_audio=False, with_mcp_clients=True
        )
    assert managers
    assert managers[0]._connections == {}  # aclose() ran and cleared its state
    # The process is reaped by aclose(); allow a brief moment for /proc to catch up.
    for _ in range(30):
        pids = subprocess.run(
            ["pgrep", "-f", "leakcheck-marker"], capture_output=True, text=True
        ).stdout.split()
        if not [pid for pid in pids if _is_fixture(pid)]:
            return
        await asyncio.sleep(0.1)
    pytest.fail("MCP fixture subprocess still running after build_container failed")


def _is_fixture(pid: str) -> bool:
    from pathlib import Path

    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return b"mcp_fixture_server.py" in cmdline


def test_mcp_client_config_expands_user(monkeypatch):
    monkeypatch.setenv("HOME", "/home/someone")
    monkeypatch.setenv("MCP_CLIENT_CONFIG", "~/mcp.json")
    assert str(make_settings().mcp_client_config) == "/home/someone/mcp.json"


async def test_external_agent_built_only_for_untrusted_external_tools(tmp_path):
    import json
    import sys
    from pathlib import Path

    fixture = Path(__file__).resolve().parents[2] / "fixtures" / "mcp_fixture_server.py"
    config = tmp_path / "mcp.json"
    config.write_text(
        json.dumps(
            {
                "servers": {
                    "fx": {
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": [str(fixture)],
                        "allowed_tools": ["echo"],
                    }
                }
            }
        )
    )
    container = await build_container(
        make_settings(mcp_client_config=config), with_audio=False, with_mcp_clients=True
    )
    try:
        agents = container.multi_agent._agents
        assert [t.name for t in agents["external"].tools] == ["fx__echo"]
        assert all("fx__echo" not in {t.name for t in a.tools}
                   for n, a in agents.items() if n != "external")
    finally:
        await container.aclose()
