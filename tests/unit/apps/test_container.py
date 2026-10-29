import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from chief_of_staff.apps.container import build_container
from chief_of_staff.settings import Settings

MAIN_URL = "postgresql+asyncpg://main:pw@localhost:5432/main_db"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", MAIN_URL)


def make_settings(**overrides) -> Settings:
    # _env_file=None: never read the developer's real .env.
    return Settings(_env_file=None, **overrides)


def patch_dispose(monkeypatch, container) -> list[str]:
    """Record which engines get disposed (AsyncEngine instances are read-only)."""
    disposed: list[str] = []
    original = AsyncEngine.dispose

    async def dispose(self, *args, **kwargs):
        disposed.append("main" if self is container.engine else "other")
        await original(self, *args, **kwargs)

    monkeypatch.setattr(AsyncEngine, "dispose", dispose)
    return disposed


async def test_build_container_without_audio_skips_audio_components():
    # create_async_engine is lazy, so no database connection is attempted here.
    container = await build_container(make_settings(), with_audio=False)
    try:
        assert container.transcriber is None
        assert container.tts is None
        assert container.finance_insights is not None
    finally:
        await container.aclose()


async def test_aclose_disposes_engine(monkeypatch):
    container = await build_container(make_settings(), with_audio=False)
    disposed = patch_dispose(monkeypatch, container)

    await container.aclose()

    assert disposed == ["main"]


async def test_aclose_continues_when_a_step_fails(monkeypatch):
    container = await build_container(make_settings(), with_audio=False)
    disposed = patch_dispose(monkeypatch, container)

    class BrokenGmail:
        async def close(self):
            raise RuntimeError("gmail down")

    container.gmail_client = BrokenGmail()

    await container.aclose()

    assert disposed == ["main"]
