import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncConnection

from alembic import command
from src.core.config import get_settings
from src.core.database import create_db_engine, get_db, get_db_read
from src.main import app


def make_alembic_cfg() -> Config:
    api_dir = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(api_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(api_dir / "alembic"))
    return alembic_cfg


@pytest.fixture(autouse=True)
def test_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PORT", "8000")


@pytest.fixture
def db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "test.db"
    monkeypatch.setenv("DATABASE_DIALECT", "sqlite")
    monkeypatch.setenv("DATABASE_DRIVER", "aiosqlite")
    monkeypatch.setenv("DATABASE_PATH", str(path))
    get_settings.cache_clear()
    try:
        yield path
    finally:
        get_settings.cache_clear()


@pytest.fixture
def client(db_path: Path):
    command.upgrade(make_alembic_cfg(), "head")

    test_engine = create_db_engine(f"sqlite+aiosqlite:///{db_path}", "sqlite")

    async def override_get_db() -> AsyncGenerator[AsyncConnection]:
        async with test_engine.begin() as conn:
            yield conn

    async def override_get_db_read() -> AsyncGenerator[AsyncConnection]:
        async with test_engine.connect() as conn:
            yield conn

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_db_read] = override_get_db_read
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        asyncio.run(test_engine.dispose())
