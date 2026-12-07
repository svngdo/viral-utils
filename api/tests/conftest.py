import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine

from alembic import command
from src.core.config import get_settings


def make_alembic_cfg() -> Config:
    api_dir = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(api_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(api_dir / "alembic"))
    return alembic_cfg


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
    # Imported here, not at module level: src.main reads settings on import, and
    # this must happen after db_path has set the DATABASE_* env vars. Otherwise
    # the tests would depend on (and read) a developer's local .env.
    from src.core.database import get_db
    from src.main import app

    command.upgrade(make_alembic_cfg(), "head")

    test_engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")

    @event.listens_for(test_engine.sync_engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async def override_get_db() -> AsyncGenerator[AsyncConnection]:
        async with test_engine.begin() as conn:
            yield conn

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        asyncio.run(test_engine.dispose())
