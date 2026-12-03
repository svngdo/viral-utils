import sqlite3
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine

from alembic import command
from src.config import get_settings
from src.database import get_db
from src.main import app


def _make_alembic_cfg() -> Config:
    alembic_cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    alembic_cfg.set_main_option(
        "script_location", str(Path(__file__).resolve().parents[1] / "alembic")
    )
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
    command.upgrade(_make_alembic_cfg(), "head")

    test_engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")

    async def override_get_db() -> AsyncGenerator[AsyncConnection]:
        async with test_engine.begin() as conn:
            yield conn

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize("platform", ["douyin", "facebook", "youtube", "tiktok"])
def test_create_source_accepts_allowed_platforms(client: TestClient, platform: str):
    res = client.post(
        "/sources",
        json={"platform": platform, "externalId": f"ext_{platform}"},
    )
    assert res.status_code == 200, res.text
    assert res.json()["platform"] == platform


@pytest.mark.parametrize("invalid_platform", ["", "unknown", "Douyin", "vimeo"])
def test_create_source_rejects_invalid_platform(
    client: TestClient, invalid_platform: str
):
    res = client.post(
        "/sources",
        json={"platform": invalid_platform, "externalId": "ext_invalid"},
    )
    assert res.status_code == 422


def test_update_source_rejects_invalid_platform(client: TestClient):
    created = client.post(
        "/sources",
        json={"platform": "douyin", "externalId": "ext_1"},
    ).json()

    bad_res = client.patch(
        f"/sources/{created['id']}",
        json={"platform": "invalid", "externalId": "ext_1"},
    )
    assert bad_res.status_code == 422

    ok_res = client.patch(
        f"/sources/{created['id']}",
        json={"platform": "tiktok", "externalId": "ext_1"},
    )
    assert ok_res.status_code == 200, ok_res.text
    assert ok_res.json()["platform"] == "tiktok"


def test_db_check_constraint_rejects_invalid_platform(db_path: Path):
    command.upgrade(_make_alembic_cfg(), "head")

    conn = sqlite3.connect(db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO sources (id, platform, external_id, created_at, updated_at)
                VALUES ('id-1', 'invalid', 'ext-1', '2026-01-01', '2026-01-01')
                """
            )
        conn.execute(
            """
            INSERT INTO sources (id, platform, external_id, created_at, updated_at)
            VALUES ('id-2', 'youtube', 'ext-2', '2026-01-01', '2026-01-01')
            """
        )
        conn.commit()
        rows = conn.execute("SELECT id, platform FROM sources").fetchall()
        assert rows == [("id-2", "youtube")]
    finally:
        conn.close()
