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


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("DATABASE_DIALECT", "sqlite")
    monkeypatch.setenv("DATABASE_DRIVER", "aiosqlite")
    monkeypatch.setenv("DATABASE_PATH", str(db_path))
    get_settings.cache_clear()

    alembic_cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    alembic_cfg.set_main_option(
        "script_location", str(Path(__file__).resolve().parents[1] / "alembic")
    )
    command.upgrade(alembic_cfg, "head")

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
        get_settings.cache_clear()


def test_systems_name_sorting_handles_vietnamese_d(client: TestClient):
    items = [
        {"name": "Zeta", "description": "Z desc"},
        {"name": "Đào", "description": "Đ desc"},
        {"name": "Alpha", "description": "A desc"},
        {"name": "Dương", "description": None},
        {"name": "Echo", "description": "E desc"},
    ]
    for item in items:
        res = client.post("/systems", json=item)
        assert res.status_code == 200, res.text

    desc_res = client.get(
        "/systems",
        params={"search": "", "sorting": "name desc", "limit": 10, "offset": 0},
    )
    assert desc_res.status_code == 200
    assert [row["name"] for row in desc_res.json()["pageItems"]] == [
        "Zeta",
        "Echo",
        "Dương",
        "Đào",
        "Alpha",
    ]

    asc_res = client.get(
        "/systems",
        params={"search": "", "sorting": "name asc", "limit": 10, "offset": 0},
    )
    assert asc_res.status_code == 200
    assert [row["name"] for row in asc_res.json()["pageItems"]] == [
        "Alpha",
        "Đào",
        "Dương",
        "Echo",
        "Zeta",
    ]

    options_res = client.get("/systems/options")
    assert options_res.status_code == 200
    assert [row["name"] for row in options_res.json()] == [
        "Alpha",
        "Đào",
        "Dương",
        "Echo",
        "Zeta",
    ]


def test_systems_description_sorting_and_update_refreshes_sort_keys(client: TestClient):
    first = client.post("/systems", json={"name": "One", "description": "Đường"}).json()
    client.post("/systems", json={"name": "Two", "description": "Zebra"})
    client.post("/systems", json={"name": "Three", "description": None})

    desc_res = client.get(
        "/systems",
        params={"search": "", "sorting": "description desc", "limit": 10, "offset": 0},
    )
    assert desc_res.status_code == 200
    assert [row["name"] for row in desc_res.json()["pageItems"]] == [
        "Two",
        "One",
        "Three",
    ]

    patch_res = client.patch(
        f"/systems/{first['id']}",
        json={"name": "Đỉnh", "description": "Aaa"},
    )
    assert patch_res.status_code == 200

    res = client.get(
        "/systems",
        params={"search": "", "sorting": "name desc", "limit": 10, "offset": 0},
    )
    assert [row["name"] for row in res.json()["pageItems"]] == [
        "Two",
        "Three",
        "Đỉnh",
    ]


def test_sources_sorting_by_system_name(client: TestClient):
    sys_z = client.post("/systems", json={"name": "Zeta", "description": None}).json()
    sys_d = client.post("/systems", json={"name": "Đào", "description": None}).json()
    sys_a = client.post("/systems", json={"name": "Alpha", "description": None}).json()

    sources = [
        {"systemId": sys_z["id"], "platform": "douyin", "externalId": "ext_z"},
        {"systemId": sys_d["id"], "platform": "douyin", "externalId": "ext_d"},
        {"systemId": sys_a["id"], "platform": "douyin", "externalId": "ext_a"},
        {"systemId": None, "platform": "douyin", "externalId": "ext_none"},
    ]
    for src in sources:
        res = client.post("/sources", json=src)
        assert res.status_code == 200, res.text

    asc_res = client.get(
        "/sources",
        params={"search": "", "sorting": "systemName asc", "limit": 10, "offset": 0},
    )
    assert asc_res.status_code == 200, asc_res.text
    assert [
        (row["externalId"], row["systemName"]) for row in asc_res.json()["pageItems"]
    ] == [
        ("ext_a", "Alpha"),
        ("ext_d", "Đào"),
        ("ext_z", "Zeta"),
        ("ext_none", None),
    ]

    desc_res = client.get(
        "/sources",
        params={"search": "", "sorting": "systemName desc", "limit": 10, "offset": 0},
    )
    assert desc_res.status_code == 200, desc_res.text
    assert [
        (row["externalId"], row["systemName"]) for row in desc_res.json()["pageItems"]
    ] == [
        ("ext_z", "Zeta"),
        ("ext_d", "Đào"),
        ("ext_a", "Alpha"),
        ("ext_none", None),
    ]
