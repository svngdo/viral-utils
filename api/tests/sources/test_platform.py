import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from alembic import command
from tests.conftest import make_alembic_cfg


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
    assert res.json() == {
        "error": {
            "code": "VALIDATION_ERROR",
            "message": "Invalid request",
            "fields": {"platform": "Invalid option selected"},
        }
    }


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
    command.upgrade(make_alembic_cfg(), "head")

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
