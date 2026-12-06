from uuid import uuid4

from fastapi.testclient import TestClient


def test_system_crud_and_partial_patch(client: TestClient):
    create_res = client.post(
        "/systems",
        json={"name": "Đường Phố", "description": "Initial description"},
    )
    assert create_res.status_code == 201, create_res.text
    created = create_res.json()
    assert "searchText" not in created

    # Partial PATCH updating only description preserves name
    patch_res = client.patch(
        f"/systems/{created['id']}",
        json={"description": "Updated description"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["name"] == "Đường Phố"
    assert patch_res.json()["description"] == "Updated description"

    # Accent-insensitive Vietnamese search
    search_res = client.get("/systems", params={"search": "duong pho"})
    assert search_res.status_code == 200
    assert search_res.json()["totalItems"] == 1
    assert search_res.json()["pageItems"][0]["id"] == created["id"]

    # Duplicate name (ASCII case-insensitive via SQLite COLLATE NOCASE) returns 409
    dup_res = client.post("/systems", json={"name": "Đường phố"})
    assert dup_res.status_code == 409

    # Missing system returns 404
    missing_res = client.get(f"/systems/{uuid4()}")
    assert missing_res.status_code == 404

    # Delete system
    del_res = client.request("DELETE", "/systems", json={"ids": [created["id"]]})
    assert del_res.status_code == 204


def test_system_whitespace_description_sorts_nulls_last(client: TestClient):
    client.post("/systems", json={"name": "Blank Desc", "description": "   "})
    client.post("/systems", json={"name": "Alpha Desc", "description": "Alpha"})

    asc_res = client.get("/systems", params={"sorting": "description asc"})
    assert asc_res.status_code == 200
    assert [row["name"] for row in asc_res.json()["pageItems"]] == [
        "Alpha Desc",
        "Blank Desc",
    ]


def test_system_sorting_rejects_internal_columns(client: TestClient):
    res = client.get("/systems", params={"sorting": "searchText asc"})
    assert res.status_code == 422
