from uuid import uuid4

from fastapi.testclient import TestClient


def test_health_endpoint(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_source_crud_and_partial_patch_preserves_url(client: TestClient):
    created_res = client.post(
        "/sources",
        json={
            "platform": "douyin",
            "externalId": "ext_123",
            "url": "https://douyin.com/user/ext_123",
            "note": "initial note",
        },
    )
    assert created_res.status_code == 201, created_res.text
    created = created_res.json()
    assert "searchText" not in created
    assert created["url"] == "https://douyin.com/user/ext_123"

    # PATCH without `url` must preserve existing `url`
    patch_res = client.patch(
        f"/sources/{created['id']}",
        json={"note": "updated note"},
    )
    assert patch_res.status_code == 200, patch_res.text
    patched = patch_res.json()
    assert patched["note"] == "updated note"
    assert patched["url"] == "https://douyin.com/user/ext_123"

    # Explicit null on required field is rejected with 422
    null_res = client.patch(
        f"/sources/{created['id']}",
        json={"platform": None},
    )
    assert null_res.status_code == 422

    # Get by ID
    get_res = client.get(f"/sources/{created['id']}")
    assert get_res.status_code == 200
    assert get_res.json()["note"] == "updated note"

    # Default list query params work without specifying search/sorting/limit/offset
    list_res = client.get("/sources")
    assert list_res.status_code == 200
    assert list_res.json()["totalItems"] == 1

    # Duplicate (platform, externalId) returns 409
    dup_res = client.post(
        "/sources",
        json={"platform": "douyin", "externalId": "EXT_123"},
    )
    assert dup_res.status_code == 409

    # Bulk delete
    del_res = client.request("DELETE", "/sources", json={"ids": [created["id"]]})
    assert del_res.status_code == 204

    # Deleting again returns 404
    del_again = client.request("DELETE", "/sources", json={"ids": [created["id"]]})
    assert del_again.status_code == 404


def test_source_rejects_blank_external_id(client: TestClient):
    res = client.post(
        "/sources",
        json={"platform": "youtube", "externalId": "   "},
    )
    assert res.status_code == 422


def test_patch_missing_source_returns_source_not_found_first(client: TestClient):
    res = client.patch(
        f"/sources/{uuid4()}",
        json={"systemId": str(uuid4())},
    )
    assert res.status_code == 404
    assert res.json()["detail"] == "Source not found"


def test_source_search_follows_system_rename_and_survives_system_delete(
    client: TestClient,
):
    system = client.post("/systems", json={"name": "Alpha"}).json()
    source = client.post(
        "/sources",
        json={
            "systemId": system["id"],
            "platform": "tiktok",
            "externalId": "tt_1",
        },
    ).json()

    # Rename system Alpha -> Beta
    rename_res = client.patch(f"/systems/{system['id']}", json={"name": "Beta"})
    assert rename_res.status_code == 200

    # Searching for Beta finds the source; Alpha does not
    beta_res = client.get("/sources", params={"search": "Beta"})
    assert beta_res.status_code == 200
    assert beta_res.json()["totalItems"] == 1
    assert beta_res.json()["pageItems"][0]["id"] == source["id"]

    alpha_res = client.get("/sources", params={"search": "Alpha"})
    assert alpha_res.status_code == 200
    assert alpha_res.json()["totalItems"] == 0

    # Deleting system unassigns source (ON DELETE SET NULL) instead of deleting it
    del_sys = client.request("DELETE", "/systems", json={"ids": [system["id"]]})
    assert del_sys.status_code == 204

    get_src = client.get(f"/sources/{source['id']}")
    assert get_src.status_code == 200
    assert get_src.json()["systemId"] is None
    assert get_src.json()["systemName"] is None


def test_source_sorting_rejects_internal_or_invalid_columns(client: TestClient):
    res = client.get("/sources", params={"sorting": "searchText asc"})
    assert res.status_code == 422

    bad_expr = client.get("/sources", params={"sorting": "platform sideways"})
    assert bad_expr.status_code == 422
