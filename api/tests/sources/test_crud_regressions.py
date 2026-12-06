from uuid import uuid4

from fastapi.testclient import TestClient


def test_patch_source_preserves_omitted_url(client: TestClient):
    created = client.post(
        "/sources",
        json={
            "platform": "douyin",
            "externalId": "ext_url_keep",
            "url": "https://douyin.com/user/ext_url_keep",
            "note": "initial",
        },
    )
    assert created.status_code == 200, created.text
    source = created.json()
    assert source["url"] == "https://douyin.com/user/ext_url_keep"
    assert "searchText" not in source

    patched = client.patch(
        f"/sources/{source['id']}",
        json={
            "platform": "douyin",
            "externalId": "ext_url_keep",
            "note": "updated",
        },
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["note"] == "updated"
    assert patched.json()["url"] == "https://douyin.com/user/ext_url_keep"


def test_source_search_reflects_renamed_system(client: TestClient):
    sys_res = client.post("/systems", json={"name": "Alpha", "description": None})
    assert sys_res.status_code == 200
    system = sys_res.json()
    assert "searchText" not in system

    src_res = client.post(
        "/sources",
        json={
            "systemId": system["id"],
            "platform": "youtube",
            "externalId": "chan_1",
        },
    )
    assert src_res.status_code == 200

    rename_res = client.patch(
        f"/systems/{system['id']}",
        json={"name": "Beta", "description": None},
    )
    assert rename_res.status_code == 200

    found_beta = client.get("/sources", params={"search": "Beta"})
    assert found_beta.status_code == 200
    assert found_beta.json()["totalItems"] == 1
    assert found_beta.json()["pageItems"][0]["systemName"] == "Beta"

    found_alpha = client.get("/sources", params={"search": "Alpha"})
    assert found_alpha.status_code == 200
    assert found_alpha.json()["totalItems"] == 0


def test_source_validation_rejects_empty_external_id_and_bad_url(client: TestClient):
    empty_ext = client.post(
        "/sources",
        json={"platform": "tiktok", "externalId": "   "},
    )
    assert empty_ext.status_code == 422

    bad_url = client.post(
        "/sources",
        json={
            "platform": "tiktok",
            "externalId": "valid_id",
            "url": "javascript:alert(1)",
        },
    )
    assert bad_url.status_code == 422


def test_sorting_rejects_internal_search_text_column(client: TestClient):
    res_sys = client.get("/systems", params={"sorting": "searchText asc"})
    assert res_sys.status_code == 422

    res_src = client.get("/sources", params={"sorting": "searchText asc"})
    assert res_src.status_code == 422


def test_patch_nonexistent_source_returns_source_not_found(client: TestClient):
    res = client.patch(
        f"/sources/{uuid4()}",
        json={"systemId": str(uuid4()), "note": "x"},
    )
    assert res.status_code == 404
    assert res.json()["detail"] == "Source not found"
