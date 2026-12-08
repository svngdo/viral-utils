from uuid import uuid4

import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize(
    ("platform", "external_id", "expected_url"),
    [
        ("douyin", "sec_uid_123", "https://douyin.com/user/sec_uid_123"),
        ("facebook", "fb_page_123", "https://facebook.com/fb_page_123"),
        ("youtube", "UC123456", "https://youtube.com/channel/UC123456"),
        ("tiktok", "creator1", "https://tiktok.com/@creator1"),
    ],
)
def test_source_url_is_computed_from_platform_and_external_id(
    client: TestClient,
    platform: str,
    external_id: str,
    expected_url: str,
):
    created = client.post(
        "/sources",
        json={"platform": platform, "externalId": external_id},
    )
    assert created.status_code == 200, created.text
    assert created.json()["url"] == expected_url


def test_source_url_is_read_only_and_updates_with_platform_or_external_id(
    client: TestClient,
):
    rejected_create = client.post(
        "/sources",
        json={
            "platform": "douyin",
            "externalId": "ext_1",
            "url": "https://evil.example/custom",
        },
    )
    assert rejected_create.status_code == 422

    created = client.post(
        "/sources",
        json={"platform": "douyin", "externalId": "ext_1", "note": "old"},
    ).json()
    assert created["url"] == "https://douyin.com/user/ext_1"

    rejected_patch = client.patch(
        f"/sources/{created['id']}",
        json={
            "platform": "douyin",
            "externalId": "ext_1",
            "url": "https://evil.example/custom",
        },
    )
    assert rejected_patch.status_code == 422

    patched = client.patch(
        f"/sources/{created['id']}",
        json={"platform": "tiktok", "externalId": "creator99", "note": "new"},
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["url"] == "https://tiktok.com/@creator99"
    assert patched.json()["note"] == "new"


def test_source_search_reflects_renamed_system(client: TestClient):
    system = client.post("/systems", json={"name": "Alpha"}).json()
    source = client.post(
        "/sources",
        json={"systemId": system["id"], "platform": "tiktok", "externalId": "tt_1"},
    ).json()

    rename_res = client.patch(f"/systems/{system['id']}", json={"name": "Beta"})
    assert rename_res.status_code == 200

    beta = client.get(
        "/sources", params={"search": "Beta", "sorting": "", "limit": 10, "offset": 0}
    ).json()
    assert beta["totalItems"] == 1
    assert beta["pageItems"][0]["id"] == source["id"]

    alpha = client.get(
        "/sources", params={"search": "Alpha", "sorting": "", "limit": 10, "offset": 0}
    ).json()
    assert alpha["totalItems"] == 0


def test_create_source_rejects_blank_external_id(client: TestClient):
    res = client.post("/sources", json={"platform": "youtube", "externalId": "   "})
    assert res.status_code == 422


def test_patch_missing_source_returns_source_not_found(client: TestClient):
    res = client.patch(
        f"/sources/{uuid4()}",
        json={"systemId": str(uuid4()), "platform": "douyin", "externalId": "ext_1"},
    )
    assert res.status_code == 404
    assert res.json() == {
        "error": {
            "code": "SOURCE_NOT_FOUND",
            "message": "Source not found",
        }
    }
