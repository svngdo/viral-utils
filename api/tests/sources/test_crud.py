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
    assert created.status_code == 201, created.text
    assert created.json()["url"] == expected_url
    assert "searchText" not in created.json()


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
        json={"platform": "douyin", "externalId": "ext_1", "note": "initial"},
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
        json={"platform": "tiktok", "externalId": "creator99", "note": "updated"},
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["note"] == "updated"
    assert patched.json()["url"] == "https://tiktok.com/@creator99"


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


def test_patch_source_preserves_omitted_fields_and_clears_explicit_null(
    client: TestClient,
):
    system = client.post("/systems", json={"name": "Sys A"}).json()
    created = client.post(
        "/sources",
        json={
            "systemId": system["id"],
            "platform": "douyin",
            "externalId": "ext_partial",
            "nameOriginal": "Orig",
            "nameTranslated": "Trans",
            "topic": "Tech",
            "niche": "AI",
            "note": "Initial note",
        },
    )
    assert created.status_code == 201
    source_id = created.json()["id"]

    # Partial update: only update note, all other fields should remain intact
    partial = client.patch(
        f"/sources/{source_id}",
        json={"note": "Updated note"},
    )
    assert partial.status_code == 200, partial.text
    body = partial.json()
    assert body["systemId"] == system["id"]
    assert body["systemName"] == "Sys A"
    assert body["platform"] == "douyin"
    assert body["externalId"] == "ext_partial"
    assert body["nameOriginal"] == "Orig"
    assert body["nameTranslated"] == "Trans"
    assert body["topic"] == "Tech"
    assert body["niche"] == "AI"
    assert body["note"] == "Updated note"

    # Explicit null clears nullable fields
    cleared = client.patch(
        f"/sources/{source_id}",
        json={"systemId": None, "note": None},
    )
    assert cleared.status_code == 200, cleared.text
    assert cleared.json()["systemId"] is None
    assert cleared.json()["systemName"] is None
    assert cleared.json()["note"] is None
    assert cleared.json()["topic"] == "Tech"

    # Explicit null for non-nullable required fields is rejected
    invalid = client.patch(
        f"/sources/{source_id}",
        json={"platform": None},
    )
    assert invalid.status_code == 422
