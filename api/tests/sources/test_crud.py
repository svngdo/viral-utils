import sqlite3
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from src.sources import service as sources_service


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


def test_get_source_by_id_returns_source_or_404(client: TestClient):
    created = client.post(
        "/sources",
        json={"platform": "youtube", "externalId": "UC_get_1"},
    ).json()

    found = client.get(f"/sources/{created['id']}")
    assert found.status_code == 200
    assert found.json()["id"] == created["id"]
    assert found.json()["externalId"] == "UC_get_1"

    missing = client.get(f"/sources/{uuid4()}")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "SOURCE_NOT_FOUND"


def test_create_and_patch_source_conflict_returns_409(client: TestClient):
    first = client.post(
        "/sources",
        json={"platform": "douyin", "externalId": "Unique_Ext"},
    )
    assert first.status_code == 201

    # Case-insensitive duplicate on create
    dup_create = client.post(
        "/sources",
        json={"platform": "douyin", "externalId": "unique_ext"},
    )
    assert dup_create.status_code == 409
    assert dup_create.json()["error"]["code"] == "SOURCE_EXTERNAL_ID_EXISTS"

    second = client.post(
        "/sources",
        json={"platform": "douyin", "externalId": "other_ext"},
    ).json()

    # Duplicate on patch
    dup_patch = client.patch(
        f"/sources/{second['id']}",
        json={"externalId": "UNIQUE_EXT"},
    )
    assert dup_patch.status_code == 409
    assert dup_patch.json()["error"]["code"] == "SOURCE_EXTERNAL_ID_EXISTS"


def test_create_and_patch_source_with_missing_system_id_returns_404(
    client: TestClient,
):
    missing_system_id = str(uuid4())

    create_res = client.post(
        "/sources",
        json={
            "systemId": missing_system_id,
            "platform": "tiktok",
            "externalId": "creator_missing_sys",
        },
    )
    assert create_res.status_code == 404
    assert create_res.json()["error"]["code"] == "SYSTEM_NOT_FOUND"

    created = client.post(
        "/sources",
        json={"platform": "tiktok", "externalId": "creator_ok"},
    ).json()

    patch_res = client.patch(
        f"/sources/{created['id']}",
        json={"systemId": missing_system_id},
    )
    assert patch_res.status_code == 404
    assert patch_res.json()["error"]["code"] == "SYSTEM_NOT_FOUND"


def test_delete_sources_succeeds_and_returns_404_when_none_found(client: TestClient):
    created = client.post(
        "/sources",
        json={"platform": "facebook", "externalId": "fb_del_1"},
    ).json()

    delete_res = client.request("DELETE", "/sources", json={"ids": [created["id"]]})
    assert delete_res.status_code == 204

    get_after = client.get(f"/sources/{created['id']}")
    assert get_after.status_code == 404

    delete_again = client.request("DELETE", "/sources", json={"ids": [created["id"]]})
    assert delete_again.status_code == 404
    assert delete_again.json()["error"]["code"] == "NO_SOURCES_FOUND"

    empty_delete = client.request("DELETE", "/sources", json={"ids": []})
    assert empty_delete.status_code == 422


def test_list_sources_uses_query_param_defaults_and_handles_out_of_range_offset(
    client: TestClient,
):
    client.post(
        "/sources",
        json={"platform": "youtube", "externalId": "UC_default_1"},
    )
    client.post(
        "/sources",
        json={"platform": "tiktok", "externalId": "tt_default_2"},
    )

    default_res = client.get("/sources")
    assert default_res.status_code == 200, default_res.text
    body = default_res.json()
    assert body["totalItems"] == 2
    assert len(body["pageItems"]) == 2

    past_end = client.get("/sources", params={"offset": 10})
    assert past_end.status_code == 200, past_end.text
    assert past_end.json() == {"pageItems": [], "totalItems": 2}


def test_source_url_percent_encodes_external_id(client: TestClient):
    created = client.post(
        "/sources",
        json={"platform": "tiktok", "externalId": "user/name?a=1#frag"},
    )
    assert created.status_code == 201, created.text
    assert created.json()["url"] == "https://tiktok.com/@user%2Fname%3Fa%3D1%23frag"


def test_source_create_and_patch_fk_violation_returns_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    fk_error = IntegrityError(
        "INSERT",
        {},
        SimpleNamespace(sqlite_errorcode=sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY),
    )

    async def raise_fk(*args, **kwargs):
        raise fk_error

    monkeypatch.setattr(sources_service, "create_source", raise_fk)
    create_res = client.post(
        "/sources",
        json={
            "systemId": str(uuid4()),
            "platform": "youtube",
            "externalId": "UC_fk_race",
        },
    )
    assert create_res.status_code == 404
    assert create_res.json()["error"]["code"] == "SYSTEM_NOT_FOUND"

    monkeypatch.setattr(sources_service, "update_source", raise_fk)
    patch_res = client.patch(
        f"/sources/{uuid4()}",
        json={"systemId": str(uuid4())},
    )
    assert patch_res.status_code == 404
    assert patch_res.json()["error"]["code"] == "SYSTEM_NOT_FOUND"
