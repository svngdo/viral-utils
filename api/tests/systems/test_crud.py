from uuid import uuid4

from fastapi.testclient import TestClient


def test_get_system_by_id_returns_system_or_404(client: TestClient):
    created = client.post(
        "/systems",
        json={"name": "Alpha", "description": "Desc"},
    )
    assert created.status_code == 201
    system_id = created.json()["id"]

    found = client.get(f"/systems/{system_id}")
    assert found.status_code == 200
    assert found.json()["id"] == system_id
    assert found.json()["name"] == "Alpha"

    missing = client.get(f"/systems/{uuid4()}")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "SYSTEM_NOT_FOUND"


def test_create_and_patch_system_conflict_returns_409(client: TestClient):
    first = client.post("/systems", json={"name": "UniqueSys"})
    assert first.status_code == 201

    # Case-insensitive duplicate on create
    dup_create = client.post("/systems", json={"name": "uniquesys"})
    assert dup_create.status_code == 409
    assert dup_create.json()["error"]["code"] == "SYSTEM_NAME_EXISTS"

    second = client.post("/systems", json={"name": "OtherSys"}).json()

    # Duplicate on patch
    dup_patch = client.patch(
        f"/systems/{second['id']}",
        json={"name": "UNIQUESYS"},
    )
    assert dup_patch.status_code == 409
    assert dup_patch.json()["error"]["code"] == "SYSTEM_NAME_EXISTS"


def test_delete_systems_cascades_sources_and_returns_404_when_none_found(
    client: TestClient,
):
    system = client.post("/systems", json={"name": "CascadeSys"}).json()
    source = client.post(
        "/sources",
        json={
            "systemId": system["id"],
            "platform": "youtube",
            "externalId": "UC_cascade",
        },
    ).json()

    delete_res = client.request("DELETE", "/systems", json={"ids": [system["id"]]})
    assert delete_res.status_code == 204

    assert client.get(f"/systems/{system['id']}").status_code == 404
    assert client.get(f"/sources/{source['id']}").status_code == 404

    delete_again = client.request("DELETE", "/systems", json={"ids": [system["id"]]})
    assert delete_again.status_code == 404
    assert delete_again.json()["error"]["code"] == "NO_SYSTEMS_FOUND"

    empty_delete = client.request("DELETE", "/systems", json={"ids": []})
    assert empty_delete.status_code == 422


def test_list_systems_uses_query_param_defaults_and_handles_out_of_range_offset(
    client: TestClient,
):
    client.post("/systems", json={"name": "Sys One"})
    client.post("/systems", json={"name": "Sys Two"})

    default_res = client.get("/systems")
    assert default_res.status_code == 200, default_res.text
    body = default_res.json()
    assert body["totalItems"] == 2
    assert len(body["pageItems"]) == 2

    past_end = client.get("/systems", params={"offset": 10})
    assert past_end.status_code == 200, past_end.text
    assert past_end.json() == {"pageItems": [], "totalItems": 2}
