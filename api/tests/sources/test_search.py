from fastapi.testclient import TestClient


def test_source_search_reflects_renamed_system(client: TestClient):
    system = client.post("/systems", json={"name": "Alpha", "description": None}).json()
    source = client.post(
        "/sources",
        json={
            "systemId": system["id"],
            "platform": "youtube",
            "externalId": "chan_1",
        },
    ).json()

    rename_res = client.patch(
        f"/systems/{system['id']}",
        json={"name": "Beta", "description": None},
    )
    assert rename_res.status_code == 200

    found_beta = client.get(
        "/sources",
        params={"search": "Beta", "sorting": "", "limit": 10, "offset": 0},
    )
    assert found_beta.status_code == 200
    assert found_beta.json()["totalItems"] == 1
    assert found_beta.json()["pageItems"][0]["id"] == source["id"]
    assert found_beta.json()["pageItems"][0]["systemName"] == "Beta"

    found_alpha = client.get(
        "/sources",
        params={"search": "Alpha", "sorting": "", "limit": 10, "offset": 0},
    )
    assert found_alpha.status_code == 200
    assert found_alpha.json()["totalItems"] == 0
