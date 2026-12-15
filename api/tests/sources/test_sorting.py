from fastapi.testclient import TestClient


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
        assert res.status_code == 201, res.text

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


def test_sources_default_sorting_is_updated_at_desc(client: TestClient):
    for external_id in ["first", "second", "third"]:
        res = client.post(
            "/sources", json={"platform": "douyin", "externalId": external_id}
        )
        assert res.status_code == 201, res.text

    res = client.get(
        "/sources",
        params={"search": "", "sorting": "", "limit": 10, "offset": 0},
    )
    assert res.status_code == 200, res.text
    assert [row["externalId"] for row in res.json()["pageItems"]] == [
        "third",
        "second",
        "first",
    ]


def test_sources_sorting_rejects_search_text(client: TestClient):
    res = client.get(
        "/sources",
        params={"search": "", "sorting": "searchText asc", "limit": 10, "offset": 0},
    )
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "INVALID_SORTING_COLUMN"
