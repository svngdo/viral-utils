from fastapi.testclient import TestClient


def test_systems_name_sorting_handles_vietnamese_d(client: TestClient):
    items = [
        {"name": "Zeta", "description": "Z desc"},
        {"name": "Đào", "description": "Đ desc"},
        {"name": "Alpha", "description": "A desc"},
        {"name": "Dương", "description": None},
        {"name": "Echo", "description": "E desc"},
    ]
    for item in items:
        res = client.post("/systems", json=item)
        assert res.status_code == 200, res.text

    desc_res = client.get(
        "/systems",
        params={"search": "", "sorting": "name desc", "limit": 10, "offset": 0},
    )
    assert desc_res.status_code == 200
    assert [row["name"] for row in desc_res.json()["pageItems"]] == [
        "Zeta",
        "Echo",
        "Dương",
        "Đào",
        "Alpha",
    ]

    asc_res = client.get(
        "/systems",
        params={"search": "", "sorting": "name asc", "limit": 10, "offset": 0},
    )
    assert asc_res.status_code == 200
    assert [row["name"] for row in asc_res.json()["pageItems"]] == [
        "Alpha",
        "Đào",
        "Dương",
        "Echo",
        "Zeta",
    ]

    options_res = client.get("/systems/options")
    assert options_res.status_code == 200
    assert [row["name"] for row in options_res.json()] == [
        "Alpha",
        "Đào",
        "Dương",
        "Echo",
        "Zeta",
    ]


def test_systems_description_sorting_and_update_refreshes_sort_keys(client: TestClient):
    first = client.post("/systems", json={"name": "One", "description": "Đường"}).json()
    client.post("/systems", json={"name": "Two", "description": "Zebra"})
    client.post("/systems", json={"name": "Three", "description": None})

    desc_res = client.get(
        "/systems",
        params={"search": "", "sorting": "description desc", "limit": 10, "offset": 0},
    )
    assert desc_res.status_code == 200
    assert [row["name"] for row in desc_res.json()["pageItems"]] == [
        "Two",
        "One",
        "Three",
    ]

    patch_res = client.patch(
        f"/systems/{first['id']}",
        json={"name": "Đỉnh", "description": "Aaa"},
    )
    assert patch_res.status_code == 200

    res = client.get(
        "/systems",
        params={"search": "", "sorting": "name desc", "limit": 10, "offset": 0},
    )
    assert [row["name"] for row in res.json()["pageItems"]] == [
        "Two",
        "Three",
        "Đỉnh",
    ]


def test_systems_default_sorting_is_updated_at_desc(client: TestClient):
    first = client.post("/systems", json={"name": "First", "description": None}).json()
    client.post("/systems", json={"name": "Second", "description": None})
    client.post("/systems", json={"name": "Third", "description": None})

    res = client.get(
        "/systems",
        params={"search": "", "sorting": "", "limit": 10, "offset": 0},
    )
    assert res.status_code == 200
    assert [row["name"] for row in res.json()["pageItems"]] == [
        "Third",
        "Second",
        "First",
    ]

    patch_res = client.patch(
        f"/systems/{first['id']}",
        json={"name": "First", "description": "Updated"},
    )
    assert patch_res.status_code == 200

    res_after_update = client.get(
        "/systems",
        params={"search": "", "sorting": "", "limit": 10, "offset": 0},
    )
    assert res_after_update.status_code == 200
    assert [row["name"] for row in res_after_update.json()["pageItems"]] == [
        "First",
        "Third",
        "Second",
    ]
