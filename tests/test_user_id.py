import uuid

import pytest

BAD_IDS = ["../evil", "..", "abc", "prediction", "buildings", "", "1234", "a/b", "not-a-uuid"]

BUILDINGS_BODY = {"coordinates": [[0, 0], [0, 1], [1, 1]]}
PREDICT_BODY = {"buildings": [], "r_package": {"name": None, "values": {}}, "r_active": []}

ENDPOINTS = [
    ("get", "/api/hello", {}, {}),
    ("get", "/api/retrofits/", {}, {}),
    ("post", "/api/buildings/", BUILDINGS_BODY, {}),
    ("get", "/api/reset/", {}, {}),
    ("post", "/api/predict/", PREDICT_BODY, {}),
    ("get", "/api/idf/", {}, {"bag_id": 1}),
]


def call(client, method, path, body, extra, user_id):
    params = {"user_id": user_id, **extra}
    if method == "get":
        return client.get(path, params=params)
    return client.post(path, params=params, json=body)


@pytest.mark.parametrize("method,path,body,extra", ENDPOINTS)
@pytest.mark.parametrize("bad", BAD_IDS)
def test_non_uuid_rejected_without_folder(client, tmp_path, method, path, body, extra, bad):
    before = set(tmp_path.iterdir())
    r = call(client, method, path, body, extra, bad)
    assert r.status_code == 422, r.text
    assert "user_id" in r.text
    assert set(tmp_path.iterdir()) == before


def test_valid_uuid_works_and_creates_folder(client, tmp_path):
    uid = str(uuid.uuid4())
    r = client.get("/api/hello", params={"user_id": uid})
    assert r.status_code == 200
    assert r.json() == {"Hello": uid}
    assert (tmp_path / uid).is_dir()


def test_uuid_is_normalized_to_lowercase_canonical(client, tmp_path):
    uid = str(uuid.uuid4())
    r = client.get("/api/hello", params={"user_id": uid.upper()})
    assert r.status_code == 200
    assert r.json() == {"Hello": uid}
    assert [p.name for p in tmp_path.iterdir()] == [uid]


def test_reset_and_retrofits_with_valid_uuid(client):
    uid = str(uuid.uuid4())
    assert client.get("/api/retrofits/", params={"user_id": uid}).status_code == 200
    assert client.get("/api/reset/", params={"user_id": uid}).status_code == 200
