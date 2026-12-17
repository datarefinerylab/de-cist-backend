from buildings_env import COMPUTED, SQUARE, UID, benv  # noqa: F401  (fixture)

PRED = {"heat": 1.5, "cool": 2.5, "elec": 3.5, "gas": 4.5, "co2": 5.5, "under": 6.5, "over": 7.5}
ATTRS = list(PRED)


def get_features(client):
    r = client.post("/api/buildings/", params={"user_id": UID}, json={"coordinates": SQUARE})
    assert r.status_code == 200, r.text
    return {int(f["id"]): f["properties"] for f in r.json()["features"]}


def test_missing_values_are_null_and_present_values_are_numbers(client, benv, main_mod):
    benv.set_gdf([101, 102, 103])
    benv.base[101] = PRED  # baseline only
    benv.base[102] = PRED  # baseline + user retrofit
    main_mod.user_cache(UID)[102] = {k: v + 1 for k, v in PRED.items()}
    # 103: nothing cached, so its baseline is calculated on the spot.

    feats = get_features(client)

    for a in ATTRS:
        assert feats[101][f"init_{a}"] == PRED[a]
        assert feats[101][f"pred_{a}"] is None
        assert feats[102][f"init_{a}"] == PRED[a]
        assert feats[102][f"pred_{a}"] == PRED[a] + 1
        assert feats[103][f"init_{a}"] == COMPUTED[a]
        assert feats[103][f"pred_{a}"] is None
