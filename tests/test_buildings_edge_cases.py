import json

import numpy as np
import pytest

from buildings_env import SQUARE, UID, benv  # noqa: F401  (fixture)


def post_buildings(client, **extra):
    r = client.post("/api/buildings/", params={"user_id": UID}, json={"coordinates": SQUARE, **extra})
    assert r.status_code == 200, r.text
    return {int(f["id"]): f["properties"] for f in json.loads(r.json() if r.text.startswith('"') else r.text)["features"]}


@pytest.mark.parametrize("bad", [np.nan, None, 12.0])
def test_non_string_gebruiksdoel_is_excluded_not_500(client, benv, bad):
    benv.set_gdf([101, 102])
    benv.niemann[102] = {"Gebruiksdoel": bad}

    feats = post_buildings(client)

    assert set(feats) == {101}
    assert 102 not in benv.idf_calls


def test_excluded_buildings_never_get_a_model_build(client, benv):
    benv.set_gdf([101, 102, 103, 104])
    benv.niemann[102] = {"Nieman Typologie": 10.0}  # non-residential Niemann type
    benv.niemann[103] = {"Gebruiksdoel": "kantoorfunctie"}  # non-residential use
    benv.niemann[104] = {"Gebruiksdoel": np.nan}  # unknown use

    feats = post_buildings(client)

    assert set(feats) == {101}
    assert benv.idf_calls == [101]
    assert 102 not in benv.broken and 103 not in benv.broken and 104 not in benv.broken


def test_square_id_zero_round_trips_in_buildings(client, benv):
    benv.set_gdf([101])

    feats = post_buildings(client, square_id=0)

    assert feats[101]["square_id"] == 0


def test_square_id_zero_is_cached_in_predict(client, main_mod, monkeypatch):
    monkeypatch.setattr(main_mod, "get_initialized_idf", lambda bag_id, n: (object(), object(), None))
    monkeypatch.setattr(main_mod, "create_init_record", lambda building: {})
    monkeypatch.setattr(main_mod, "function_make_input_vector_and_predict_over_time", lambda *a: [{
        "heating_dem_m2": 1.0, "cooling_dem_m2": 1.0, "heating_gas_m2": 1.0, "heating_elec_m2": 1.0,
        "cooling_elec_m2": 1.0, "carbon_emissions": 1.0, "avg_underheat_hours": 1.0, "avg_overheat_hours": 1.0,
    }])
    body = {
        "buildings": [101],
        "r_package": {"name": None, "values": {}},
        "r_active": [{"name": "retrofit_heat_pump", "retro_type": "heating"}],
        "square_id": 0,
    }

    r = client.post("/api/predict/", params={"user_id": UID}, json=body)

    assert r.status_code == 200, r.text
    assert json.loads(r.json())["101"]["square_id"] == 0
    assert main_mod.user_cache(UID)[101]["square_id"] == 0
