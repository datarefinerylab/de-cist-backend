import json

import pytest


@pytest.fixture
def predict_client(client, main_mod, monkeypatch):
    """Client where the heavy model code is faked; records the retrofit plan it was given."""
    calls = []

    class FakeBuilding:
        pass

    monkeypatch.setattr(main_mod, "get_initialized_idf", lambda bag_id, n: (object(), FakeBuilding(), None))
    monkeypatch.setattr(main_mod, "create_init_record", lambda building: {})

    def fake_predict(idf, building, init_rec, lifetime, plan):
        calls.append(plan)
        return [{
            "heating_dem_m2": 1.0, "cooling_dem_m2": 1.0, "heating_gas_m2": 1.0,
            "heating_elec_m2": 1.0, "cooling_elec_m2": 1.0, "carbon_emissions": 1.0,
            "avg_underheat_hours": 1.0, "avg_overheat_hours": 1.0,
        }]

    monkeypatch.setattr(main_mod, "function_make_input_vector_and_predict_over_time", fake_predict)
    client.calls = calls
    return client


UID = "3f2b1c7e-8a4d-4c1e-9b7a-2d6f5e0a1b34"


def post(client, body):
    return client.post("/api/predict/", params={"user_id": UID}, json=body)


def body(values=None, active=(), name="shallow"):
    return {"buildings": [1], "r_package": {"name": name, "values": values or {}}, "r_active": list(active)}


# Exact payloads the visualizer (IndexPage.vue, retrofits / activeCoolingRetrofits / activeHeatingRetrofits) can send.
FRONTEND_PASSIVE = [
    (None, {}),
    ("shallow", {"wall": 3.9, "roof": 4.2, "floor": 3.1, "window": 2}),
    ("deep_limited_inf", {"wall": 6.2, "roof": 8.3, "floor": 5.7, "window": 3, "inf_rate": 0.0004}),
    ("deep", {"wall": 6.2, "roof": 8.3, "floor": 5.7, "window": 3}),
]
FRONTEND_ACTIVE = [
    {"name": "retrofit_no_cooling", "retro_type": "cooling"},
    {"name": "retrofit_dx_airco", "retro_type": "cooling", "params": {"dx_cop": 4}},
    {"name": "retrofit_no_heating", "retro_type": "heating"},
    {"name": "retrofit_gas_boiler", "retro_type": "heating", "params": {"boiler_eff": 0.95}},
    {"name": "retrofit_heat_pump", "retro_type": "heating", "params": {"hp_cop": 5}},
    {"name": "retrofit_district_heating", "retro_type": "heating"},
]


@pytest.mark.parametrize("name,values", FRONTEND_PASSIVE)
def test_frontend_passive_payloads_accepted(predict_client, name, values):
    r = post(predict_client, body(values, name=name))
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("active", FRONTEND_ACTIVE, ids=lambda a: a["name"])
def test_frontend_active_payloads_accepted(predict_client, active):
    r = post(predict_client, body(active=[active]))
    assert r.status_code == 200, r.text
    plan = predict_client.calls[-1]
    assert plan[f"{active['retro_type']}_system"][1] == active["name"]


def test_frontend_combined_payload_accepted(predict_client):
    r = post(predict_client, body(FRONTEND_PASSIVE[2][1], FRONTEND_ACTIVE[1::2][:2], "deep_limited_inf"))
    assert r.status_code == 200, r.text
    assert set(json.loads(r.json())) == {"1"}


def test_unknown_active_name_is_422_naming_field(predict_client):
    r = post(predict_client, body(active=[{"name": "heat_pump", "retro_type": "heating"}]))
    assert r.status_code == 422, r.text
    assert "r_active" in json.dumps(r.json()["detail"][0]["loc"])
    assert "name" in r.json()["detail"][0]["loc"]
    assert predict_client.calls == []


@pytest.mark.parametrize("name,retro_type", [
    ("retrofit_heat_pump", "cooling"),
    ("retrofit_dx_airco", "heating"),
])
def test_name_must_match_retro_type(predict_client, name, retro_type):
    r = post(predict_client, body(active=[{"name": name, "retro_type": retro_type}]))
    assert r.status_code == 422, r.text
    assert predict_client.calls == []


@pytest.mark.parametrize("key", ["insulation", "heating_system", "cooling_system", "Wall", ""])
def test_unknown_package_key_is_422_not_500(predict_client, key):
    r = post(predict_client, body({key: 1}))
    assert r.status_code == 422, r.text
    assert "values" in r.text
    assert predict_client.calls == []
