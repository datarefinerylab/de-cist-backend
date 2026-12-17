"""Regression tests for #16: buildings that failed, or got the values of another building type, through code errors."""
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import numpy as np
import pandas as pd
import pytest
from buildings_env import SQUARE, UID, benv  # noqa: F401  (fixture)

TYPOLOGIES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 18, 19, 20, 21]


# --- baseline record -----------------------------------------------------------------------------

@pytest.mark.parametrize("typology", TYPOLOGIES)
def test_init_record_uses_values_of_the_buildings_own_typology(typology):
    from baseline import create_init_record
    from retrpred.src.INP_idf_functions.get_retrofit_data2 import get_initial_r_values

    record = create_init_record(SimpleNamespace(n_archetype=float(typology)))
    for component in ["inf_rate", "r_wall_ins", "r_floor_ins", "r_roof_ins", "u_window", "shgc"]:
        assert record[component] == get_initial_r_values(typology, component)
        assert record[component] is not None


def test_init_record_rejects_unknown_typology():
    from baseline import create_init_record

    with pytest.raises(ValueError, match="typology"):
        create_init_record(SimpleNamespace(n_archetype=0))


# --- which unit represents a building --------------------------------------------------------------

def units(*rows):
    return pd.DataFrame(rows, columns=["BAG Adres ID", "BAG Pand ID", "Gebruiksdoel", "Nieman Typologie"])


def test_home_above_a_shop_represents_the_building():
    from retrpred.src.niemann import select_representative_units

    res = select_representative_units(units(
        (1, "A", '["winkelfunctie"]', np.nan),
        (2, "A", '["woonfunctie"]', np.nan),
        (3, "A", '["woonfunctie"]', 3.0),
        (4, "A", '["woonfunctie"]', 2.0),
    ))
    assert res.loc["A", "BAG Adres ID"] == 3


def test_first_unit_is_kept_when_none_can_be_modelled():
    from retrpred.src.niemann import select_representative_units

    res = select_representative_units(units((1, "A", '["winkelfunctie"]', np.nan), (2, "A", np.nan, np.nan)))
    assert res.loc["A", "BAG Adres ID"] == 1
    assert len(res) == 1


# --- buildings from the last few years --------------------------------------------------------------

@pytest.mark.parametrize("year", [1900, 1990, 2019, 2020, 2021, 2022, 2024, 2025])
@pytest.mark.parametrize("label", ["A", 0])
def test_initial_distributions_are_complete_for_any_building_year(year, label):
    from retrpred.src.INP_idf_functions.dbn_functions2 import initial_prob_distributions_per_input
    from retrpred.src.INP_idf_functions.woon_functions_distr2 import initialize_probs

    probs = initialize_probs("./INP_transitions_initial_probs/20_7_2026_initial_probs.npz")
    for i, distribution in enumerate(initial_prob_distributions_per_input(year, label, 7.0, *probs)):
        assert np.sum(distribution) == pytest.approx(1, abs=1e-6), f"distribution {i}"


def test_spread_over_years_matches_the_definition():
    from retrpred.src.INP_idf_functions.woon_functions_distr2 import spread_over_years

    assert spread_over_years(7, 0.8, 0.2) == pytest.approx([0.4, 0.4, 0.04, 0.04, 0.04, 0.04, 0.04])
    assert spread_over_years(4, 0.8, 0.2) == pytest.approx([0.25] * 4)


def test_incomplete_distribution_is_an_error_not_a_missing_value():
    from retrpred.src.INP_idf_functions.dbn_functions2 import get_samples

    with pytest.raises(ValueError, match="year wall"):
        get_samples([{"year": 0, "value type": "year wall", "value": 1, "prob": 0.5}], 1)


# --- /api/buildings/ ---------------------------------------------------------------------------------

def post(client):
    r = client.post("/api/buildings/", params={"user_id": UID}, json={"coordinates": SQUARE})
    assert r.status_code == 200, r.text
    return r


@pytest.mark.parametrize("row", [{"Nieman Typologie": np.nan}, {"Nieman Typologie": 10.0},
                                 {"Gebruiksdoel": np.nan}, {"Gebruiksdoel": '["winkelfunctie"]'}])
def test_building_we_cannot_model_is_left_out_but_not_broken(client, benv, row):
    benv.set_gdf([101, 102])
    benv.niemann[101] = row
    r = post(client)
    assert set(benv.idf_calls) == {102}
    assert list(benv.broken) == []
    assert "102" in r.text and "101" not in r.text


@pytest.mark.parametrize("error", [URLError("no route"), HTTPError("u", 502, "Bad Gateway", {}, None), TimeoutError()])
def test_network_error_does_not_mark_a_building_as_broken(client, benv, error):
    benv.set_gdf([101])

    def fail(bag_id):
        raise error

    benv.set_get_idf(fail)
    post(client)
    assert list(benv.broken) == []
    benv.set_get_idf(benv._get_idf)
    assert "101" in post(client).text  # It is back as soon as 3DBAG is.


@pytest.mark.parametrize("error", [KeyError("x"), HTTPError("u", 404, "Not Found", {}, None), FileNotFoundError("x")])
def test_other_errors_do_mark_a_building_as_broken(client, benv, error):
    benv.set_gdf([101])

    def fail(bag_id):
        raise error

    benv.set_get_idf(fail)
    post(client)
    assert list(benv.broken) == [101]
