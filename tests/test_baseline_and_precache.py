import pytest
from buildings_env import COMPUTED, SQUARE, UID, benv  # noqa: F401  (fixture)
from urllib.error import HTTPError


def http_error(code):
    return HTTPError("https://api.3dbag.nl", code, "error", {}, None)


@pytest.fixture
def pre(benv, monkeypatch):
    import precache

    monkeypatch.setattr(precache, "baseline_cache", benv.base)
    monkeypatch.setattr(precache, "broken_buildings_cache", benv.broken)
    monkeypatch.setattr(precache, "RETRY_DELAY", 0)
    return precache.precache


def failing(benv, errors):
    """Model builds that raise the given errors one by one, and then work."""
    errors, calls = list(errors), []

    def get_idf(bag_id):
        calls.append(bag_id)
        if errors:
            raise errors.pop(0)
        return benv._get_idf(bag_id)

    benv.set_get_idf(get_idf)
    return calls


def test_baseline_is_calculated_once_and_then_cached(benv):
    from baseline import get_baseline

    assert get_baseline(101) == COMPUTED
    assert get_baseline(101) == COMPUTED
    assert benv.predict_calls == 1


def test_precache_stores_building_and_baseline(benv, pre):
    assert pre(101) == "cached"
    assert benv.base[101] == COMPUTED
    assert 101 in benv.pure
    assert pre(101) == "already cached"


@pytest.mark.parametrize("error", [http_error(502), ConnectionResetError(), TimeoutError()])
def test_precache_retries_after_a_network_error(benv, pre, error):
    calls = failing(benv, [error])
    assert pre(101) == "cached"
    assert len(calls) > 1
    assert 101 not in benv.broken


def test_precache_gives_up_without_marking_the_building_broken(benv, pre):
    calls = failing(benv, [http_error(502)] * 99)
    assert pre(101) == "3DBAG unreachable"
    assert len(calls) == 5
    assert 101 not in benv.broken and 101 not in benv.base


def test_precache_marks_other_errors_as_broken_until_asked_to_redo(benv, pre):
    failing(benv, [KeyError("x")])
    assert pre(101) == "failed"
    assert benv.broken[101] == "KeyError: 'x'"
    assert pre(101) == "failed before, skipped"
    assert pre(101, redo_errored=True) == "cached"
    assert 101 not in benv.broken


def test_precache_forgets_buildings_wrongly_stored_as_broken(benv, pre):
    benv.niemann[101] = {"Nieman Typologie": float("nan")}
    benv.broken[101] = "KeyError: (6, 5, 1)"
    assert pre(101) == "not modellable"
    assert 101 not in benv.broken


def test_responses_are_objects_not_encoded_strings(client, benv):
    benv.set_gdf([101])
    body = {"buildings": [101], "r_package": {"name": None, "values": {}}, "r_active": []}
    responses = [
        client.post("/api/buildings/", params={"user_id": UID}, json={"coordinates": SQUARE}),
        client.post("/api/predict/", params={"user_id": UID}, json=body),
        client.get("/api/retrofits/", params={"user_id": UID}),
    ]
    for r in responses:
        assert r.status_code == 200
        assert r.headers["content-type"] == "application/json"
        assert isinstance(r.json(), dict)
    assert responses[0].json()["type"] == "FeatureCollection"


def test_overlapping_shapefiles_give_each_building_once(tmp_path):
    import geopandas as gpd
    from dataloader import load_data
    from shapely.geometry import Point

    for name, ids in {"a": ["1", "2"], "b": ["2", "3"]}.items():
        gpd.GeoDataFrame(
            {"identifica": [f"NL.IMBAG.Pand.059910000000000{i}" for i in ids]},
            geometry=[Point(92000, 437000).buffer(5)] * 2, crs="EPSG:28992",
        ).to_file(tmp_path / f"{name}.shp")
    gdf = load_data(tmp_path)
    assert sorted(gdf.index) == [599100000000001, 599100000000002, 599100000000003]
