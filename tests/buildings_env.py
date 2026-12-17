"""Shared fixture for /api/buildings/ tests: tiny gdf, fake Niemann data, fake model builds, temp caches."""
import uuid

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from diskcache import Cache
from shapely.geometry import box

UID = str(uuid.uuid4())

# Square covering all fake buildings.
SQUARE = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]


class FakeBuilding:
    n_total_floor_area = 100.0
    bag_ground_floor_area = 50.0
    pp_ht_floor = 3.0
    pp_compactness_ratio = 1.5
    bag_area_walls_adiab = 0.0
    n_archetype = 21.0


# What the fake model predicts for a building without a cached baseline.
COMPUTED = {"heat": 10.0, "cool": 20.0, "elec": 70.0, "gas": 30.0, "co2": 50.0, "under": 0.0, "over": 60.0}


class BuildingsEnv:
    def __init__(self, main, tmp_path, monkeypatch):
        import baseline
        import util

        self.main = main
        self.idf_calls = []
        self.predict_calls = 0
        self.niemann = {}  # bag id -> dict of Niemann row values
        self.fail_ids = set()  # ids whose model build raises

        self.base = Cache(tmp_path / "prediction")
        self.broken = Cache(tmp_path / "broken")
        self.pure = Cache(tmp_path / "pure")
        monkeypatch.setattr(baseline, "baseline_cache", self.base)
        monkeypatch.setattr(main, "broken_buildings_cache", self.broken)
        monkeypatch.setattr(util, "pure_building_cache", self.pure)
        monkeypatch.setattr(util, "get_niemann", self._get_niemann)
        monkeypatch.setattr(baseline, "function_make_input_vector_and_predict", self._predict)
        self.set_get_idf = lambda f: [monkeypatch.setattr(m, "get_initialized_idf", f) for m in (main, util, baseline)]
        self.set_get_idf(self._get_idf)
        self._monkeypatch = monkeypatch

    def _get_niemann(self, idx):
        data = self.niemann.get(int(idx), {})
        row = {"Nieman Typologie": 1.0, "Gebruiksdoel": "woonfunctie"} | data
        return pd.Series(row)

    def _predict(self, idf, building, records):
        self.predict_calls += 1
        return [{"heating_dem_m2": 10.0, "cooling_dem_m2": 20.0, "heating_gas_m2": 30.0, "heating_elec_m2": 30.0,
                 "cooling_elec_m2": 40.0, "carbon emissions": 50.0, "avg_underheat_hours": 0.0, "avg_overheat_hours": 60.0}]

    def _get_idf(self, bag_id):
        self.idf_calls.append(int(bag_id))
        if int(bag_id) in self.fail_ids:
            raise RuntimeError("cannot build")
        return (None, FakeBuilding(), None)

    def set_gdf(self, ids):
        geoms = [box(0.1 + 0.05 * i, 0.1, 0.12 + 0.05 * i, 0.12) for i in range(len(ids))]
        gdf = gpd.GeoDataFrame({"name": [f"b{i}" for i in ids]}, geometry=geoms, index=pd.Index(ids, name="identifica"), crs="EPSG:4326")
        self._monkeypatch.setattr(self.main.app.state, "gdf", gdf, raising=False)
        return gdf


@pytest.fixture
def benv(main_mod, tmp_path_factory, monkeypatch):
    env = BuildingsEnv(main_mod, tmp_path_factory.mktemp("bcaches"), monkeypatch)
    yield env
    for c in (env.base, env.broken, env.pure):
        c.close()
