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
    n_archetype = 1


class BuildingsEnv:
    def __init__(self, main, tmp_path, monkeypatch):
        self.main = main
        self.idf_calls = []
        self.niemann = {}  # bag id -> dict of Niemann row values
        self.fail_ids = set()  # ids whose model build raises

        self.base = Cache(tmp_path / "prediction")
        self.broken = Cache(tmp_path / "broken")
        self.pure = Cache(tmp_path / "pure")
        monkeypatch.setattr(main, "base_prediction_cache", self.base)
        monkeypatch.setattr(main, "broken_buildings_cache", self.broken)
        monkeypatch.setattr(main, "pure_building_cache", self.pure)
        monkeypatch.setattr(main, "map_archetype", lambda a: 1)
        monkeypatch.setattr(main, "get_niemann", self._get_niemann)
        monkeypatch.setattr(main, "get_initialized_idf", self._get_idf)
        monkeypatch.setattr(main, "niemann_existence", self._existence())
        self._monkeypatch = monkeypatch

    def _existence(self):
        return _Everything()

    def _get_niemann(self, idx):
        data = self.niemann.get(int(idx), {})
        row = {"Nieman Typologie": 1.0, "Gebruiksdoel": "woonfunctie"} | data
        return pd.Series(row)

    def _get_idf(self, bag_id, n_sim):
        self.idf_calls.append(int(bag_id))
        if int(bag_id) in self.fail_ids:
            raise RuntimeError("cannot build")
        return (None, FakeBuilding(), None)

    def set_gdf(self, ids):
        geoms = [box(0.1 + 0.05 * i, 0.1, 0.12 + 0.05 * i, 0.12) for i in range(len(ids))]
        gdf = gpd.GeoDataFrame({"name": [f"b{i}" for i in ids]}, geometry=geoms, index=pd.Index(ids, name="identifica"), crs="EPSG:4326")
        self._monkeypatch.setattr(self.main.app.state, "gdf", gdf, raising=False)
        return gdf


class _Everything:
    """Stand-in for the niemann_existence set: every id has Niemann data."""

    def __and__(self, other):
        return set(other)

    __rand__ = __and__

    def __contains__(self, item):
        return True


@pytest.fixture
def benv(main_mod, tmp_path_factory, monkeypatch):
    env = BuildingsEnv(main_mod, tmp_path_factory.mktemp("bcaches"), monkeypatch)
    yield env
    for c in (env.base, env.broken, env.pure):
        c.close()
