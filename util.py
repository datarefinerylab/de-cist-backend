import os
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError

import pandas as pd
from diskcache import Cache
from geomeppy import IDF

from retrpred.src.gen_function_make_geometry_idf_sample_initial import (
    make_geometry_idf_sample_distr,
)
from retrpred.src.ep_function_make_enriched_idf import make_enriched_idf
from retrpred.src.niemann import get_representative_unit



class BigCache(Cache):
    def __init__(self, directory=None, **settings):
        settings.setdefault("size_limit", 50 * 1024**3) # 50 GB ceiling
        settings.setdefault("disk_min_file_size", 1024**2) # Keep entries < 1 MB inside cache.db
        super().__init__(directory, **settings)


DEFAULT_IDD = "C:/EnergyPlusV23-1-0/Energy+.idd"


def get_idd_path() -> str:
    """Path to the EnergyPlus IDD file: $ENERGYPLUS_IDD, or the default Windows install location."""
    path = os.environ.get("ENERGYPLUS_IDD", DEFAULT_IDD)
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"EnergyPlus IDD file not found at '{path}'. "
            "Set the ENERGYPLUS_IDD environment variable to the path of your Energy+.idd."
        )
    return path


# Where all caches live: $DE_CIST_CACHE, or ~/de-cist.
cache_root = Path(os.environ.get("DE_CIST_CACHE", "~/de-cist")).expanduser()
cache_root.mkdir(exist_ok=True, parents=True)
building_cache = BigCache(cache_root / 'buildings')
pure_building_cache = BigCache(cache_root / 'pure_buildings')
broken_buildings_cache = BigCache(cache_root / 'broken')
# Rename this folder whenever the model or its inputs change, so old results are not reused.
# 'prediction' held results based on the wrong archetype's insulation and infiltration values (#16).
baseline_cache = BigCache(cache_root / 'prediction_v2')

IDF.setiddname(get_idd_path())



def is_network_error(e: Exception) -> bool:
    """Whether fetching from 3DBAG failed in a way that says nothing about the building, so a retry may work."""
    if isinstance(e, HTTPError):
        return e.code == 429 or e.code >= 500
    return isinstance(e, (URLError, ConnectionError, TimeoutError, HTTPException))


def get_niemann(bag_id: int):
    return get_representative_unit(f'["{bag_id:0>16}"]')


GALLERY_TYPOLOGIES = [9, 10, 11, 12]


def is_modellable(bag_id: int) -> bool:
    """Whether we can model the building: a home with a Nieman typology, other than a gallery flat."""
    unit = get_niemann(bag_id)
    return (
        unit is not None
        and pd.notna(unit['Nieman Typologie'])
        and int(unit['Nieman Typologie']) not in GALLERY_TYPOLOGIES
        and isinstance(unit['Gebruiksdoel'], str)
        and 'woonfunctie' in unit['Gebruiksdoel']
    )


@building_cache.memoize()
def get_idf(bag_id: int):
    (idf, building, records_init_singleb) = make_geometry_idf_sample_distr(f'["{bag_id:0>16}"]', 1)  # 1 simulation
    idf = make_enriched_idf(idf, building, records_init_singleb)
    pure_building_cache[bag_id] = building
    return (idf, building, records_init_singleb)


def get_initialized_idf(bag_id: int):
    (idf, building, records_init_singleb) = get_idf(bag_id)
    idf.read()  # NOTE: This is needed for geomeppy to properly maintain its epp indices, since these are class attributes.
    return (idf, building, records_init_singleb)


def get_building(bag_id: int):
    """Only the building data. Much faster than `get_initialized_idf` when the IDF itself is not needed."""
    if bag_id not in pure_building_cache:
        pure_building_cache[bag_id] = get_initialized_idf(bag_id)[1]
    return pure_building_cache[bag_id]
