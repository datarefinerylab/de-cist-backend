from typing import Literal, Optional
from fastapi import FastAPI, Response
import geopandas as gpd
import json

from precache import create_init_record, default_cooling, default_heating
from pydantic import BaseModel, model_validator
from shapely import Polygon, convex_hull
from pathlib import Path
from diskcache import Cache

from retrpred.src.surr_function_make_input_vector_and_predict import function_make_input_vector_and_predict
from retrpred.src.surr_function_make_input_vector_and_predict_over_time import function_make_input_vector_and_predict_over_time
from retrpred.src.gen_function_make_geometry_idf_sample_initial import make_geometry_idf_sample_distr
from retrpred.src.niemann import nieman_data
from retrpred.src.INP_idf_functions.getdata_functions_building import getNieman_data
from retrpred.src.INP_idf_functions.woon_functions_distr2 import map_archetype
from geomeppy import IDF

import matplotlib.pyplot as plt
import io
import numpy as np

from dataloader import load_data
from contextlib import asynccontextmanager

from util import BigCache, cache_root, get_initialized_idf, get_niemann


# Models.
# Systems retrpred knows about. Heating/cooling system names become the record's `heating_system`/`cooling_system`
# (`"_".join(action.split("_")[1:])` in surr_function_make_input_vector_and_predict_over_time.py), which must match
# its one-hot columns heat_system_*/cool_system_* (gas_boiler, heat_pump, district_heating, no_heating / no_cooling, dx_airco).
HeatingRetrofitName = Literal['retrofit_no_heating', 'retrofit_gas_boiler', 'retrofit_heat_pump', 'retrofit_district_heating']
CoolingRetrofitName = Literal['retrofit_no_cooling', 'retrofit_dx_airco']

# Numeric passive components. These become `retrofit_<value>` and are parsed with float()/int() by retrpred.
PassiveComponent = Literal['wall', 'roof', 'floor', 'window', 'inf_rate']


class ActiveRetrofit(BaseModel):
    name: HeatingRetrofitName | CoolingRetrofitName
    retro_type: Literal['heating', 'cooling']
    params: None | dict[str, float] = None  # NOTE: Currently unused.

    @model_validator(mode='after')
    def check_name_matches_type(self):
        valid = HeatingRetrofitName if self.retro_type == 'heating' else CoolingRetrofitName
        if self.name not in valid.__args__:
            raise ValueError(f"name '{self.name}' is not a {self.retro_type} retrofit, expected one of {list(valid.__args__)}")
        return self


class PassiveRetrofit(BaseModel):
    name: str | None
    values: dict[PassiveComponent, float]


class BuildingsRequest(BaseModel):
    coordinates: list[tuple[float, float]]
    square_id: None | int = None

class PredictRequest(BaseModel):
    buildings: list[int]
    r_package: PassiveRetrofit
    r_active: list[ActiveRetrofit]
    square_id: None | int = None


# Setup app and data loader.
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.gdf = load_data()
    yield

app = FastAPI(lifespan=lifespan)



caches: dict[str, Cache] = {}

base_prediction_cache = BigCache(cache_root / 'prediction')
broken_buildings_cache = BigCache(cache_root / 'broken')
pure_building_cache = BigCache(cache_root / 'pure_buildings')
pred_existence = set(base_prediction_cache.iterkeys())
broken = set(broken_buildings_cache.iterkeys())

# Used for quickly checking whether niemann data exists for some building.
niemann_existence = {int(x.replace('"','')) for y in nieman_data['BAG Pand ID'].dropna().apply(lambda x : x[1:-1].split(',')) for x in y}

# Initialize IDD.
iddfile  = "C:/EnergyPlusV23-1-0/Energy+.idd"
IDF.setiddname(iddfile)

# TODO: Remove, also from get_idf and get_initialized_idf. Simply pass 1 to retrpred backend.
n_sim=1


# Retrieve user cache.
def user_cache(user_id: str):
    if user_id not in caches:
        caches[user_id] = Cache(cache_root / user_id)
    return caches[user_id]


@app.get("/api/hello")
def hello( user_id: str ):
    _ = user_cache(user_id)
    return {"Hello": user_id}


@app.get("/api/retrofits/")
def get_retrofitted_buildings(user_id: str):
    cache = user_cache(user_id)
    if cache:
        return json.dumps({k:cache[k] for k in cache if "retrofit" in cache[k]})
    return "{}"


@app.post("/api/buildings/")
def get_buildings(req: BuildingsRequest,  user_id: str):
    broken = set(broken_buildings_cache.iterkeys())
    # Use convex hull to deal with nonsensical shapes.
    indices: set[int] = {x for x in app.state.gdf.index[app.state.gdf.sindex.query(convex_hull(Polygon(req.coordinates)), predicate="intersects")]}
    indices &= niemann_existence
    indices -= broken
    print("Getting buildings...", indices)

    # Perform checks against Niemann data and exclude.
    exclude = set()
    for idx in indices:   
        building_data = get_niemann(idx)
        if building_data is not None:
            print(f"checking {idx}", building_data['Nieman Typologie'], np.array([9, 10, 11, 12]), building_data['Nieman Typologie'] in np.array([9, 10, 11, 12]) )
            if not np.isnan(building_data['Nieman Typologie']) and int(building_data['Nieman Typologie']) in [9, 10, 11, 12]:
                exclude.add(idx)
            if "woonfunctie" not in building_data['Gebruiksdoel']:
                exclude.add(idx)

    intersected: gpd.GeoDataFrame = app.state.gdf.loc[list(indices-exclude)]


    # Add predicted features:
    ucache = user_cache(user_id)
    for idx in indices:
        print(idx, type(idx))
        init: dict[str, float] = base_prediction_cache.get(idx, {})
        user: dict[str, float] = ucache.get(int(idx), {})
        if int(idx) not in pure_building_cache:
            try:
                pure_building_cache[int(idx)] = get_initialized_idf(int(idx), n_sim)[1]
                
            except Exception as e:
                print(f"Could not retrieve idf/building for '{idx}', marking as broken.")
                broken_buildings_cache[int(idx)] = f"{type(e).__name__}: {e}"
                broken.add(idx)
                continue
        building = pure_building_cache[idx]
        print("Loaded building", idx)

        # Add building-specific data
        intersected.loc[idx, "total_floor_area"] = building.n_total_floor_area
        intersected.loc[idx, "ground_floor_area"] = building.bag_ground_floor_area
        intersected.loc[idx, "pp_ht_floor"] = building.pp_ht_floor
        intersected.loc[idx, "compact_ratio"] = building.pp_compactness_ratio
        intersected.loc[idx, "adiab_wall_area"] = building.bag_area_walls_adiab
        intersected.loc[idx, "archetype"] = map_archetype(building.n_archetype)

        for attr in ['heat', 'cool', 'elec', 'gas', 'co2', 'under', 'over']:
            intersected.loc[idx, f"init_{attr}"] = init.get(attr, 0)
            intersected.loc[idx, f"pred_{attr}"] = user.get(attr, 0)

        if "retrofit" in user:
            intersected.loc[idx, "has_retrofit"] = True
            intersected.loc[idx, "retrofit_details"] = json.dumps(user["retrofit"])

        # NOTE: For some buildings this will change around, because they
        #       are on square boundaries. This is a non-issue for now.
        if req.square_id:
            intersected.loc[idx, "square_id"] = req.square_id



    return intersected.loc[list(indices-exclude-broken)].to_json()


@app.get("/api/reset/")
def reset_user(user_id: str):
    _ = user_cache(user_id).clear()


@app.post("/api/predict/")
def get_predictions(req: PredictRequest,  user_id: str):
    res = {}
    print("Setting up...")

    # Default to 1 year of simulation (first one is initial state, second year is the simulated year).
    building_lifetime = 2

    # Put together retrofit plan.
    components = ["wall", "roof", "floor", "window", "heating_system", "cooling_system", "inf_rate"]
    retrofit_plan: dict[str, list[str|float]] = {component: ["do_nothing"] * 2 for component in components}
    for k in req.r_package.values:
        retrofit_plan[k][1] = f"retrofit_{req.r_package.values[k]}"

        # NOTE: Temporary exception for retrpred, as it otherwise breaks..
        if k == "window":
            retrofit_plan[k][1] = f"retrofit_{int(req.r_package.values[k])}"


    for retrofit in req.r_active:
        system = f"{retrofit.retro_type}_system"
        retrofit_plan[system][1] = retrofit.name
        print("setting", system, "to", retrofit.name)

        # NOTE: Currently these params get hardcoded to specific values during precaching.
        # if retrofit.params:
        #     for k in retrofit.params:
        #         retrofit_plan[k][1] = retrofit.params[k]


    cache = user_cache(user_id)
    for bag_id in req.buildings:
        if req.r_package.name !=  None or req.r_active:
            print("Getting IDF")
            (idf, building, records_init_singleb) = get_initialized_idf(bag_id, n_sim)
            
            init_rec  = [create_init_record(building)]

            print("INITIAL STATE:")
            print(init_rec)
            print("RETROFIT TO APPLY:")
            print(retrofit_plan)

            print("Predicting...")
            rec = function_make_input_vector_and_predict_over_time(idf, building, init_rec, building_lifetime, retrofit_plan)[-1]
            # print("OUTPUT:", recs)
            print("Prediction finished!")
            # recs = function_make_input_vector_and_predict(idf, building, records_init_singleb)[0]  # For now, just take the first.
            heating = rec['heating_dem_m2']
            cooling = rec['cooling_dem_m2']
            gas = rec["heating_gas_m2"]
            elec = rec["heating_elec_m2"] + rec["cooling_elec_m2"]
            co2 = rec["carbon_emissions"]
            under = rec["avg_underheat_hours"]
            over = rec["avg_overheat_hours"]

            original: dict[str, float] | None = base_prediction_cache.get(bag_id, None)

            preds: dict = {"heat": heating, "cool":cooling, "elec": elec,"gas": gas,"co2": co2, "under": under, "over": over}
            print("Predicted:", preds)
        else:
            preds: dict = {}
        
        retr = {}
        meta = {}

        if req.r_package.name !=  None or req.r_active:
            retr = {"retrofit" : {"passive": req.r_package.model_dump(), "active": [x.model_dump() for x in req.r_active]}}
            if req.square_id:
                meta["square_id"] = req.square_id
        cache[bag_id] = preds | retr | meta
        res[bag_id] = preds | retr | meta

    return json.dumps(res)


@app.get("/api/idf/")
def get_idf_image(user_id: str, bag_id: int):
    (idf, building, records_init_singleb) = get_initialized_idf(bag_id, n_sim)
    idf.view_model(test=True)

    f = io.BytesIO()
    plt.xlabel("(m)")
    plt.ylabel("(m)")
    plt.gcf().savefig(f, format = 'png')
    f.seek(0)
    return Response(content=f.read(), media_type="image/png")
