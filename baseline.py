"""The baseline prediction of a building: its energy use and comfort before any retrofit."""
from retrpred.src.INP_idf_functions.get_retrofit_data2 import get_initial_r_values
from retrpred.src.surr_function_make_input_vector_and_predict import (
    function_make_input_vector_and_predict,
)
from util import baseline_cache, get_initialized_idf

default_cooling = {"cooling_system":"no_cooling", "dx_cop": 4}
default_heating = {"heating_system": "gas_boiler", "boiler_eff": 0.95, "hp_cop": 5}

def create_init_record(building):
    init_rec = {}
    # NOTE: These tables are keyed by the Nieman typology (2-21), not by the grouped archetype of `map_archetype` (1-6).
    for component in ["inf_rate","r_wall_ins","r_floor_ins","r_roof_ins","u_window","shgc"]:
        init_rec[component] = get_initial_r_values(building.n_archetype, component)
        if init_rec[component] is None:
            raise ValueError(f"No initial {component} for Nieman typology {building.n_archetype}")

    init_rec |= default_cooling
    init_rec |= default_heating
    init_rec["sim"] = 0 

    # r_*** == r_***_ins
    init_rec["r_wall"] = init_rec["r_wall_ins"]
    init_rec["r_floor"] = init_rec["r_floor_ins"]
    init_rec["r_roof"] = init_rec["r_roof_ins"]

    # All ageing to 1 
    init_rec["ageing_wall"] = 0.9999
    init_rec["ageing_floor"] = 0.9999
    init_rec["ageing_roof"] = 0.9999

    # All years to 0
    init_rec["year_wall"] = 0
    init_rec["year_floor"] = 0
    init_rec["year_window"] = 0
    init_rec["year_roof"] = 0
    init_rec["year_gas_boiler"] = 0
    init_rec["year_heat_pump"] = 0
    init_rec["year_airco"] = 0

    init_rec["u_glazing_type"] = 2
    return init_rec


def get_baseline(bag_id: int) -> dict[str, float]:
    """The baseline prediction of a building, calculated on first use and cached after that."""
    baseline = baseline_cache.get(bag_id)
    if baseline is None:
        idf, building, _ = get_initialized_idf(bag_id)
        rec = function_make_input_vector_and_predict(idf, building, [create_init_record(building)])[0]
        baseline = {
            "heat": rec["heating_dem_m2"],
            "cool": rec["cooling_dem_m2"],
            "elec": rec["heating_elec_m2"] + rec["cooling_elec_m2"],
            "gas": rec["heating_gas_m2"],
            "co2": rec["carbon emissions"],
            "under": rec["avg_underheat_hours"],
            "over": rec["avg_overheat_hours"],
        }
        baseline_cache[bag_id] = baseline
    return baseline
