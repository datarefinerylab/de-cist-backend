"""Builds and caches the model and baseline prediction of every building in the data folder."""
import argparse
import time
import warnings

from joblib import Parallel, delayed
from tqdm import tqdm
from tqdm_joblib import tqdm_joblib

from baseline import get_baseline
from dataloader import load_data
from util import (
    baseline_cache,
    broken_buildings_cache,
    get_building,
    is_modellable,
    is_network_error,
)

MAX_TRIES = 5
RETRY_DELAY = 3  # Seconds.


def precache(bag_id: int, redo_errored: bool = False) -> str:
    """Caches everything for one building. Returns what happened, for the summary."""
    def log(message):
        print(f"{bag_id:>16} |  {message}")

    if not is_modellable(bag_id):
        broken_buildings_cache.pop(bag_id)  # Older versions stored these as broken.
        return "not modellable"
    if bag_id in baseline_cache:
        return "already cached"
    if bag_id in broken_buildings_cache and not redo_errored:
        return "failed before, skipped"

    for _ in range(MAX_TRIES):
        try:
            get_building(bag_id)
            get_baseline(bag_id)
        except Exception as e:
            if is_network_error(e):
                log(f"[?] Could not reach 3DBAG ({type(e).__name__}: {e}), retrying in a bit...")
                time.sleep(RETRY_DELAY)
                continue
            log(f"[!] Could not process building: {type(e).__name__}: {e}")
            broken_buildings_cache[bag_id] = f"{type(e).__name__}: {e}"
            return "failed"
        broken_buildings_cache.pop(bag_id)
        return "cached"
    log(f"[!] Gave up after {MAX_TRIES} tries, run precache.py again later")
    return "3DBAG unreachable"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redo-errored", action="store_true", help="also retry buildings that failed before")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    ids = [int(i) for i in load_data().index]
    with tqdm_joblib(tqdm(desc="Precaching", total=len(ids))):
        results = Parallel(n_jobs=16, prefer="threads")(delayed(precache)(i, args.redo_errored) for i in ids)
    for result in sorted(set(results)):
        print(f"{result}: {results.count(result)}")


if __name__ == "__main__":
    main()
