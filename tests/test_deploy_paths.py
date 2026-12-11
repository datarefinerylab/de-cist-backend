import os
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parent.parent


def write_shp(path, crs, x=4.5, y=51.9):
    gdf = gpd.GeoDataFrame({"identifica": ["NL.IMBAG.Pand.0599100000000001"]}, geometry=[Point(x, y).buffer(0.0001)], crs=crs)
    gdf.to_file(path)


def run_python(code, env_extra, cwd=ROOT):
    env = {k: v for k, v in os.environ.items() if k != "ENERGYPLUS_IDD"} | env_extra
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True)


# --- data path and CRS ---------------------------------------------------------------------------

def test_no_shapefiles_gives_clear_error(tmp_path):
    from dataloader import load_data

    with pytest.raises(FileNotFoundError, match=r"\.shp"):
        load_data(tmp_path)


def test_default_data_path_does_not_depend_on_cwd(tmp_path, monkeypatch):
    from dataloader import load_data

    if not list((ROOT / "data").glob("*.shp")):
        pytest.skip("no data/*.shp in this checkout")
    monkeypatch.chdir(tmp_path)
    assert len(load_data()) > 0


def test_crs_from_prj_is_kept(tmp_path):
    from dataloader import load_data

    # Data that is already lon/lat (has a .prj saying so) must not be re-interpreted as EPSG:28992.
    write_shp(tmp_path / "a.shp", "EPSG:4326", x=4.5, y=51.9)
    gdf = load_data(tmp_path)
    assert gdf.crs.to_epsg() == 4326
    assert gdf.geometry.iloc[0].centroid.x == pytest.approx(4.5, abs=1e-3)
    assert gdf.geometry.iloc[0].centroid.y == pytest.approx(51.9, abs=1e-3)


def test_missing_prj_falls_back_to_28992(tmp_path):
    from dataloader import load_data

    write_shp(tmp_path / "a.shp", "EPSG:28992", x=92000, y=437000)
    (tmp_path / "a.prj").unlink()
    gdf = load_data(tmp_path)
    assert gdf.crs.to_epsg() == 4326
    assert gdf.geometry.iloc[0].centroid.x == pytest.approx(4.4, abs=0.2)
    assert gdf.geometry.iloc[0].centroid.y == pytest.approx(51.9, abs=0.2)


# --- EnergyPlus IDD ------------------------------------------------------------------------------

def test_idd_env_var_is_used(tmp_path, monkeypatch):
    import util

    idd = tmp_path / "Energy+.idd"
    idd.write_text("x")
    monkeypatch.setenv("ENERGYPLUS_IDD", str(idd))
    assert util.get_idd_path() == str(idd)


def test_idd_defaults_when_env_var_unset(tmp_path, monkeypatch):
    import util

    idd = tmp_path / "Energy+.idd"
    idd.write_text("x")
    monkeypatch.delenv("ENERGYPLUS_IDD", raising=False)
    monkeypatch.setattr(util, "DEFAULT_IDD", str(idd))
    assert util.get_idd_path() == str(idd)


def test_missing_idd_error_names_variable(tmp_path, monkeypatch):
    import util

    monkeypatch.setenv("ENERGYPLUS_IDD", str(tmp_path / "nope.idd"))
    with pytest.raises(FileNotFoundError, match="ENERGYPLUS_IDD"):
        util.get_idd_path()


def test_main_fails_at_startup_with_wrong_idd(tmp_path):
    res = run_python("import main", {"ENERGYPLUS_IDD": str(tmp_path / "nope.idd")})
    assert res.returncode != 0
    assert "ENERGYPLUS_IDD" in res.stderr
