# DE-CIST Backend

A [FastAPI](https://fastapi.tiangolo.com/) backend application.

## Quick Start

For Windows:

1. Install uv: https://docs.astral.sh/uv/getting-started/installation/
2. Install [EnergyPlus 23.1.0](https://github.com/NatLabRockies/EnergyPlus/releases/tag/v23.1.0)
3. Go to the project root folder and use `uv sync`.
4. Manually add the bundled `retrpred` package as well: `uv add ./retrpred`
5. Launch the backend using `uv run fastapi dev`

## API


### `GET` `/api/retrofits/`
Gets the retrofitted buildings for a particular user.

#### Parameters
- user_id (query, `string`)

#### Returns
Building GeoJSON features of buildings retrofitted before by the user.


---

### `POST` `/api/buildings/`
Gets the buildings within square, while injecting them with retrofit information specific to the particular user.

#### Query Parameters
- user_id (query, `string`)

#### Request Body
  - coordinates (`array[array[number, number]]`)  (a list of pairs of numbers as [[lon, lat], ...])
  - square_id (`number`) *(optional)*

#### Returns
Building GeoJSON features within the square, with additional feature properties injected.

---

### `GET` `/api/reset/`
Resets data of this particular user by clearing their cache.

#### Query Parameters
- user_id (query, `string`)

---

### `POST` `/api/predict/`
Gets the predictions for the given buildings. If there is nothing to predict, e.g. in the case of default settings for the predictions, then no predictions values are returned. The front-end interprets this as a reset for those buildings.

#### Query Parameters
- user_id (query, `string`)

#### Request Body
  - buildings (`array`)
  - r_package (`object`)
    - name (`string | null`)
    - values (`object[string, number]`) : keys must be one of `wall`, `roof`, `floor`, `window`, `inf_rate`
  - r_active (`array[object]`)
    - name (`string`) : for `retro_type` `"heating"` one of `retrofit_no_heating`, `retrofit_gas_boiler`, `retrofit_heat_pump`, `retrofit_district_heating`; for `"cooling"` one of `retrofit_no_cooling`, `retrofit_dx_airco`
    - retro_type (`"heating" | "cooling"`)
    - params (`object[string, number]`) *(optional)*
  - square_id (`any`) *(optional)*

Unknown retrofit names, unknown `values` keys, or a name that does not match its `retro_type` are rejected with a `422`.

#### Returns
Predictions object for all the given buildings, with bag id as key, and prediction results as values, with the following format:
- bag_id (`object`)
  - heat (`number`) *(optional)*
  - cool (`number`) *(optional)*
  - elec (`number`) *(optional)*
  - gas (`number`) *(optional)*
  - co2 (`number`) *(optional)*
  - under (`number`) *(optional)*
  - over (`number`) *(optional)*

  - retrofit (`object`) *(optional)*
    - passive (`object`) : ...as in the body...
    - active (`array[object]`) : ...as in the body...

  - square_id (`number`) *(optional)*
- ...

---

#### `GET` `/api/idf/`
Gets a matplotlib 3D visualization of the IDF of the building.

#### Query Parameters
- user_id (query, `string`)
- bag_id (query, `integer`)

#### Responses
An image of the matplotlib plot, mimetype `image/png`.




## Project Structure

The main files used by the backend consist of:

```bash
├─ retrpred/...  # The retrpred module, which is a copy of the retr-pred repository turned into an installable module.
├─ data/... # The data folder.
├─ main.py # Main application and entry point.
├─ dataloader.py # Responsible module for loading and converting the GeoJSON data.
├─ precache.py # Script and module that precaches the prediction and building data.
├─ util.py # Mostly caching utilities.
.
.
.
```

## Data
The data is loaded from the `data` folder. The expected format is that of 3DBAG, exported using [QGIS](https://qgis.org/). 

These are the instructions for obtaining the appropriate data:
1. Go to the 3DBAG [download page](https://3dbag.nl/en/download)
2. Select the tiles that you want.
3. Download as GPKG, which gives a .gpkg.gz zipped file
4. Unzip the .gpkg.gz file to obtain the .gpkg file within
5. Load this .gpkg in QGIS, e.g. by dragging it onto the map
6. Select the "pand_" layer you want to export under the layers, which contains the buildings
7. Rightclick -> Export -> Save Features As...
8. Select `shp` (Shapefile)

This will produce five files per dataset, of the extensions: 
- `*.shp`: The geometry.
- `*.dbf`: Feature attributes.
- `*.shx`: Linking index for geometry and feature attributes.
- `*.cpg`: Codepage, for character encoding.
- `*.prj`: Coordinate reference system.

All five files are important for correct loading of a particular dataset, and must be present.

The dataloader expects at the very least the `identifica` key to be present, which should corresponds to a building's [Bag Pand ID](https://www.digitaleoverheid.nl/overzicht-van-alle-onderwerpen/stelsel-van-basisregistraties/10-basisregistraties/bag/). This key is preserved in the combined dataframe, but the value is parsed and converted to an integer, instead of a string.

> [!WARNING]  
> All loaded data is converted from `EPSG:28992` to `EPSG:4326`, so there is an underlying assumption that the data uses `EPSG:28992`. For regions outside of Rotterdam, this likely does _not_ hold.

> [!WARNING]  
> The dataloader simply concatenates the different dataframes that result from reading the shapefiles, as such it does not support overlapping regions.



## Caching

The project relies heavily on caching for performance. These caches are located in the home folder by default: `~/de-cist`.

The caching mechanism uses the excellent `diskcache` library: https://grantjenks.com/docs/diskcache/tutorial.html

Diskcache uses sqlite under the hood, and is able to handle concurrent reads and writes safely. It also comes with decorators for automatically caching functions, along with configurable expiration dates if needed.

In this project, diskcache is used as a permanent data store. For that purpose, it has been configured to a limit of 50GB, but this can be increased further in `util.py`.

The following items are cached:

- The `get_niemann` function.
- The `get_idf` function (this one is the biggest), which caches the IDF, the building class, and the initial random sample records (unused).
- The buildings that are output from `get_idf` are cached separately in `pure_building_cache` for additional speed in situations where nothing else is needed.
- The initial predictions in `base_prediction_cache`.
- Buildings that are broken are remembered in `broken_buildings_cache`.
- User data, e.g. what they have retrofitted so far. Resides in individual caches per user id, the `user_cache` method is used to retrieve/read them.

> [!WARNING]  
> The IDF cache is system-dependent, due to some annoying absolute IDF file paths from `geomeppy` in the retrpred module. This means that for now, pre-caching has to be run on the system where the application will run.

## Scripts

The project comes with some runnable tools/scripts.

### precache.py

Used for precaching all the prediction and building data. It uses joblib to spin up a bunch of threads that go through everything, skipping buildings that do not meet certain criteria such as when they do not have Niemann data defined for them.

Simply run it using `uv run python precache.py`.

### converter.py

Quick and dirty way to convert geojson files into the right format. Modify the script as needed and then run it using `uv run python converter.py <path_to_geojson>`. It will create its output in the same folder, with a suffix (`_wgs84` by default).

### jupyter.bat

There is also the option to launch a Jupyterlab notebook that uses the retrpred module as a kernel, allowing you to experiment with the prediction backend and explore its outputs. You can launch this using `jupyter.bat`.

## Deployment

FastAPI comes bundled with uvicorn. You may launch a production server using the following command:

```
uv run fastapi run --workers 8 main.py
```

This will run a server with 8 worker processes.

> [!WARNING]  
> Every process loads its own copy of the GeoJSON data and the model weights. This is fine on powerful deployment systems, but use with caution for local development.
