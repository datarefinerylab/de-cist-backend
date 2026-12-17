from pathlib import Path

import geopandas as gpd
import pandas as pd


def load_data(data_path=Path(__file__).parent / 'data'):
	dfs: list[gpd.GeoDataFrame] = []
	shapefiles = list(Path(data_path).glob('*.shp'))
	if not shapefiles:
		raise FileNotFoundError(f"No *.shp files found in '{Path(data_path).resolve()}'")
	for p in shapefiles:
		print("Loading shapefile data:", p)
		sub_gdf: gpd.GeoDataFrame = gpd.read_file(p)
		# Trust the CRS from the .prj file; only fall back to EPSG:28992 when there is none.
		if sub_gdf.crs is None:
			sub_gdf = sub_gdf.set_crs("EPSG:28992")
		sub_gdf["identifica"] = sub_gdf["identifica"].apply(lambda x: x.split('.')[-1]).astype('int64')
		dfs.append(sub_gdf.to_crs("EPSG:4326"))
	print("TOTAL DATAFRAMES LOADED:", len(dfs))
	gdf = pd.concat(dfs).set_index('identifica')
	# Overlapping datasets contain the same building more than once; the first one is as good as any.
	return gdf[~gdf.index.duplicated(keep='first')]
