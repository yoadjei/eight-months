"""Extract CMG satellite data (LST, NDVI) from HDF files and compute area-weighted means per district."""

import numpy as np
import pandas as pd
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds

from src.config import PATHS, COUNTRIES


_SUBDATASET_NAMES = {
    "lst": "LST_Day_CMG",
    "ndvi": "CMG 0.05 Deg Monthly NDVI",
}

_SCALE_FILL = {
    "lst": (0.02, 0.0),
    "ndvi": (0.0001, -3000.0),
}

# CMG grid is always 3600 rows × 7200 cols covering [-90,90] lat × [-180,180] lon
_CMG_TRANSFORM = from_bounds(-180, -90, 180, 90, 7200, 3600)
_CMG_CRS = "EPSG:4326"


def _read_hdf_array(hdf_path: str, variable: str) -> np.ndarray:
    """Read raw array from HDF4 file using pyhdf."""
    from pyhdf.SD import SD, SDC

    hdf = SD(hdf_path, SDC.READ)
    try:
        ds = hdf.select(_SUBDATASET_NAMES[variable])
        data = ds[:].astype(np.float32)
    finally:
        hdf.end()
    return data


def _apply_scale_and_mask(raw: np.ndarray, variable: str) -> np.ndarray:
    """Apply scale factor, convert LST to Celsius, mask fill values to NaN."""
    scale, fill = _SCALE_FILL[variable]
    data = raw.astype(np.float32)
    data[data == fill] = np.nan
    data = data * scale

    if variable == "lst":
        data = data - 273.15

    return data


def _extract_district_means(
    hdf_path: str,
    gadm_path: str,
    variable: str,
    country: str,
    year: int,
    month: int,
) -> pd.DataFrame:
    """Extract area-weighted mean per district from HDF file."""
    import exactextract
    import geopandas as gpd

    raw_data = _read_hdf_array(hdf_path, variable)
    scaled_data = _apply_scale_and_mask(raw_data, variable)

    profile = {
        "driver": "GTiff",
        "dtype": rasterio.float32,
        "width": scaled_data.shape[1],
        "height": scaled_data.shape[0],
        "count": 1,
        "crs": _CMG_CRS,
        "transform": _CMG_TRANSFORM,
    }

    with MemoryFile() as memfile:
        with memfile.open(**profile) as mem_src:
            mem_src.write(scaled_data, 1)

        gdf = gpd.read_file(gadm_path, layer="ADM_ADM_2")

        results = exactextract.exact_extract(
            memfile.name,
            gdf,
            ["mean"],
            include_cols=["GID_2"],
            output="pandas",
        )

    results = results.rename(columns={"GID_2": "district_id", "mean": variable})
    results["country"] = country
    results["year"] = year
    results["month"] = month

    return results[["district_id", "country", "year", "month", variable]]


def extract_cmg_slabs(variable: str, raw_subdir: str, slab_col: str) -> None:
    """Extract CMG data for all countries and years, write slab parquets."""
    raw_dir = PATHS["raw"] / raw_subdir

    if not raw_dir.exists():
        print(f"Warning: {raw_dir} does not exist. Skipping {variable}.")
        return

    # skip non-numeric dirs (e.g. old country subdirs from tile-era downloads)
    year_dirs = sorted(
        [d for d in raw_dir.iterdir() if d.is_dir() and d.name.isdigit()]
    )

    for year_dir in year_dirs:
        year = int(year_dir.name)
        hdf_files = sorted(year_dir.glob("*.hdf"))

        if not hdf_files:
            continue

        print(f"Processing {variable} for {year} ({len(hdf_files)} files)")

        results_by_country: dict[str, list] = {}
        for month_idx, hdf_path in enumerate(hdf_files):
            month = month_idx + 1

            for country in COUNTRIES:
                gadm_path = PATHS["raw"] / "gadm" / f"{country}_admin2.gpkg"

                if not gadm_path.exists():
                    print(f"Warning: {gadm_path} not found. Skipping {country}.")
                    continue

                try:
                    df = _extract_district_means(
                        str(hdf_path),
                        str(gadm_path),
                        variable,
                        country,
                        year,
                        month,
                    )
                    results_by_country.setdefault(country, []).append(df)

                except Exception as e:
                    print(f"Error processing {hdf_path} for {country}: {e}")

        for country, dfs in results_by_country.items():
            if dfs:
                slab_path = PATHS["slabs"] / f"{country}_{slab_col}_{year}.parquet"
                slab_path.parent.mkdir(parents=True, exist_ok=True)
                pd.concat(dfs, ignore_index=True).to_parquet(slab_path, index=False)
                print(f"Wrote {slab_path}")


def run() -> None:
    """Extract LST and NDVI slabs."""
    extract_cmg_slabs("lst", "modis_lst", "lst")
    extract_cmg_slabs("ndvi", "modis_ndvi", "ndvi")


if __name__ == "__main__":
    run()
