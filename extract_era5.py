"""Extract ERA5 monthly 2m dewpoint humidity, area-weighted per district."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds

from src.config import COUNTRIES, PATHS


def _dewpoint_to_relative_humidity(d2m_k: np.ndarray, t2m_k: float = 298.15) -> np.ndarray:
    """Convert 2m dewpoint (K) to approximate relative humidity (%).

    Uses Magnus formula with a fixed reference temperature (annual mean ~25°C).
    Good enough for a lag-feature proxy; we're not doing climate attribution.
    """
    d2m_c = d2m_k - 273.15
    rh = 100.0 * np.exp((17.625 * d2m_c) / (243.04 + d2m_c)) / np.exp(
        (17.625 * (t2m_k - 273.15)) / (243.04 + (t2m_k - 273.15))
    )
    return rh.astype(np.float32)


def _read_era5_month(nc_path: Path, month_idx: int) -> tuple[np.ndarray, object]:
    """Return (rh_array, transform) for one month from an ERA5 annual NetCDF."""
    import netCDF4 as nc

    ds = nc.Dataset(str(nc_path))
    try:
        d2m = ds.variables["d2m"][month_idx, :, :]
        lats = ds.variables["latitude"][:]
        lons = ds.variables["longitude"][:]
    finally:
        ds.close()

    d2m_arr = np.ma.filled(d2m, np.nan).astype(np.float32)
    rh = _dewpoint_to_relative_humidity(d2m_arr)

    # ERA5 lats are descending (north→south); rasterio expects top-left origin
    lat_res = float(lats[0] - lats[1])  # positive step going south
    lon_res = float(lons[1] - lons[0])
    west = float(lons[0]) - lon_res / 2
    north = float(lats[0]) + lat_res / 2
    east = west + lon_res * rh.shape[1]
    south = north - lat_res * rh.shape[0]
    transform = from_bounds(west, south, east, north, rh.shape[1], rh.shape[0])

    return rh, transform


def _extract_district_means(
    nc_path: Path,
    gadm_path: Path,
    month_idx: int,
    country: str,
    year: int,
    month: int,
) -> pd.DataFrame:
    import exactextract
    import geopandas as gpd

    rh, transform = _read_era5_month(nc_path, month_idx)

    profile = {
        "driver": "GTiff",
        "dtype": rasterio.float32,
        "width": rh.shape[1],
        "height": rh.shape[0],
        "count": 1,
        "crs": "EPSG:4326",
        "transform": transform,
    }

    with MemoryFile() as memfile:
        with memfile.open(**profile) as mem_src:
            mem_src.write(rh, 1)
        gdf = gpd.read_file(gadm_path, layer="ADM_ADM_2")
        results = exactextract.exact_extract(
            memfile.name,
            gdf,
            ["mean"],
            include_cols=["GID_2"],
            output="pandas",
        )

    results = results.rename(columns={"GID_2": "district_id", "mean": "humidity"})
    results["country"] = country
    results["year"] = year
    results["month"] = month
    return results[["district_id", "country", "year", "month", "humidity"]]


def extract_era5_slabs() -> None:
    """Extract ERA5 humidity slabs for all countries and years."""
    raw_dir = PATHS["raw"] / "era5"
    if not raw_dir.exists():
        print(f"Warning: {raw_dir} does not exist. Skipping era5.")
        return

    nc_files = sorted(raw_dir.glob("era5_humidity_*.nc"))
    if not nc_files:
        print("Warning: no era5_humidity_*.nc files found. Skipping.")
        return

    for nc_path in nc_files:
        year = int(nc_path.stem.split("_")[-1])
        print(f"Processing humidity for {year}")

        results_by_country: dict[str, list] = {}
        for month_idx in range(12):
            month = month_idx + 1
            for country in COUNTRIES:
                gadm_path = PATHS["raw"] / "gadm" / f"{country}_admin2.gpkg"
                if not gadm_path.exists():
                    print(f"Warning: {gadm_path} not found. Skipping {country}.")
                    continue
                try:
                    df = _extract_district_means(
                        nc_path, gadm_path, month_idx, country, year, month
                    )
                    results_by_country.setdefault(country, []).append(df)
                except Exception as e:
                    print(f"Error processing {nc_path.name} month {month} for {country}: {e}")

        for country, dfs in results_by_country.items():
            if dfs:
                slab_path = PATHS["slabs"] / f"{country}_humidity_{year}.parquet"
                slab_path.parent.mkdir(parents=True, exist_ok=True)
                pd.concat(dfs, ignore_index=True).to_parquet(slab_path, index=False)
                print(f"  Wrote {slab_path.name}")


def run() -> None:
    extract_era5_slabs()


if __name__ == "__main__":
    run()
