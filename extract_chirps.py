"""Extract CHIRPS monthly precipitation from gzipped GeoTIFFs, area-weighted per district."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from rasterio.io import MemoryFile

from src.config import COUNTRIES, PATHS


def _gunzip_to_memfile(gz_path: Path) -> MemoryFile:
    """Decompress .tif.gz into a rasterio MemoryFile."""
    buf = gzip.decompress(gz_path.read_bytes())
    mf = MemoryFile(buf)
    return mf


def _extract_district_means(
    gz_path: Path,
    gadm_path: Path,
    country: str,
    year: int,
    month: int,
) -> pd.DataFrame:
    import exactextract
    import geopandas as gpd

    with _gunzip_to_memfile(gz_path) as memfile:
        gdf = gpd.read_file(gadm_path, layer="ADM_ADM_2")
        results = exactextract.exact_extract(
            memfile.name,
            gdf,
            ["mean"],
            include_cols=["GID_2"],
            output="pandas",
        )

    results = results.rename(columns={"GID_2": "district_id", "mean": "chirps"})
    results["chirps"] = results["chirps"].where(results["chirps"] >= 0, np.nan)
    results["country"] = country
    results["year"] = year
    results["month"] = month
    return results[["district_id", "country", "year", "month", "chirps"]]


def extract_chirps_slabs() -> None:
    """Extract CHIRPS data for all countries and years, write slab parquets."""
    raw_dir = PATHS["raw"] / "chirps"
    if not raw_dir.exists():
        print(f"Warning: {raw_dir} does not exist. Skipping chirps.")
        return

    gz_files = sorted(raw_dir.glob("*.tif.gz"))
    if not gz_files:
        print("Warning: no .tif.gz files found in chirps dir. Skipping.")
        return

    # group by year
    by_year: dict[int, list[tuple[int, Path]]] = {}
    for gz_path in gz_files:
        # filename: chirps-v2.0.YYYY.MM.tif.gz
        parts = gz_path.stem.replace(".tif", "").split(".")
        year, month = int(parts[-2]), int(parts[-1])
        by_year.setdefault(year, []).append((month, gz_path))

    for year, month_files in sorted(by_year.items()):
        month_files = sorted(month_files)
        print(f"Processing chirps for {year} ({len(month_files)} files)")

        results_by_country: dict[str, list] = {}
        for month, gz_path in month_files:
            for country in COUNTRIES:
                gadm_path = PATHS["raw"] / "gadm" / f"{country}_admin2.gpkg"
                if not gadm_path.exists():
                    print(f"Warning: {gadm_path} not found. Skipping {country}.")
                    continue
                try:
                    df = _extract_district_means(gz_path, gadm_path, country, year, month)
                    results_by_country.setdefault(country, []).append(df)
                except Exception as e:
                    print(f"Error processing {gz_path} for {country}: {e}")

        for country, dfs in results_by_country.items():
            if dfs:
                slab_path = PATHS["slabs"] / f"{country}_chirps_{year}.parquet"
                slab_path.parent.mkdir(parents=True, exist_ok=True)
                pd.concat(dfs, ignore_index=True).to_parquet(slab_path, index=False)
                print(f"  Wrote {slab_path.name}")


def run() -> None:
    extract_chirps_slabs()


if __name__ == "__main__":
    run()
