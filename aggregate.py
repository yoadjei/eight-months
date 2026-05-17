"""Spatial aggregation from raster slabs to district-month records."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    COUNTRIES,
    EXCLUSION_RULES,
    MAX_MISSING_FRAC,
    MIN_DISTRICT_YEARS,
    MIN_DISTRICTS,
    MIN_YEARS,
    PATHS,
    SATELLITE_VARS,
)

log = logging.getLogger(__name__)


def slab_key(country: str, variable: str, year: int) -> str:
    # stable key format is used by both checkpointing and merge parsing.
    return f"{country}_{variable}_{year}"


def slab_exists(slab_dir: Path, country: str, variable: str, year: int) -> bool:
    return (slab_dir / f"{slab_key(country, variable, year)}.parquet").exists()


def merge_slabs(slab_dir: Path) -> pd.DataFrame:
    """Merge variable slab files into a unified district-month table."""
    files = sorted(slab_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No slab files found in {slab_dir}")

    by_key: dict[tuple[str, int], list[Path]] = {}
    for file_path in files:
        # parse from right so country names with underscores still work.
        stem = file_path.stem
        parts = stem.rsplit("_", 2)
        if len(parts) != 3:
            raise ValueError(f"Unexpected slab name: {file_path.name}")
        country, _, year = parts
        by_key.setdefault((country, int(year)), []).append(file_path)

    merged_chunks: list[pd.DataFrame] = []
    merge_keys = ["district_id", "country", "year", "month"]
    for _, group in by_key.items():
        base = pd.read_parquet(group[0])
        for other_path in group[1:]:
            other = pd.read_parquet(other_path)
            value_cols = [c for c in other.columns if c not in merge_keys]
            base = base.merge(other[merge_keys + value_cols], on=merge_keys, how="outer")
        merged_chunks.append(base)

    return pd.concat(merged_chunks, ignore_index=True).sort_values(merge_keys).reset_index(drop=True)


def _country_coverage_exclusions(df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for country, subset in df.groupby("country"):
        years = subset["year"].nunique()
        districts = subset["district_id"].nunique()
        if years < MIN_YEARS or districts < MIN_DISTRICTS:
            records.append(
                {
                    "country": country,
                    "district_id": None,
                    "year": None,
                    "reason": EXCLUSION_RULES["coverage_gate"],
                }
            )
    return pd.DataFrame(records)


def apply_exclusions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply missingness and coverage filters and return (clean, excluded_log)."""
    work = df.copy()
    if "missing_frac" not in work.columns:
        work["missing_frac"] = work[SATELLITE_VARS].isna().mean(axis=1)

    excluded_rows: list[pd.DataFrame] = []

    if "incidence_per_1000" in work.columns:
        miss_inc = work["incidence_per_1000"].isna()
        if miss_inc.any():
            block = work.loc[miss_inc, ["country", "district_id", "year"]].copy()
            block["reason"] = EXCLUSION_RULES["missing_incidence"]
            excluded_rows.append(block)
            work = work.loc[~miss_inc].copy()

    high_missing = work["missing_frac"] > MAX_MISSING_FRAC
    if high_missing.any():
        block = work.loc[high_missing, ["country", "district_id", "year"]].copy()
        block["reason"] = EXCLUSION_RULES["high_cloud_gap"]
        excluded_rows.append(block)
        work = work.loc[~high_missing].copy()

    district_years = (
        work[["country", "district_id", "year"]]
        .drop_duplicates()
        .groupby(["country", "district_id"])
        .size()
        .rename("n_years")
        .reset_index()
    )
    short = district_years[district_years["n_years"] < MIN_DISTRICT_YEARS]
    if not short.empty:
        # vectorized pair-mask is much faster than row-wise apply on big tables.
        short_pairs = short[["country", "district_id"]].drop_duplicates()
        short_pairs["too_few_years"] = True
        work = work.merge(short_pairs, on=["country", "district_id"], how="left")
        mask = work["too_few_years"].fillna(False)
        block = work.loc[mask, ["country", "district_id", "year"]].copy()
        block["reason"] = EXCLUSION_RULES["few_years"]
        excluded_rows.append(block)
        work = work.loc[~mask].drop(columns=["too_few_years"]).copy()

    coverage = _country_coverage_exclusions(work)
    if not coverage.empty:
        bad_countries = set(coverage["country"].tolist())
        excluded_rows.append(coverage)
        work = work.loc[~work["country"].isin(bad_countries)].copy()

    excluded = (
        pd.concat(excluded_rows, ignore_index=True).drop_duplicates()
        if excluded_rows
        else pd.DataFrame(columns=["country", "district_id", "year", "reason"])
    )
    return work.reset_index(drop=True), excluded.reset_index(drop=True)


def run() -> None:
    """Merge precomputed slabs and apply exclusion filters."""
    slab_dir = PATHS["slabs"]
    processed_dir = PATHS["processed"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"Merging slabs from {slab_dir} ...")
    district_monthly = merge_slabs(slab_dir)
    print(f"Merged: {len(district_monthly):,} rows, {district_monthly['district_id'].nunique()} districts")

    print("Applying exclusion filters ...")
    clean, excluded = apply_exclusions(district_monthly)
    print(f"Clean: {len(clean):,} rows | Excluded: {len(excluded):,} rows")

    clean.to_parquet(processed_dir / "district_monthly.parquet", index=False)
    excluded.to_csv(processed_dir / "exclusions.csv", index=False)
    print(f"Wrote district_monthly.parquet and exclusions.csv to {processed_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
