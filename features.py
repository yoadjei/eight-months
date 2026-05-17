"""Feature engineering for lagged malaria forecasting features."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.config import (
    CLUSTER_K,
    FEATURE_GROUPS,
    LAG_RANGE,
    PATHS,
    ROLLING_STATS,
    ROLLING_WINDOWS,
    SATELLITE_VARS,
)

log = logging.getLogger(__name__)


def _sorted_panel(df: pd.DataFrame) -> pd.DataFrame:
    # one canonical sort order keeps lag/rolling logic deterministic.
    return df.sort_values(["country", "district_id", "year", "month"]).reset_index(drop=True)


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    out = _sorted_panel(df.copy())
    keys = ["country", "district_id"]
    for var in SATELLITE_VARS:
        grouped = out.groupby(keys, sort=False)[var]
        for lag in LAG_RANGE:
            out[f"{var}_lag{lag}"] = grouped.shift(lag)
    return out


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    out = _sorted_panel(df.copy())
    keys = ["country", "district_id"]
    for var in SATELLITE_VARS:
        grouped = out.groupby(keys, sort=False)[var]
        for window in ROLLING_WINDOWS:
            rolling = grouped.rolling(window=window, min_periods=1)
            out[f"{var}_roll{window}_mean"] = rolling.mean().reset_index(level=[0, 1], drop=True)
            out[f"{var}_roll{window}_std"] = (
                rolling.std().fillna(0.0).reset_index(level=[0, 1], drop=True)
            )
    return out


def add_seasonal_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["month_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0)
    return out


def assign_climate_clusters(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    out = df.copy()
    cluster_features = SATELLITE_VARS
    district_means = (
        out.groupby(["country", "district_id"], as_index=False)[cluster_features]
        .mean()
        .fillna(0.0)
    )
    k = min(CLUSTER_K, len(district_means))
    if k <= 1:
        district_means["climate_cluster"] = 0
    else:
        # fixed random_state makes cluster ids reproducible across reruns.
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        district_means["climate_cluster"] = km.fit_predict(district_means[cluster_features])
    out = out.merge(
        district_means[["country", "district_id", "climate_cluster"]],
        on=["country", "district_id"],
        how="left",
    )
    out["climate_cluster"] = out["climate_cluster"].fillna(0).astype(int)
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    # pipeline order matters: lags/rolling first, then seasonal and static cluster id.
    out = _sorted_panel(df.copy())
    out = add_lag_features(out)
    out = add_rolling_features(out)
    out = add_seasonal_features(out)
    out = assign_climate_clusters(out)
    out["target"] = np.log1p(out["incidence_per_1000"].clip(lower=0.0))
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def run() -> None:
    processed_dir = PATHS["processed"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    input_path = processed_dir / "district_monthly.parquet"
    output_path = processed_dir / "features.parquet"
    df = pd.read_parquet(input_path)
    feat = build_features(df)
    feat.to_parquet(output_path, index=False)
    log.info("Saved features to %s", output_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
