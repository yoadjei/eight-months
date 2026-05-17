"""Isotonic and Platt calibration of XGBoost predictions per country."""

from __future__ import annotations

import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression

from src.config import COUNTRIES, PATHS, TEMPORAL_SPLIT_YEAR
from src.train import (
    XGB_BASE_PARAMS,
    compute_metrics,
    get_feature_cols,
    temporal_split,
    train_xgb,
)

log = logging.getLogger(__name__)


def _split_test_half(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a test set chronologically in half: first half for calibration, second for eval."""
    years = sorted(df["year"].unique())
    mid = len(years) // 2
    cal_years = set(years[:mid])
    eval_years = set(years[mid:])
    return df[df["year"].isin(cal_years)].copy(), df[df["year"].isin(eval_years)].copy()


def fit_isotonic(raw_preds: np.ndarray, targets: np.ndarray) -> IsotonicRegression:
    cal = IsotonicRegression(out_of_bounds="clip")
    cal.fit(raw_preds, targets)
    return cal


def fit_platt(raw_preds: np.ndarray, targets: np.ndarray) -> LinearRegression:
    """Linear calibration: cal_pred = a * raw_pred + b."""
    cal = LinearRegression()
    cal.fit(raw_preds.reshape(-1, 1), targets)
    return cal


def apply_calibrator(cal, preds: np.ndarray) -> np.ndarray:
    if isinstance(cal, IsotonicRegression):
        return cal.predict(preds)
    if isinstance(cal, LinearRegression):
        return cal.predict(preds.reshape(-1, 1))
    raise TypeError(f"unknown calibrator type: {type(cal)}")


def calibrate_country(
    df: pd.DataFrame,
    country: str,
    feature_cols: list[str],
) -> dict:
    subset = df[df["country"] == country].copy()
    train_df, test_df = temporal_split(subset, TEMPORAL_SPLIT_YEAR)

    if train_df.empty or test_df.empty:
        print(f"  {country}: empty split — skipping")
        return {}

    print(f"  {country}: training XGB ({len(train_df):,} train rows) ...")
    model, _ = train_xgb(train_df, test_df, feature_cols, tune=False)

    test_clean = test_df.dropna(subset=feature_cols + ["target"])
    if test_clean.empty:
        print(f"  {country}: empty test after dropna — skipping")
        return {}

    raw_preds = model.predict(test_clean[feature_cols].values)
    targets = test_clean["target"].values

    cal_df, eval_df = _split_test_half(test_clean)
    if cal_df.empty or eval_df.empty:
        print(f"  {country}: test set too short to split for calibration — skipping")
        return {}

    cal_preds = model.predict(cal_df[feature_cols].values)
    cal_targets = cal_df["target"].values

    print(f"  {country}: fitting calibrators ({len(cal_df)} cal rows, {len(eval_df)} eval rows) ...")
    iso_cal = fit_isotonic(cal_preds, cal_targets)
    platt_cal = fit_platt(cal_preds, cal_targets)

    eval_preds_raw = model.predict(eval_df[feature_cols].values)
    eval_preds_iso = apply_calibrator(iso_cal, eval_preds_raw)
    eval_preds_platt = apply_calibrator(platt_cal, eval_preds_raw)
    eval_targets = eval_df["target"].values

    metrics_raw = compute_metrics(eval_targets, eval_preds_raw)
    metrics_iso = compute_metrics(eval_targets, eval_preds_iso)
    metrics_platt = compute_metrics(eval_targets, eval_preds_platt)

    print(f"    raw   r2={metrics_raw['r2']:.3f}  pearson={metrics_raw['pearson']:.3f}  recall={metrics_raw['outbreak_recall']:.3f}")
    print(f"    iso   r2={metrics_iso['r2']:.3f}  pearson={metrics_iso['pearson']:.3f}  recall={metrics_iso['outbreak_recall']:.3f}")
    print(f"    platt r2={metrics_platt['r2']:.3f}  pearson={metrics_platt['pearson']:.3f}  recall={metrics_platt['outbreak_recall']:.3f}")

    return {
        "country": country,
        "model": model,
        "iso_calibrator": iso_cal,
        "platt_calibrator": platt_cal,
        "metrics_raw": metrics_raw,
        "metrics_iso": metrics_iso,
        "metrics_platt": metrics_platt,
        "n_cal": len(cal_df),
        "n_eval": len(eval_df),
    }


def run() -> None:
    features_path = PATHS["processed"] / "features.parquet"
    df = pd.read_parquet(features_path)
    feature_cols = [c for c in get_feature_cols() if c in df.columns]

    available = [c for c in COUNTRIES if c in set(df["country"].unique())]
    print(f"Calibrating {len(available)} countries: {available}")

    all_rows: list[dict] = []
    iso_calibrators: dict[str, IsotonicRegression] = {}
    platt_calibrators: dict[str, LinearRegression] = {}

    for country in available:
        out = calibrate_country(df, country, feature_cols)
        if not out:
            continue
        row_base = {"country": country, "n_cal": out["n_cal"], "n_eval": out["n_eval"]}
        all_rows.append({**row_base, **out["metrics_raw"], "variant": "raw"})
        all_rows.append({**row_base, **out["metrics_iso"], "variant": "isotonic"})
        all_rows.append({**row_base, **out["metrics_platt"], "variant": "platt"})
        iso_calibrators[country] = out["iso_calibrator"]
        platt_calibrators[country] = out["platt_calibrator"]

    if not all_rows:
        print("No results — all countries skipped.")
        return

    comparison = pd.DataFrame(all_rows).sort_values(["country", "variant"])

    results_dir = PATHS["results"]
    results_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(results_dir / "calibration_results.csv", index=False)
    print(f"\nSaved calibration_results.csv")

    models_dir = PATHS["models"]
    models_dir.mkdir(parents=True, exist_ok=True)
    for country, cal in iso_calibrators.items():
        joblib.dump(cal, models_dir / f"isotonic_cal_{country}.pkl")
    for country, cal in platt_calibrators.items():
        joblib.dump(cal, models_dir / f"platt_cal_{country}.pkl")
    print(f"Saved {len(iso_calibrators)} isotonic + {len(platt_calibrators)} Platt calibrator(s) to {models_dir}")

    print("\n=== Calibration Comparison (iso vs platt) ===")
    pivot = comparison.pivot_table(
        index="country", columns="variant", values=["r2", "pearson", "outbreak_recall"]
    )
    print(pivot.round(3).to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
