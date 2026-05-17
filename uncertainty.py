"""Conformal prediction intervals for temporal holdout forecasts."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import COUNTRIES, PATHS, TEMPORAL_SPLIT_YEAR
from src.train import get_feature_cols, temporal_split, train_xgb

log = logging.getLogger(__name__)

# coverage level for prediction intervals
ALPHA = 0.10  # 90% coverage


def _split_test_half(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    years = sorted(df["year"].unique())
    mid = len(years) // 2
    cal_years = set(years[:mid])
    eval_years = set(years[mid:])
    return df[df["year"].isin(cal_years)].copy(), df[df["year"].isin(eval_years)].copy()


def conformal_intervals(
    cal_residuals: np.ndarray,
    eval_preds: np.ndarray,
    alpha: float = ALPHA,
) -> tuple[np.ndarray, np.ndarray]:
    """Split conformal prediction: calibrate on residuals, apply to eval preds."""
    n = len(cal_residuals)
    # conformal quantile with finite-sample correction
    level = np.ceil((1 - alpha) * (n + 1)) / n
    level = min(level, 1.0)
    q = float(np.quantile(np.abs(cal_residuals), level))
    return eval_preds - q, eval_preds + q


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def mean_interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    # width in original incidence scale after expm1
    lo = np.expm1(np.clip(lower, -10, 30))
    hi = np.expm1(np.clip(upper, -10, 30))
    return float(np.mean(hi - lo))


def run_country(
    df: pd.DataFrame,
    country: str,
    feature_cols: list[str],
) -> dict:
    subset = df[df["country"] == country].copy()
    train_df, test_df = temporal_split(subset, TEMPORAL_SPLIT_YEAR)

    if train_df.empty or test_df.empty:
        print(f"  {country}: empty split — skipping")
        return {}

    test_clean = test_df.dropna(subset=feature_cols + ["target"])
    if len(test_clean) < 4:
        print(f"  {country}: test too small — skipping")
        return {}

    print(f"  {country}: training ({len(train_df):,} rows) ...")
    model, _ = train_xgb(train_df, test_clean, feature_cols, tune=False)

    cal_df, eval_df = _split_test_half(test_clean)
    if cal_df.empty or eval_df.empty:
        print(f"  {country}: test too short to split — skipping")
        return {}

    cal_preds = model.predict(cal_df[feature_cols].values)
    cal_targets = cal_df["target"].values
    cal_residuals = cal_targets - cal_preds

    eval_preds = model.predict(eval_df[feature_cols].values)
    eval_targets = eval_df["target"].values

    lower, upper = conformal_intervals(cal_residuals, eval_preds, alpha=ALPHA)

    cov = coverage(eval_targets, lower, upper)
    width = mean_interval_width(lower, upper)

    print(f"    coverage={cov:.3f} (target={(1-ALPHA):.2f})  mean_width={width:.1f} cases/1k")

    # store per-row results for plotting
    records = pd.DataFrame({
        "country": country,
        "year": eval_df["year"].values,
        "month": eval_df["month"].values,
        "district_id": eval_df["district_id"].values,
        "y_true": eval_targets,
        "y_pred": eval_preds,
        "lower": lower,
        "upper": upper,
    })

    return {
        "country": country,
        "coverage": cov,
        "mean_width_cases": width,
        "n_cal": len(cal_df),
        "n_eval": len(eval_df),
        "alpha": ALPHA,
        "records": records,
    }


def run() -> None:
    features_path = PATHS["processed"] / "features.parquet"
    df = pd.read_parquet(features_path)
    feature_cols = [c for c in get_feature_cols() if c in df.columns]

    available = [c for c in COUNTRIES if c in set(df["country"].unique())]
    print(f"Conformal prediction intervals ({int((1-ALPHA)*100)}% coverage) for {len(available)} countries")

    summary_rows: list[dict] = []
    all_records: list[pd.DataFrame] = []

    for country in available:
        out = run_country(df, country, feature_cols)
        if not out:
            continue
        summary_rows.append({k: v for k, v in out.items() if k != "records"})
        all_records.append(out["records"])

    if not summary_rows:
        print("No results.")
        return

    results_dir = PATHS["results"]
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(results_dir / "uncertainty_summary.csv", index=False)
    print(f"\nSaved uncertainty_summary.csv")

    if all_records:
        pd.concat(all_records, ignore_index=True).to_parquet(
            results_dir / "uncertainty_intervals.parquet", index=False
        )
        print("Saved uncertainty_intervals.parquet")

    print("\n=== Conformal Interval Summary ===")
    print(summary[["country", "coverage", "mean_width_cases", "n_cal", "n_eval"]].to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
