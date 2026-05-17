"""Baseline models for comparison against XGBoost."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.config import COUNTRIES, PATHS, TEMPORAL_SPLIT_YEAR
from src.train import compute_metrics, get_feature_cols, loco_split

log = logging.getLogger(__name__)


def _clean_for_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    # keep only rows where full feature vector and target are available.
    return df.dropna(subset=feature_cols + ["target"]).copy()


def climatology_predict(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """District-month climatology on target space; fallback to global mean."""
    global_mean = float(train_df["target"].mean())
    keys = ["district_id", "month"]
    clim = train_df.groupby(keys)["target"].mean().rename("clim_target").reset_index()
    merged = test_df[keys].merge(clim, on=keys, how="left")
    return merged["clim_target"].fillna(global_mean).to_numpy()


def linear_predict(
    train_clean: pd.DataFrame, test_clean: pd.DataFrame, feature_cols: list[str]
) -> np.ndarray:
    model = LinearRegression()
    model.fit(train_clean[feature_cols].values, train_clean["target"].values)
    return model.predict(test_clean[feature_cols].values)


def rf_predict(train_clean: pd.DataFrame, test_clean: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(train_clean[feature_cols].values, train_clean["target"].values)
    return model.predict(test_clean[feature_cols].values)


def sarima_predict(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """Country-level monthly SARIMA over mean target; fallback is train mean."""
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except ImportError:
        return np.full(len(test_df), float(train_df["target"].mean()))

    series = (
        train_df.groupby(["year", "month"], as_index=False)["target"]
        .mean()
        .sort_values(["year", "month"])
        ["target"]
    )
    if len(series) < 18:
        return np.full(len(test_df), float(series.mean()) if len(series) else 0.0)

    try:
        model = SARIMAX(series, order=(1, 0, 0), seasonal_order=(1, 0, 0, 12))
        fitted = model.fit(disp=False)
        pred = fitted.forecast(steps=len(test_df))
        return np.array(pred, dtype=float)
    except Exception:
        return np.full(len(test_df), float(series.mean()))


def run_baselines(train_df: pd.DataFrame, test_df: pd.DataFrame) -> list[dict]:
    feature_cols = [c for c in get_feature_cols() if c in train_df.columns and c in test_df.columns]
    train_clean = _clean_for_features(train_df, feature_cols)
    test_clean = _clean_for_features(test_df, feature_cols)
    if train_clean.empty or test_clean.empty:
        return []

    # all baselines score against the same filtered test set for fair comparison.

    preds_clim = climatology_predict(train_clean, test_clean)
    preds_lin = linear_predict(train_clean, test_clean, feature_cols)
    preds_rf = rf_predict(train_clean, test_clean, feature_cols)
    preds_sarima = sarima_predict(train_clean, test_clean)

    out: list[dict] = []
    for name, pred in [
        ("climatology", preds_clim),
        ("linear", preds_lin),
        ("random_forest", preds_rf),
        ("sarima", preds_sarima),
    ]:
        row = compute_metrics(test_clean["target"].to_numpy(), np.asarray(pred))
        row["model"] = name
        out.append(row)
    return out


def run() -> None:
    df = pd.read_parquet(PATHS["processed"] / "features.parquet")
    rows: list[dict] = []
    countries = [c for c in COUNTRIES if c in set(df["country"].unique())]
    print(f"Running baselines for {len(countries)} countries: {countries}")
    for i, holdout in enumerate(countries, 1):
        print(f"  [{i}/{len(countries)}] holdout={holdout} — climatology, linear, RF, SARIMA ...")
        train_df, test_df = loco_split(df, holdout)
        fold = run_baselines(train_df, test_df)
        for row in fold:
            row["split"] = "loco"
            row["holdout_country"] = holdout
        rows.extend(fold)
        models_done = [r["model"] for r in fold]
        print(f"    done: {models_done}")

    if not rows:
        print("No baseline results — all folds empty.")
        return

    out_df = pd.DataFrame(rows)
    results_dir = PATHS["results"]
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / "metrics.csv"
    if metrics_path.exists():
        existing = pd.read_csv(metrics_path)
        out_df = pd.concat([existing, out_df], ignore_index=True)
    out_df.to_csv(metrics_path, index=False)
    print(f"Saved baseline metrics to {metrics_path}")
    log.info("Saved baseline metrics to %s", metrics_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
