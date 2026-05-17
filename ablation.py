"""Feature-ablation experiments for minimum viable feature sets."""

from __future__ import annotations

import logging

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from src.config import COUNTRIES, FEATURE_GROUPS, LAG_RANGE, PATHS
from src.train import compute_metrics, loco_split, train_xgb

matplotlib.use("Agg")
log = logging.getLogger(__name__)


def get_ablation_levels() -> dict[str, list[str]]:
    # keep ordering stable so plots and csvs stay diff-friendly between runs.
    all_features = (
        FEATURE_GROUPS["lags"]
        + FEATURE_GROUPS["rolling"]
        + FEATURE_GROUPS["seasonal"]
        + FEATURE_GROUPS["cluster"]
    )
    humidity = [c for c in all_features if c.startswith("humidity")]
    ndvi = [c for c in all_features if c.startswith("ndvi")]
    rolling = list(FEATURE_GROUPS["rolling"])
    lags = list(FEATURE_GROUPS["lags"])
    chirps_lst_only = [f"{v}_lag{lag}" for v in ["chirps", "lst"] for lag in LAG_RANGE]

    return {
        "all_features": all_features,
        "drop_humidity": [c for c in all_features if c not in humidity],
        "drop_ndvi": [c for c in all_features if c not in ndvi],
        "drop_rolling": [c for c in all_features if c not in rolling],
        "lags_only": lags,
        "chirps_lst_only": chirps_lst_only,
    }


def run_ablation(df: pd.DataFrame, tune: bool = False) -> list[dict]:
    levels = get_ablation_levels()
    available_countries = set(df["country"].unique())
    countries = [c for c in COUNTRIES if c in available_countries]
    out: list[dict] = []

    n_levels = len(levels)
    for li, (level, requested_cols) in enumerate(levels.items(), 1):
        present = [c for c in requested_cols if c in df.columns]
        print(f"  [{li}/{n_levels}] ablation={level} ({len(present)} features) ...")
        if not present:
            print(f"    no features present — skipping")
            out.append(
                {
                    "ablation_level": level,
                    "n_features": 0,
                    "loco_r2_mean": np.nan,
                    "loco_r2_std": np.nan,
                }
            )
            continue
        fold_r2: list[float] = []
        for ci, holdout in enumerate(countries, 1):
            print(f"    [{ci}/{len(countries)}] holdout={holdout} ...")
            train_df, test_df = loco_split(df, holdout)
            if train_df.empty or test_df.empty:
                continue
            _, preds = train_xgb(
                train_df,
                test_df,
                present,
                tune=tune,
                model_params={"n_estimators": 80},
            )
            test_clean = test_df.dropna(subset=present + ["target"])
            if len(preds) == 0 or test_clean.empty:
                continue
            metrics = compute_metrics(test_clean["target"].to_numpy(), preds)
            fold_r2.append(float(metrics["r2"]))
            print(f"      r2={metrics['r2']:.3f}")

        out.append(
            {
                "ablation_level": level,
                "n_features": len(present),
                "loco_r2_mean": float(np.mean(fold_r2)) if fold_r2 else np.nan,
                "loco_r2_std": float(np.std(fold_r2)) if fold_r2 else np.nan,
            }
        )
    return out


def plot_ablation(results: list[dict], output_path) -> None:
    df = pd.DataFrame(results)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(df["ablation_level"], df["loco_r2_mean"], yerr=df["loco_r2_std"], capsize=3)
    ax.set_ylabel("LOCO R2 (mean +/- SD)")
    ax.set_title("Feature Ablation")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run() -> None:
    features_path = PATHS["processed"] / "features.parquet"
    if not features_path.exists():
        raise FileNotFoundError(features_path)
    df = pd.read_parquet(features_path)
    print(f"Loaded features: {len(df):,} rows")
    results = run_ablation(df, tune=False)

    PATHS["results"].mkdir(parents=True, exist_ok=True)
    PATHS["figures"].mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(PATHS["results"] / "ablation_results.csv", index=False)
    plot_ablation(results, PATHS["figures"] / "ablation.png")
    print("Ablation complete. Outputs saved to results/ and figures/.")
    log.info("Saved ablation outputs.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
