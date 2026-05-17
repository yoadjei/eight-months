"""SHAP-based model interpretation and plotting utilities."""

from __future__ import annotations

import logging

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from xgboost import DMatrix, XGBRegressor

from src.config import CLUSTER_K, COUNTRIES, LAG_RANGE, PATHS, SATELLITE_VARS
from src.train import get_feature_cols, loco_split

matplotlib.use("Agg")

log = logging.getLogger(__name__)


def compute_shap_values(model: XGBRegressor, X: np.ndarray) -> np.ndarray:
    """Compute SHAP values with shap if available, else XGBoost contribs."""
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(X)
        return np.asarray(values)
    except Exception:
        # fallback keeps analysis running even when shap wheel isn't available.
        booster = model.get_booster()
        contribs = booster.predict(DMatrix(X), pred_contribs=True)
        return np.asarray(contribs)[:, :-1]  # drop bias column


def lag_shap_profile(shap_vals: np.ndarray, feature_names: list[str]) -> dict[str, list[float]]:
    # precompute index map once; this avoids repeated O(n) list searches per lag.
    index_map = {name: idx for idx, name in enumerate(feature_names)}
    profile: dict[str, list[float]] = {}
    for var in SATELLITE_VARS:
        row: list[float] = []
        for lag in LAG_RANGE:
            name = f"{var}_lag{lag}"
            idx = index_map.get(name)
            if idx is not None:
                row.append(float(np.abs(shap_vals[:, idx]).mean()))
            else:
                row.append(0.0)
        profile[var] = row
    return profile


def cluster_shap_profile(
    shap_vals: np.ndarray, clusters: np.ndarray, feature_names: list[str]
) -> dict[int, dict[str, float]]:
    profile: dict[int, dict[str, float]] = {}
    for cluster in range(CLUSTER_K):
        mask = clusters == cluster
        if not np.any(mask):
            continue
        means = np.abs(shap_vals[mask]).mean(axis=0)
        profile[int(cluster)] = {f: float(v) for f, v in zip(feature_names, means)}
    return profile


def plot_global_bar(shap_vals: np.ndarray, feature_names: list[str], out_path) -> None:
    means = np.abs(shap_vals).mean(axis=0)
    order = np.argsort(means)[::-1][:20]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(np.arange(len(order)), means[order][::-1])
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([feature_names[i] for i in order][::-1], fontsize=9)
    ax.set_xlabel("Mean |SHAP|")
    ax.set_title("Global Feature Importance")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_lag_profile(profile: dict[str, list[float]], out_path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    lags = list(LAG_RANGE)
    for var, values in profile.items():
        ax.plot(lags, values, marker="o", label=var)
    ax.set_xlabel("Lag (months)")
    ax.set_ylabel("Mean |SHAP|")
    ax.set_title("Lag Profile by Variable")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run() -> None:
    path = PATHS["processed"] / "features.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    feature_cols = [c for c in get_feature_cols() if c in df.columns]
    if not feature_cols:
        raise ValueError("No features available for SHAP analysis.")

    all_shap: list[np.ndarray] = []
    all_clusters: list[np.ndarray] = []
    available_countries = set(df["country"].unique())
    folds = [c for c in COUNTRIES if c in available_countries]
    print(f"Computing SHAP values for {len(folds)} folds ...")
    for i, holdout in enumerate(folds, 1):
        model_path = PATHS["models"] / f"xgb_loco_{holdout}.json"
        if not model_path.exists():
            print(f"  [{i}/{len(folds)}] {holdout} — model not found, skipping")
            continue
        _, test_df = loco_split(df, holdout)
        clean = test_df.dropna(subset=feature_cols + ["target"])
        if clean.empty:
            print(f"  [{i}/{len(folds)}] {holdout} — empty test set, skipping")
            continue
        print(f"  [{i}/{len(folds)}] {holdout} — {len(clean)} rows ...")
        model = XGBRegressor()
        model.load_model(str(model_path))
        X = clean[feature_cols].to_numpy()
        all_shap.append(compute_shap_values(model, X))
        if "climate_cluster" in clean.columns:
            all_clusters.append(clean["climate_cluster"].to_numpy())
        print(f"    done")

    if not all_shap:
        raise RuntimeError("No fold models available for SHAP analysis.")

    shap_vals = np.concatenate(all_shap, axis=0)
    print(f"Aggregated SHAP: {shap_vals.shape} — saving outputs ...")
    PATHS["results"].mkdir(parents=True, exist_ok=True)
    PATHS["figures"].mkdir(parents=True, exist_ok=True)
    np.save(PATHS["results"] / "shap_values.npy", shap_vals)

    print("Plotting global bar ...")
    plot_global_bar(shap_vals, feature_cols, PATHS["figures"] / "shap_global_bar.png")
    print("Plotting lag profile ...")
    lag_profile = lag_shap_profile(shap_vals, feature_cols)
    plot_lag_profile(lag_profile, PATHS["figures"] / "shap_lag_profile.png")

    if all_clusters:
        clusters = np.concatenate(all_clusters, axis=0)
        cluster_profile = cluster_shap_profile(shap_vals, clusters, feature_cols)
        pd.DataFrame(cluster_profile).T.to_csv(PATHS["results"] / "shap_cluster_profile.csv")
        print("Saved cluster profile.")

    print("SHAP analysis complete. Outputs in results/ and figures/.")
    log.info("Saved SHAP outputs in results/ and figures/.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
