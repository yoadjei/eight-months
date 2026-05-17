"""Training, tuning, and evaluation for XGBoost malaria forecasting."""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from scipy.stats import ConstantInputWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.config import (
    COUNTRIES,
    FEATURE_GROUPS,
    OPTUNA_SEARCH_SPACE,
    OPTUNA_TRIALS,
    PATHS,
    TEMPORAL_SPLIT_YEAR,
    XGB_BASE_PARAMS,
)

log = logging.getLogger(__name__)


def get_feature_cols() -> list[str]:
    # flatten ordered feature groups into a single model-ready column list.
    cols: list[str] = []
    for _, group_cols in FEATURE_GROUPS.items():
        cols.extend(group_cols)
    return cols


def loco_split(df: pd.DataFrame, holdout_country: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = df[df["country"] != holdout_country].copy()
    test_df = df[df["country"] == holdout_country].copy()
    return train_df, test_df


def temporal_split(df: pd.DataFrame, split_year: int = TEMPORAL_SPLIT_YEAR) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = df[df["year"] < split_year].copy()
    test_df = df[df["year"] >= split_year].copy()
    return train_df, test_df


def _safe_corr(fn, a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    with warnings.catch_warnings():
        # scipy warns on near-constant vectors; we treat those as 0 correlation.
        warnings.simplefilter("ignore", ConstantInputWarning)
        return float(fn(a, b)[0])


def compute_metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    # model operates on log scale; evaluation is reported on original incidence scale.
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    threshold = float(np.quantile(y_true, 0.75)) if len(y_true) > 0 else 0.0
    true_outbreak = y_true >= threshold
    pred_outbreak = y_pred >= threshold
    recall = float((true_outbreak & pred_outbreak).sum() / max(true_outbreak.sum(), 1))
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "pearson": _safe_corr(pearsonr, y_true, y_pred),
        "spearman": _safe_corr(spearmanr, y_true, y_pred),
        "outbreak_recall": recall,
    }


def tune_hyperparameters(train_df: pd.DataFrame, feature_cols: list[str], n_trials: int = OPTUNA_TRIALS) -> dict:
    try:
        import optuna
    except ImportError:
        log.warning("Optuna unavailable; using base params.")
        return dict(XGB_BASE_PARAMS)

    train_df = train_df.dropna(subset=feature_cols + ["target"]).copy()
    if train_df.empty:
        return dict(XGB_BASE_PARAMS)

    X = train_df[feature_cols].values
    y = train_df["target"].values

    def objective(trial: "optuna.Trial") -> float:
        params = dict(XGB_BASE_PARAMS)
        params["max_depth"] = trial.suggest_int("max_depth", *OPTUNA_SEARCH_SPACE["max_depth"])
        params["learning_rate"] = trial.suggest_float(
            "learning_rate",
            *OPTUNA_SEARCH_SPACE["learning_rate"],
            log=True,
        )
        params["subsample"] = trial.suggest_float("subsample", *OPTUNA_SEARCH_SPACE["subsample"])
        params["colsample_bytree"] = trial.suggest_float(
            "colsample_bytree",
            *OPTUNA_SEARCH_SPACE["colsample_bytree"],
        )
        # cap trees during search so tuning stays tractable on cpu.
        params["n_estimators"] = min(params["n_estimators"], 200)
        model = XGBRegressor(**params)
        model.fit(X, y, verbose=False)
        pred = model.predict(X)
        return mean_squared_error(y, pred)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    best = dict(XGB_BASE_PARAMS)
    best.update(study.best_params)
    return best


def train_xgb(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    tune: bool = True,
    model_params: dict | None = None,
) -> tuple[XGBRegressor, np.ndarray]:
    train_clean = train_df.dropna(subset=feature_cols + ["target"]).copy()
    test_clean = test_df.dropna(subset=feature_cols + ["target"]).copy()

    if train_clean.empty or test_clean.empty:
        model = XGBRegressor(**XGB_BASE_PARAMS)
        return model, np.array([])

    params = dict(XGB_BASE_PARAMS)
    if tune:
        params = tune_hyperparameters(train_clean, feature_cols)
    if model_params:
        params.update(model_params)

    # keep tests and smoke runs fast on synthetic or small datasets.
    if len(train_clean) < 5000:
        params["n_estimators"] = min(int(params.get("n_estimators", 500)), 120)

    model = XGBRegressor(**params)
    model.fit(train_clean[feature_cols].values, train_clean["target"].values, verbose=False)
    preds = model.predict(test_clean[feature_cols].values)
    return model, preds


def run_loco_cv(df: pd.DataFrame, feature_cols: list[str], tune: bool = True) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    model_dir = PATHS["models"]
    model_dir.mkdir(parents=True, exist_ok=True)

    available_countries = set(df["country"].unique())
    available = [c for c in COUNTRIES if c in available_countries]
    for holdout in available:
        train_df, test_df = loco_split(df, holdout)
        model, preds = train_xgb(train_df, test_df, feature_cols, tune=tune)
        test_clean = test_df.dropna(subset=feature_cols + ["target"])
        if len(preds) == 0 or test_clean.empty:
            continue
        metrics = compute_metrics(test_clean["target"].values, preds)
        metrics["split"] = "loco"
        metrics["holdout_country"] = holdout
        rows.append(metrics)
        model.get_booster().save_model(str(model_dir / f"xgb_loco_{holdout}.json"))
    return pd.DataFrame(rows)


def run_temporal_holdout(df: pd.DataFrame, feature_cols: list[str], tune: bool = False) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    available_countries = set(df["country"].unique())
    available = [c for c in COUNTRIES if c in available_countries]
    for country in available:
        subset = df[df["country"] == country].copy()
        train_df, test_df = temporal_split(subset, TEMPORAL_SPLIT_YEAR)
        if train_df.empty or test_df.empty:
            continue
        _, preds = train_xgb(train_df, test_df, feature_cols, tune=tune)
        test_clean = test_df.dropna(subset=feature_cols + ["target"])
        if len(preds) == 0 or test_clean.empty:
            continue
        metrics = compute_metrics(test_clean["target"].values, preds)
        metrics["split"] = "temporal"
        metrics["holdout_country"] = country
        rows.append(metrics)
    return pd.DataFrame(rows)


def run() -> None:
    processed = PATHS["processed"] / "features.parquet"
    results_dir = PATHS["results"]
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(processed)
    feature_cols = [c for c in get_feature_cols() if c in df.columns]
    if not feature_cols:
        raise ValueError("No model features found in features dataset.")

    loco = run_loco_cv(df, feature_cols, tune=False)
    temporal = run_temporal_holdout(df, feature_cols, tune=False)
    all_metrics = pd.concat([loco, temporal], ignore_index=True)
    all_metrics.to_csv(results_dir / "metrics.csv", index=False)
    log.info("Saved model metrics to results/metrics.csv")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
