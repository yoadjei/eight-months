from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# fixed country roster for loco; we keep this explicit to avoid accidental drift.
COUNTRIES = ["mali", "uganda", "kenya", "ghana", "mozambique"]

CLIMATE_ZONES = {
    "mali": "sahel",
    "uganda": "east_highlands",
    "kenya": "east_lowlands",
    "ghana": "west_humid",
    "mozambique": "southern",
}

FALLBACKS = {
    "mali": "burkina_faso",
    "kenya": "tanzania",
    "mozambique": "zambia",
}

# Bounding boxes as (west, south, east, north) for spatial filtering of satellite data.
COUNTRY_BBOXES = {
    "ghana": (-3.3, 4.7, 1.2, 11.2),
    "kenya": (33.9, -4.7, 41.9, 5.0),
    "uganda": (29.6, -1.5, 35.0, 4.2),
    "mali": (-12.2, 10.1, 4.3, 25.0),
    "mozambique": (30.2, -26.9, 40.8, -10.5),
}

MODIS_PRODUCTS = {
    "lst": "MOD11C3",
    "ndvi": "MOD13C2",
}

SATELLITE_VARS = ["chirps", "lst", "ndvi", "humidity"]

# lag 1..8 months feeds the biological lead-time hypothesis.
LAG_RANGE = range(1, 9)

# short and medium windows capture seasonal buildup without too much leakage.
ROLLING_WINDOWS = [3, 6]

ROLLING_STATS = ["mean", "std"]

CLUSTER_K = 5

# phase-1 quality gates for country/district coverage.
MIN_YEARS = 10
MIN_DISTRICTS = 15
MIN_DISTRICT_YEARS = 3
MAX_MISSING_FRAC = 0.30

EXCLUSION_RULES = {
    "missing_incidence": "incidence record missing from MAA",
    "high_cloud_gap": f">{MAX_MISSING_FRAC*100:.0f}% monthly satellite obs missing",
    "few_years": f"district has <{MIN_DISTRICT_YEARS} years of records",
    "coverage_gate": f"country fails phase 1 gate (<{MIN_YEARS} yrs or <{MIN_DISTRICTS} districts)",
}

TEMPORAL_SPLIT_YEAR = 2018

# central path registry so every script writes to the same project layout.
PATHS = {
    "raw": ROOT / "data" / "raw",
    "slabs": ROOT / "data" / "processed" / "slabs",
    "processed": ROOT / "data" / "processed",
    "results": ROOT / "results",
    "figures": ROOT / "figures",
    "models": ROOT / "results" / "models",
}

XGB_BASE_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "device": "cpu",
    "objective": "reg:squarederror",
    "random_state": 42,
}

OPTUNA_TRIALS = 50

OPTUNA_SEARCH_SPACE = {
    "max_depth": (3, 8),
    "learning_rate": (0.01, 0.2),
    "subsample": (0.6, 1.0),
    "colsample_bytree": (0.5, 1.0),
}

FEATURE_GROUPS = {
    "lags": [f"{v}_lag{i}" for v in SATELLITE_VARS for i in LAG_RANGE],
    "rolling": [
        f"{v}_roll{w}_{s}"
        for v in SATELLITE_VARS
        for w in ROLLING_WINDOWS
        for s in ROLLING_STATS
    ],
    "seasonal": ["month_sin", "month_cos"],
    "cluster": ["climate_cluster"],
}
