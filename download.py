"""phase-2 data acquisition helpers and orchestration.

this module keeps download logic in one place so phase-2 can be launched with a
single command once credentials are available.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import requests
from tqdm import tqdm

from src.config import COUNTRIES, PATHS

DEFAULT_START_YEAR = 2000
DEFAULT_END_YEAR = 2022
DEFAULT_DATASETS = ("chirps", "modis_lst", "modis_ndvi", "era5", "gadm", "maa")
RETRY_ATTEMPTS = 3
CHECKPOINT_FILE = "download_checkpoint.json"


def _ensure_dir(path: Path) -> Path:
    # small helper to keep directory creation consistent across download targets.
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_checkpoint(raw_dir: Path) -> set[tuple[str, int, int]]:
    """load completed (dataset, year, month) tuples from checkpoint file."""
    cp_path = raw_dir / CHECKPOINT_FILE
    if not cp_path.exists():
        return set()
    try:
        entries = json.loads(cp_path.read_text(encoding="utf-8"))
        return {(e["dataset"], e["year"], e["month"]) for e in entries if e.get("status") == "downloaded"}
    except Exception:
        return set()


def _append_checkpoint(raw_dir: Path, dataset: str, year: int, month: int) -> None:
    """append one completed download to the checkpoint file (safe incremental write)."""
    cp_path = raw_dir / CHECKPOINT_FILE
    entries: list[dict] = []
    if cp_path.exists():
        try:
            entries = json.loads(cp_path.read_text(encoding="utf-8"))
        except Exception:
            entries = []
    entries.append({"dataset": dataset, "year": year, "month": month, "status": "downloaded"})
    cp_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def ensure_raw_layout() -> None:
    # keep the raw directory tree consistent before any long-running pull starts.
    for subdir in (
        "chirps",
        "modis_lst",
        "modis_ndvi",
        "era5",
        "malaria_atlas",
        "gadm",
    ):
        _ensure_dir(PATHS["raw"] / subdir)


def download_chirps(year: int, month: int) -> Path:
    """Download one CHIRPS monthly raster archive via HTTP streaming."""
    out_dir = _ensure_dir(PATHS["raw"] / "chirps")
    filename = f"chirps-v2.0.{year}.{month:02d}.tif.gz"
    out_path = out_dir / filename
    if out_path.exists():
        # skip already-downloaded files (equivalent to wget -nc)
        return out_dir
    url = (
        "https://data.chc.ucsb.edu/products/CHIRPS-2.0/africa_monthly/tifs/"
        + filename
    )
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    with open(out_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    return out_dir


def _earthaccess_download_cmg(short_name: str, year: int, month: int, subdir: str) -> Path:
    """download modis cmg global monthly product via earthaccess."""
    try:
        import earthaccess
    except ImportError as exc:
        raise ImportError("earthaccess is required for MODIS downloads.") from exc

    out_dir = _ensure_dir(PATHS["raw"] / subdir / str(year))

    for strategy in ("persist", "environment", "netrc"):
        try:
            auth = earthaccess.login(strategy=strategy)
            if auth.authenticated:
                break
        except Exception:
            continue

    results = earthaccess.search_data(
        short_name=short_name,
        version="061",
        temporal=(f"{year}-{month:02d}-01", f"{year}-{month:02d}-28"),
        count=5,
    )
    if not results:
        print(f"  [{subdir}] {year}/{month:02d}: no granules found")
        return out_dir

    print(f"  [{subdir}] {year}/{month:02d}: downloading {len(results)} granule(s)")
    earthaccess.download(results, str(out_dir))
    return out_dir


def download_modis_lst(year: int, month: int) -> Path:
    """Download MOD11C3 global monthly LST."""
    return _earthaccess_download_cmg("MOD11C3", year, month, "modis_lst")


def download_modis_ndvi(year: int, month: int) -> Path:
    """Download MOD13C2 global monthly NDVI."""
    return _earthaccess_download_cmg("MOD13C2", year, month, "modis_ndvi")


def download_era5_humidity(year: int) -> Path:
    """Download ERA5 monthly humidity proxy (2m dewpoint) as NetCDF via CDS API."""
    try:
        import cdsapi
    except ImportError as exc:
        raise ImportError("cdsapi is required for ERA5 download.") from exc

    out_dir = _ensure_dir(PATHS["raw"] / "era5")
    out_path = out_dir / f"era5_humidity_{year}.nc"
    client = cdsapi.Client()
    client.retrieve(
        "reanalysis-era5-single-levels-monthly-means",
        {
            "product_type": "monthly_averaged_reanalysis",
            "variable": "2m_dewpoint_temperature",
            "year": str(year),
            "month": [f"{m:02d}" for m in range(1, 13)],
            "time": "00:00",
            "area": [20, -20, -35, 55],  # North, West, South, East (Africa bbox)
            "format": "netcdf",
        },
        str(out_path),
    )
    return out_path


def download_maa_incidence() -> str:
    """Return guidance for MAA incidence retrieval.

    The upstream source does not expose a stable unauthenticated Python API.
    """
    return (
        # this keeps the workflow explicit until we wire an official api client.
        "Download MAA incidence from malariaatlas.org explorer or via the "
        "malariaAtlas R package and place CSV files in data/raw/malaria_atlas/."
    )


def check_earthaccess_credentials() -> bool:
    # earthaccess handles token reuse; this call fails fast when auth is missing.
    try:
        import earthaccess

        for strategy in ("persist", "environment", "netrc"):
            try:
                auth = earthaccess.login(strategy=strategy)
                if auth.authenticated:
                    return True
            except Exception:
                continue
        return False
    except Exception:
        return False


def check_cds_credentials() -> bool:
    # cdsapi needs ~/.cdsapirc or env vars to authenticate.
    try:
        import cdsapi

        _ = cdsapi.Client(quiet=True)
        return True
    except Exception:
        return False


def _iter_year_month(start_year: int, end_year: int) -> Iterable[tuple[int, int]]:
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            yield year, month


def build_phase2_plan(
    countries: list[str] | None = None,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
) -> dict:
    use_countries = countries or COUNTRIES
    years = list(range(start_year, end_year + 1))
    plan: dict[str, dict[str, int | list[str]]] = {}

    if "chirps" in datasets:
        plan["chirps"] = {"months": len(years) * 12}
    if "modis_lst" in datasets:
        plan["modis_lst"] = {"month_jobs": len(years) * 12}
    if "modis_ndvi" in datasets:
        plan["modis_ndvi"] = {"month_jobs": len(years) * 12}
    if "era5" in datasets:
        plan["era5"] = {"year_jobs": len(years)}
    if "gadm" in datasets:
        plan["gadm"] = {"countries": len(use_countries)}
    if "maa" in datasets:
        plan["maa"] = {"countries": len(use_countries)}

    return {
        "countries": use_countries,
        "start_year": start_year,
        "end_year": end_year,
        "datasets": list(datasets),
        "plan": plan,
    }


def _retry(callable_fn, *args, retries: int = RETRY_ATTEMPTS, delay_sec: float = 1.0):
    # bounded retry covers transient network failures during long phase-2 pulls.
    last_exc = None
    for _ in range(retries):
        try:
            return callable_fn(*args)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(delay_sec)
    raise RuntimeError(f"download failed after {retries} attempts: {args}") from last_exc


def _write_manifest(entries: list[dict]) -> Path:
    manifest_path = PATHS["raw"] / "download_manifest.json"
    _ensure_dir(PATHS["raw"])
    manifest_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return manifest_path


def run_phase2_download(
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
    dry_run: bool = True,
    max_workers: int = 4,
) -> list[dict]:
    """run phase-2 acquisition jobs with optional dry-run mode."""
    ensure_raw_layout()
    years = list(range(start_year, end_year + 1))
    manifest: list[dict] = []

    if "chirps" in datasets:
        chirps_jobs = list(_iter_year_month(start_year, end_year))
        if dry_run:
            manifest.append({"dataset": "chirps", "status": "planned", "jobs": len(chirps_jobs)})
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    pool.submit(_retry, download_chirps, year, month): (year, month)
                    for year, month in chirps_jobs
                }
                with tqdm(total=len(futures), desc="chirps", unit="month") as bar:
                    for fut in as_completed(futures):
                        year, month = futures[fut]
                        fut.result()
                        bar.set_postfix(year=year, month=month)
                        bar.update(1)
                        manifest.append(
                            {
                                "dataset": "chirps",
                                "status": "downloaded",
                                "year": year,
                                "month": month,
                            }
                        )

    if "era5" in datasets:
        if dry_run:
            manifest.append({"dataset": "era5", "status": "planned", "jobs": len(years)})
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {pool.submit(_retry, download_era5_humidity, year): year for year in years}
                with tqdm(total=len(futures), desc="era5", unit="year") as bar:
                    for fut in as_completed(futures):
                        year = futures[fut]
                        fut.result()
                        bar.set_postfix(year=year)
                        bar.update(1)
                        manifest.append({"dataset": "era5", "status": "downloaded", "year": year})

    for dataset_name, fn in (
        ("modis_lst", download_modis_lst),
        ("modis_ndvi", download_modis_ndvi),
    ):
        if dataset_name not in datasets:
            continue
        ym_jobs = list(_iter_year_month(start_year, end_year))
        if dry_run:
            manifest.append({"dataset": dataset_name, "status": "planned", "jobs": len(ym_jobs)})
        else:
            completed = _load_checkpoint(PATHS["raw"])
            pending_jobs = [(y, m) for y, m in ym_jobs if (dataset_name, y, m) not in completed]
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    pool.submit(_retry, fn, year, month): (year, month)
                    for year, month in pending_jobs
                }
                with tqdm(total=len(ym_jobs), initial=len(completed), desc=dataset_name, unit="month") as bar:
                    for fut in as_completed(futures):
                        year, month = futures[fut]
                        fut.result()
                        _append_checkpoint(PATHS["raw"], dataset_name, year, month)
                        bar.set_postfix(year=year, month=month)
                        bar.update(1)
                        manifest.append({"dataset": dataset_name, "status": "downloaded", "year": year, "month": month})
            # include already-completed entries in manifest for full picture
            for year, month in ym_jobs:
                if (dataset_name, year, month) in completed:
                    manifest.append({"dataset": dataset_name, "status": "downloaded", "year": year, "month": month})

    if "gadm" in datasets:
        manifest.append(
            {
                "dataset": "gadm",
                "status": "manual_required",
                "note": "download admin-2 boundaries and place in data/raw/gadm/",
            }
        )

    if "maa" in datasets:
        manifest.append(
            {
                "dataset": "maa",
                "status": "manual_required",
                "note": download_maa_incidence(),
            }
        )

    _write_manifest(manifest)
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="phase-2 data acquisition runner")
    parser.add_argument("--start-year", type=int, default=DEFAULT_START_YEAR)
    parser.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    parser.add_argument("--countries", nargs="*", default=COUNTRIES)
    parser.add_argument("--datasets", nargs="*", default=list(DEFAULT_DATASETS))
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--check-creds", action="store_true")
    return parser.parse_args()


def run() -> None:
    args = _parse_args()
    datasets = tuple(args.datasets)

    if args.check_creds:
        earth_ok = check_earthaccess_credentials()
        cds_ok = check_cds_credentials()
        print(json.dumps({"earthaccess_ok": earth_ok, "cds_ok": cds_ok}, indent=2))
        return

    plan = build_phase2_plan(
        countries=args.countries,
        start_year=args.start_year,
        end_year=args.end_year,
        datasets=datasets,
    )
    print(json.dumps({"phase2_plan": plan}, indent=2))

    manifest = run_phase2_download(
        start_year=args.start_year,
        end_year=args.end_year,
        datasets=datasets,
        dry_run=not args.execute,
        max_workers=args.max_workers,
    )
    print(json.dumps({"manifest_entries": len(manifest), "execute": bool(args.execute)}, indent=2))


if __name__ == "__main__":
    run()
