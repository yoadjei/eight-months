"""Join MAA admin1 incidence onto district_monthly via GADM admin1 name lookup."""

from __future__ import annotations

import pandas as pd
import geopandas as gpd

from src.config import COUNTRIES, PATHS

_MAA_FILES = {
    "ghana": "GhanaSubnational Unit-data.csv",
    "kenya": "Kenya-Subnational Unit-data.csv",
    "mali": "Mali-Subnational Unit-data.csv",
    "mozambique": "Mozam-Subnational Unit-data.csv",
    "uganda": "Uganda-Subnational Unit-data.csv",
}

# MAA name → GADM NAME_1 for countries where admin1 levels match
_NAME_FIXES: dict[str, dict[str, str]] = {
    "mali": {
        "Segou": "Ségou",
        "Tombouctou": "Timbuktu",
    },
    "kenya": {
        "Nairobi City": "Nairobi",
        "Taita/taveta": "Taita Taveta",
        "Murangâa": "Murang'a",
        "Murang��a": "Murang'a",
    },
    "ghana": {
        "Northern East": "North East",
        "Nampula": None,  # data error in MAA Ghana file — drop
    },
    "mozambique": {
        "Niassa": "Nassa",
        "Cidade De Maputo": "Maputo City",
    },
}

# Uganda MAA uses 4 regions; GADM NAME_1 = individual districts
# Map each GADM district name → MAA region name
_UGANDA_DISTRICT_TO_REGION: dict[str, str] = {
    # Central
    "Kampala": "Central", "Wakiso": "Central", "Mukono": "Central",
    "Kayunga": "Central", "Kalangala": "Central", "Luwero": "Central",
    "Nakasongola": "Central", "Kiboga": "Central", "Mubende": "Central",
    "Mpigi": "Central", "Sembabule": "Central", "Masaka": "Central",
    "Rakai": "Central", "Lake Victoria": "Central",
    # Eastern
    "Jinja": "Eastern", "Iganga": "Eastern", "Bugiri": "Eastern",
    "Mayuge": "Eastern", "Pallisa": "Eastern", "Kamuli": "Eastern",
    "Soroti": "Eastern", "Kumi": "Eastern", "Katakwi": "Eastern",
    "Kapchorwa": "Eastern", "Sironko": "Eastern", "Mbale": "Eastern",
    "Tororo": "Eastern", "Busia": "Eastern", "Kaberamaido": "Eastern",
    # Northern
    "Gulu": "Northern", "Kitgum": "Northern", "Pader": "Northern",
    "Lira": "Northern", "Apac": "Northern", "Moroto": "Northern",
    "Kotido": "Northern", "Nakapiripirit": "Northern", "Arua": "Northern",
    "Nebbi": "Northern", "Moyo": "Northern", "Adjumani": "Northern",
    "Yumbe": "Northern",
    # Western
    "Mbarara": "Western", "Bushenyi": "Western", "Ntungamo": "Western",
    "Rukungiri": "Western", "Kanungu": "Western", "Kabale": "Western",
    "Kisoro": "Western", "Kasese": "Western", "Kabarole": "Western",
    "Kamwenge": "Western", "Kyenjojo": "Western", "Bundibugyo": "Western",
    "Hoima": "Western", "Masindi": "Western", "Kibale": "Western",
    "Lake Albert": "Western",
}


def _load_maa(country: str) -> pd.DataFrame:
    """Load MAA CSV, normalize names, return (admin1_name, year, incidence_per_1000)."""
    path = PATHS["raw"] / "malaria_atlas" / _MAA_FILES[country]
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    df = df[df["Admin Level"] == "admin1"][["Name", "Year", "Value"]].copy()
    df.columns = pd.Index(["admin1_name", "year", "incidence_per_1000"])
    # normalize curly apostrophes and other unicode punctuation to ASCII equivalents
    df["admin1_name"] = (
        df["admin1_name"].str.strip()
        .str.replace("’", "'", regex=False)
        .str.replace("‘", "'", regex=False)
    )

    fixes = _NAME_FIXES.get(country, {})
    df["admin1_name"] = df["admin1_name"].map(lambda n: fixes.get(n, n))
    df = df[df["admin1_name"].notna()].reset_index(drop=True)

    return df


def _build_admin1_lookup(country: str) -> pd.DataFrame:
    """Return DataFrame mapping district_id → admin1_name from GADM."""
    gadm_path = PATHS["raw"] / "gadm" / f"{country}_admin2.gpkg"
    gdf = gpd.read_file(gadm_path, layer="ADM_ADM_2")[["GID_2", "NAME_1"]].copy()
    gdf.columns = pd.Index(["district_id", "admin1_name"])
    gdf["admin1_name"] = gdf["admin1_name"].str.strip()
    result = pd.DataFrame(gdf)

    if country == "uganda":
        result["admin1_name"] = result["admin1_name"].map(
            lambda n: _UGANDA_DISTRICT_TO_REGION.get(n, n)
        )

    return result


def build_incidence_panel() -> pd.DataFrame:
    """Return long-form incidence table: district_id, country, year, incidence_per_1000."""
    chunks: list[pd.DataFrame] = []
    for country in COUNTRIES:
        maa = _load_maa(country)
        lookup = _build_admin1_lookup(country)

        unmatched = set(maa["admin1_name"]) - set(lookup["admin1_name"])
        if unmatched:
            print(f"Warning [{country}]: still unmatched MAA names: {unmatched}")

        district_incidence = lookup.merge(maa, on="admin1_name", how="left")
        district_incidence["country"] = country
        chunks.append(
            district_incidence[["district_id", "country", "year", "incidence_per_1000"]]
        )

    return pd.concat(chunks, ignore_index=True)


def run() -> None:
    """Join incidence onto district_monthly.parquet and overwrite."""
    processed_dir = PATHS["processed"]
    panel_path = processed_dir / "district_monthly.parquet"

    print("Loading district_monthly.parquet ...")
    dm = pd.read_parquet(panel_path)

    if "incidence_per_1000" in dm.columns:
        dm = dm.drop(columns=["incidence_per_1000"])

    print("Building incidence panel from MAA data ...")
    incidence = build_incidence_panel()
    print(f"  Incidence panel: {len(incidence):,} rows")

    dm = dm.merge(incidence, on=["district_id", "country", "year"], how="left")
    missing = dm["incidence_per_1000"].isna().sum()
    total = len(dm)
    print(f"  Joined: {total:,} rows | missing incidence: {missing:,} ({missing/total:.1%})")

    dm.to_parquet(panel_path, index=False)
    print(f"Wrote updated district_monthly.parquet to {processed_dir}")


if __name__ == "__main__":
    run()
