"""Data loading and data-quality metric computation for the road safety dataset."""

import pandas as pd
import streamlit as st

CSV_PATHS = {
    "caract": "caract-2024.csv",
    "lieux": "lieux-2024.csv",
    "usagers": "usagers-2024.csv",
    "vehicules": "vehicules-2024.csv",
}

# Categorical columns known to use -1 as a hidden "not specified" code,
# found during manual profiling (isna() does not detect these).
CATEGORICAL_COLUMNS = {
    "caract": ["lum", "agg", "int", "atm", "col"],
    "lieux": ["catr", "circ", "vosp", "prof", "plan", "surf", "infra", "situ"],
    "usagers": ["catu", "grav", "sexe", "trajet", "secu1", "secu2", "secu3", "locp", "etatp"],
    "vehicules": ["senc", "catv", "obs", "obsm", "choc", "manv", "motor"],
}

TABLE_LABELS = {
    "caract": "Characteristics (accidents)",
    "lieux": "Locations",
    "usagers": "Users",
    "vehicules": "Vehicles",
}


@st.cache_data(show_spinner="Chargement des fichiers CSV...")
def load_data():
    return {
        name: pd.read_csv(path, sep=";", encoding="latin-1", low_memory=False)
        for name, path in CSV_PATHS.items()
    }


def missing_report(df: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    """Per-column completeness: real NaN vs hidden -1 sentinel."""
    n = len(df)
    rows = []
    for col in df.columns:
        nan_pct = df[col].isna().mean() * 100
        hidden_pct = 0.0
        if col in cat_cols:
            hidden_pct = (df[col].astype(str).str.strip() == "-1").mean() * 100
        rows.append(
            {
                "column": col,
                "missing_nan_pct": round(nan_pct, 2),
                "hidden_-1_pct": round(hidden_pct, 2),
                "total_missing_pct": round(min(nan_pct + hidden_pct, 100.0), 2),
            }
        )
    return pd.DataFrame(rows).sort_values("total_missing_pct", ascending=False).reset_index(drop=True)


def completeness_score(missing_df: pd.DataFrame) -> float:
    return round(100 - missing_df["total_missing_pct"].mean(), 1)


def coordinate_anomalies(df_caract: pd.DataFrame) -> pd.DataFrame:
    out = df_caract.copy()
    out["lat_f"] = out["lat"].astype(str).str.replace(",", ".").astype(float)
    out["long_f"] = out["long"].astype(str).str.replace(",", ".").astype(float)
    out["is_null_island"] = (out["lat_f"] == 0) & (out["long_f"] == 0)
    out["is_out_of_bounds"] = (out["lat_f"].abs() > 90) | (out["long_f"].abs() > 180)
    return out


def age_anomalies(df_usagers: pd.DataFrame) -> pd.DataFrame:
    out = df_usagers.copy()
    out["age"] = 2024 - out["an_nais"]
    out["is_negative"] = out["age"] < 0
    out["is_over_110"] = out["age"] > 110
    return out


def vma_anomalies(df_lieux: pd.DataFrame) -> pd.DataFrame:
    out = df_lieux.copy()
    out["is_invalid_vma"] = (out["vma"] != -1) & ((out["vma"] <= 0) | (out["vma"] > 130))
    return out


def nbv_anomalies(df_lieux: pd.DataFrame) -> pd.Series:
    return df_lieux["nbv"].astype(str).str.strip()


def duplicate_report(df: pd.DataFrame, key_col: str | None = None) -> dict:
    n = len(df)
    exact_dupes = int(df.duplicated().sum())
    report = {
        "rows": n,
        "exact_duplicate_rows": exact_dupes,
        "exact_duplicate_pct": round(exact_dupes / n * 100, 3),
    }
    if key_col is not None:
        key_counts = df[key_col].value_counts()
        report["duplicate_key_rows"] = int((key_counts > 1).sum())
        cardinality = key_counts.value_counts().sort_index()
        cardinality.index.name = "rows_per_key"
        report["key_cardinality"] = cardinality
    return report


def validity_score(df_lieux: pd.DataFrame, df_usagers: pd.DataFrame, df_caract: pd.DataFrame) -> float:
    vma = vma_anomalies(df_lieux)
    nbv = nbv_anomalies(df_lieux)
    age = age_anomalies(df_usagers)
    coord = coordinate_anomalies(df_caract)

    invalid_counts = {
        "vma": vma["is_invalid_vma"].sum(),
        "nbv": (nbv == "#VALEURMULTI").sum(),
        "age": (age["is_negative"] | age["is_over_110"]).sum(),
        "coord": (coord["is_null_island"] | coord["is_out_of_bounds"]).sum(),
    }
    total_checked = len(df_lieux) * 2 + len(df_usagers) + len(df_caract)
    total_invalid = sum(invalid_counts.values())
    return round(100 - (total_invalid / total_checked * 100), 2)


def uniqueness_score(df: pd.DataFrame) -> float:
    return round(100 - df.duplicated().mean() * 100, 3)
