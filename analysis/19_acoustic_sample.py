"""Acoustic sample."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "19"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

INPUT_PATH = PROJECT_DIR / "work" / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

TYPOLOGY_PATH = SCRIPT_DIR / "site_typology.csv"

TABLE_DIR = ANALYSIS_DIR / "outcome" / "tables"

ACOUSTIC_COLS = [
    "laeq_a",
    "l5_l95_a",
    "loudness_n",
    "sharpness_s",
    "roughness_r",
    "fluctuation_f",
    "tonality_tc",
]

CORE_OUTCOMES = [
    ("overall_soundscape", "Overall soundscape"),
    ("isop", "ISO pleasantness"),
    ("soundscape_appropriateness", "Soundscape appropriateness"),
    ("perceived_loudness", "Perceived loudness"),
    ("pleasant", "Pleasant"),
    ("chaotic", "Chaotic"),
    ("visit_frequency_desired", "Desired revisit frequency"),
]


def load() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    typ = pd.read_csv(TYPOLOGY_PATH)
    # typology table keys vary; try common columns.
    join_col = "site_key" if "site_key" in typ.columns else typ.columns[0]
    type_col = (
        "space_type"
        if "space_type" in typ.columns
        else ("type" if "type" in typ.columns else typ.columns[-1])
    )
    df = df.merge(
        typ[[join_col, type_col]].rename(columns={join_col: "site_key", type_col: "space_type"}),
        on="site_key",
        how="left",
    )
    return df


def sample_filter_full(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(subset=["who5_group", "site_key"]).copy()


def sample_filter_acoustic(df: pd.DataFrame) -> pd.DataFrame:
    cc = df.dropna(subset=["who5_group", "site_key"] + ACOUSTIC_COLS).copy()
    return cc


def describe(df: pd.DataFrame, label: str) -> dict:
    out: dict = {"sample": label, "n_total": len(df), "n_sites": df["site_key"].nunique()}
    out["n_lw"] = int((df["who5_group"] == "LW").sum())
    out["n_hw"] = int((df["who5_group"] == "HW").sum())
    out["pct_lw"] = round(100 * out["n_lw"] / out["n_total"], 1)
    out["pct_china"] = round(100 * (df["region_world"] == "China").sum() / len(df), 1)
    out["pct_europe"] = round(100 * (df["region_world"] == "Europe").sum() / len(df), 1)
    if "space_type" in df.columns:
        out["pct_green"] = round(
            100
            * (df["space_type"].astype(str).str.lower().isin(["green", "restorative"])).sum()
            / len(df),
            1,
        )
        out["pct_built"] = round(100 - out["pct_green"], 1)
    out["who5_mean"] = round(pd.to_numeric(df["who5_percent"], errors="coerce").mean(), 2)
    out["who5_sd"] = round(pd.to_numeric(df["who5_percent"], errors="coerce").std(ddof=1), 2)
    age = pd.to_numeric(df.get("age"), errors="coerce")
    out["age_mean"] = round(age.mean(), 1) if age.notna().any() else None
    out["age_sd"] = round(age.std(ddof=1), 1) if age.notna().any() else None
    if "gender" in df.columns:
        out["pct_female"] = round(
            100
            * (df["gender"].astype(str).str.lower().isin(["female", "f", "女"])).sum()
            / len(df),
            1,
        )
    for col, lab in CORE_OUTCOMES:
        v = pd.to_numeric(df.get(col), errors="coerce")
        out[f"mean_{col}"] = round(v.mean(), 3) if v.notna().any() else None
    return out


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    full = sample_filter_full(df)
    cc = sample_filter_acoustic(df)
    summary = pd.DataFrame(
        [
            describe(full, "Perceptual sample (full)"),
            describe(cc, "Acoustic complete-case sample"),
        ]
    )
    diff = {"sample": "Difference (complete-case − full)"}
    for col in summary.columns:
        if col == "sample":
            continue
        a = summary.loc[1, col]
        b = summary.loc[0, col]
        if isinstance(a, (int, float, np.floating, np.integer)) and isinstance(
            b, (int, float, np.floating, np.integer)
        ):
            diff[col] = round(a - b, 3) if a is not None and b is not None else None
        else:
            diff[col] = None
    summary = pd.concat([summary, pd.DataFrame([diff])], ignore_index=True)
    summary.to_csv(TABLE_DIR / "subsample_balance.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
