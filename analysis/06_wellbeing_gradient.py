"""Wellbeing gradient."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf

from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "06"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

INPUT_PATH = PROJECT_DIR / "work" / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

TABLE_DIR = ANALYSIS_DIR / "outcome" / "tables"

OUTCOMES = [
    ("traffic_noise", "Traffic noise", "Sound source perception"),
    ("human_sounds", "Human sounds", "Sound source perception"),
    ("natural_sounds", "Natural sounds", "Sound source perception"),
    ("other_noise", "Other noise", "Sound source perception"),
    ("isop", "ISO pleasantness", "ISO coordinates"),
    ("isoe", "ISO eventfulness", "ISO coordinates"),
    ("pleasant", "Pleasant", "Affective quality"),
    ("chaotic", "Chaotic", "Affective quality"),
    ("vibrant", "Vibrant", "Affective quality"),
    ("uneventful", "Uneventful", "Affective quality"),
    ("calm", "Calm", "Affective quality"),
    ("annoying", "Annoying", "Affective quality"),
    ("eventful", "Eventful", "Affective quality"),
    ("monotonous", "Monotonous", "Affective quality"),
    ("overall_soundscape", "Overall soundscape", "Integrated evaluation"),
    ("soundscape_appropriateness", "Soundscape appropriateness", "Integrated evaluation"),
    ("perceived_loudness", "Perceived loudness", "Integrated evaluation"),
    ("visit_frequency_current", "Current visit frequency", "Visit behaviour"),
    ("visit_frequency_desired", "Desired visit frequency", "Visit behaviour"),
]


def zscore(series: pd.Series) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce")
    sd = x.std(ddof=0)
    return (x - x.mean()) / sd if sd and np.isfinite(sd) else pd.Series(np.nan, index=series.index)


def bh_q(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    out = pd.Series(np.nan, index=values.index, dtype="float")
    mask = values.notna()
    if mask.any():
        out.loc[mask] = multipletests(values.loc[mask], method="fdr_bh")[1]
    return out


def gradient_models(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome, label, group in OUTCOMES:
        d = df[[outcome, "who5_percent", "region_world", "site_key"]].dropna().copy()
        d["z_who5"] = zscore(d["who5_percent"])
        d["z_outcome"] = zscore(d[outcome])
        for model_name, formula in {
            "unadjusted": "z_outcome ~ z_who5",
            "region_adjusted": "z_outcome ~ z_who5 + C(region_world)",
            "site_adjusted": "z_outcome ~ z_who5 + C(site_key)",
        }.items():
            model = smf.ols(formula, data=d).fit(
                cov_type="cluster", cov_kwds={"groups": d["site_key"]}
            )
            rows.append(
                {
                    "outcome": outcome,
                    "label": label,
                    "outcome_group": group,
                    "model": model_name,
                    "n": int(model.nobs),
                    "site_n": int(d["site_key"].nunique()),
                    "std_beta_per_sd_who5": model.params["z_who5"],
                    "ci_low": model.conf_int().loc["z_who5", 0],
                    "ci_high": model.conf_int().loc["z_who5", 1],
                    "p": model.pvalues["z_who5"],
                    "r_squared": model.rsquared,
                }
            )
    out = pd.DataFrame(rows)
    out["q"] = out.groupby("model", group_keys=False)["p"].apply(bh_q)
    return out


def who5_bins(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["who5_quintile"] = pd.qcut(out["who5_percent"], q=5, duplicates="drop")
    rows = []
    for outcome, label, group in OUTCOMES:
        summary = (
            out.groupby("who5_quintile", observed=True)[outcome]
            .agg(n="count", mean="mean", sd="std")
            .reset_index()
        )
        summary["who5_quintile"] = summary["who5_quintile"].astype(str)
        summary["outcome"] = outcome
        summary["label"] = label
        summary["outcome_group"] = group
        rows.append(summary)
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_PATH)
    models = gradient_models(df)
    bins = who5_bins(df)
    models.to_csv(TABLE_DIR / "who5_gradient_models.csv", index=False, encoding="utf-8-sig")
    bins.to_csv(TABLE_DIR / "who5_quintile_descriptives.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
