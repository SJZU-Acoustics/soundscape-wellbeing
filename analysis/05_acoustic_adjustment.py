"""Acoustic adjustment."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf

from scipy import stats

from statsmodels.stats.multitest import multipletests


SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "05"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

INPUT_PATH = PROJECT_DIR / "work" / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

OUTCOME_DIR = ANALYSIS_DIR / "outcome"

TABLE_DIR = OUTCOME_DIR / "tables"

ACOUSTIC_PREDICTORS = [
    ("laeq_a", "LAeq"),
    ("l10_l90_a", "L10-L90 spread"),
    ("loudness_n", "Loudness"),
    ("sharpness_s", "Sharpness"),
    ("roughness_r", "Roughness"),
    ("fluctuation_f", "Fluctuation strength"),
    ("tonality_tc", "Tonality"),
]

PERCEPTUAL_OUTCOMES = [
    ("perceived_loudness", "Perceived loudness", "Integrated evaluation"),
    ("overall_soundscape", "Overall soundscape", "Integrated evaluation"),
    ("soundscape_appropriateness", "Soundscape appropriateness", "Integrated evaluation"),
    ("isop", "ISO pleasantness", "ISO coordinates"),
    ("pleasant", "Pleasant", "Affective quality"),
    ("chaotic", "Chaotic", "Affective quality"),
    ("annoying", "Annoying", "Affective quality"),
    ("calm", "Calm", "Affective quality"),
    ("vibrant", "Vibrant", "Affective quality"),
    ("traffic_noise", "Traffic noise", "Sound source perception"),
    ("human_sounds", "Human sounds", "Sound source perception"),
    ("natural_sounds", "Natural sounds", "Sound source perception"),
    ("other_noise", "Other noise", "Sound source perception"),
    ("visit_frequency_desired", "Desired visit frequency", "Visit behaviour"),
]

KEY_WELLBEING_OUTCOMES = [
    "overall_soundscape",
    "soundscape_appropriateness",
    "isop",
    "pleasant",
    "perceived_loudness",
    "chaotic",
    "annoying",
    "visit_frequency_desired",
]


def bh_q(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    out = pd.Series(np.nan, index=values.index, dtype="float")
    mask = values.notna()
    if mask.any():
        out.loc[mask] = multipletests(values.loc[mask], method="fdr_bh")[1]
    return out


def zscore(series: pd.Series) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce")
    sd = x.std(ddof=0)
    if sd == 0 or np.isnan(sd):
        return pd.Series(np.nan, index=series.index)
    return (x - x.mean()) / sd


def acoustic_missingness(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pred_cols = [c for c, _ in ACOUSTIC_PREDICTORS]
    for (region, site_key, site_label), g in df.groupby(
        ["region_world", "site_key", "site_label"], dropna=False
    ):
        row = {
            "region_world": region,
            "site_key": site_key,
            "site_label": site_label,
            "rows": len(g),
            "all_acoustic_complete_n": int(g[pred_cols].notna().all(axis=1).sum()),
        }
        row["all_acoustic_complete_pct"] = row["all_acoustic_complete_n"] / len(g) * 100
        for col, label in ACOUSTIC_PREDICTORS:
            row[f"{col}_missing_n"] = int(g[col].isna().sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["region_world", "site_key"])


def region_correlations(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pred, pred_label in ACOUSTIC_PREDICTORS:
        for outcome, outcome_label, outcome_group in PERCEPTUAL_OUTCOMES:
            for region, g in [("All", df), *list(df.groupby("region_world"))]:
                d = g[[pred, outcome]].dropna()
                if len(d) < 20:
                    continue
                pearson = stats.pearsonr(d[pred], d[outcome])
                spearman = stats.spearmanr(d[pred], d[outcome])
                rows.append(
                    {
                        "region_world": region,
                        "predictor": pred,
                        "predictor_label": pred_label,
                        "outcome": outcome,
                        "outcome_label": outcome_label,
                        "outcome_group": outcome_group,
                        "n": len(d),
                        "pearson_r": pearson.statistic,
                        "pearson_p": pearson.pvalue,
                        "spearman_rho": spearman.statistic,
                        "spearman_p": spearman.pvalue,
                    }
                )
    out = pd.DataFrame(rows)
    out["pearson_q"] = out.groupby("region_world", group_keys=False)["pearson_p"].apply(bh_q)
    out["spearman_q"] = out.groupby("region_world", group_keys=False)["spearman_p"].apply(bh_q)
    return out


def wellbeing_attenuation_models(df: pd.DataFrame) -> pd.DataFrame:
    pred_cols = [c for c, _ in ACOUSTIC_PREDICTORS]
    labels = {outcome: label for outcome, label, _ in PERCEPTUAL_OUTCOMES}
    groups = {outcome: group for outcome, _, group in PERCEPTUAL_OUTCOMES}
    rows = []
    acoustic_df = df.dropna(subset=pred_cols + ["who5_low_flag", "site_key"]).copy()
    for pred in pred_cols:
        acoustic_df[f"z_{pred}"] = zscore(acoustic_df[pred])
    z_preds = " + ".join(f"z_{pred}" for pred in pred_cols)
    for outcome in KEY_WELLBEING_OUTCOMES:
        d = acoustic_df.dropna(subset=[outcome]).copy()
        if len(d) < 200:
            continue
        d["z_outcome"] = zscore(d[outcome])
        base = smf.ols("z_outcome ~ who5_low_flag + C(site_key)", data=d).fit(
            cov_type="cluster", cov_kwds={"groups": d["site_key"]}
        )
        adjusted = smf.ols(f"z_outcome ~ who5_low_flag + {z_preds} + C(site_key)", data=d).fit(
            cov_type="cluster", cov_kwds={"groups": d["site_key"]}
        )
        base_coef = base.params["who5_low_flag"]
        adjusted_coef = adjusted.params["who5_low_flag"]
        rows.append(
            {
                "outcome": outcome,
                "outcome_label": labels[outcome],
                "outcome_group": groups[outcome],
                "n": int(adjusted.nobs),
                "site_n": int(d["site_key"].nunique()),
                "base_low_wellbeing_coef_sd": base_coef,
                "base_p": base.pvalues["who5_low_flag"],
                "adjusted_low_wellbeing_coef_sd": adjusted_coef,
                "adjusted_p": adjusted.pvalues["who5_low_flag"],
                "absolute_attenuation_sd": abs(base_coef) - abs(adjusted_coef),
                "relative_attenuation_pct": (abs(base_coef) - abs(adjusted_coef))
                / abs(base_coef)
                * 100
                if base_coef
                else np.nan,
                "base_r_squared": base.rsquared,
                "adjusted_r_squared": adjusted.rsquared,
                "delta_r_squared": adjusted.rsquared - base.rsquared,
            }
        )
    out = pd.DataFrame(rows)
    out["base_q"] = bh_q(out["base_p"])
    out["adjusted_q"] = bh_q(out["adjusted_p"])
    return out.sort_values("relative_attenuation_pct", ascending=False)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_PATH)
    df = df[df["who5_group"].isin(["LW", "HW"])].copy()
    missingness = acoustic_missingness(df)
    correlations = region_correlations(df)
    attenuation = wellbeing_attenuation_models(df)
    missingness.to_csv(
        TABLE_DIR / "acoustic_missingness_by_site.csv", index=False, encoding="utf-8-sig"
    )
    correlations.to_csv(
        TABLE_DIR / "acoustic_perception_correlations.csv", index=False, encoding="utf-8-sig"
    )
    attenuation.to_csv(
        TABLE_DIR / "acoustic_adjusted_wellbeing_effects.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
