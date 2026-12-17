"""Regions."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf

from scipy import stats

from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "03"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

INPUT_PATH = PROJECT_DIR / "work" / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

OUTCOME_DIR = ANALYSIS_DIR / "outcome"

TABLE_DIR = OUTCOME_DIR / "tables"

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


def bh_q(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    out = pd.Series(np.nan, index=values.index, dtype="float")
    mask = values.notna()
    if mask.any():
        out.loc[mask] = multipletests(values.loc[mask], method="fdr_bh")[1]
    return out


def linear_combo(model, terms: dict[str, float]) -> tuple[float, float, float, float]:
    names = list(model.params.index)
    weights = np.array([terms.get(name, 0.0) for name in names])
    estimate = float(weights @ model.params.to_numpy())
    variance = float(weights @ model.cov_params().to_numpy() @ weights.T)
    se = np.sqrt(max(variance, 0.0))
    z = estimate / se if se else np.nan
    p = 2 * stats.norm.sf(abs(z)) if np.isfinite(z) else np.nan
    return estimate, estimate - 1.96 * se, estimate + 1.96 * se, p


def interaction_models(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome, label, group in OUTCOMES:
        d = df[["who5_low_flag", "region_world", "site_key", "europe_flag", outcome]].dropna(
            subset=["who5_low_flag", "region_world", outcome]
        )
        if d["who5_low_flag"].nunique() < 2 or d["europe_flag"].nunique() < 2:
            continue
        model_specs = {
            "region_adjusted_interaction": f"{outcome} ~ who5_low_flag * europe_flag",
            "site_adjusted_interaction": f"{outcome} ~ who5_low_flag + who5_low_flag:europe_flag + C(site_key)",
        }
        for model_name, formula in model_specs.items():
            model_df = d.dropna(subset=["site_key"]) if model_name.startswith("site_") else d
            model = smf.ols(formula, data=model_df).fit(cov_type="HC3")
            china_terms = {"who5_low_flag": 1.0}
            interaction_term = "who5_low_flag:europe_flag"
            europe_terms = {"who5_low_flag": 1.0, interaction_term: 1.0}
            china = linear_combo(model, china_terms)
            europe = linear_combo(model, europe_terms)
            interaction = linear_combo(model, {interaction_term: 1.0})
            rows.extend(
                [
                    {
                        "outcome": outcome,
                        "label": label,
                        "outcome_group": group,
                        "model": model_name,
                        "term": "LW-HW in China",
                        "n": int(model.nobs),
                        "estimate": china[0],
                        "ci_low": china[1],
                        "ci_high": china[2],
                        "p": china[3],
                        "r_squared": model.rsquared,
                    },
                    {
                        "outcome": outcome,
                        "label": label,
                        "outcome_group": group,
                        "model": model_name,
                        "term": "LW-HW in Europe",
                        "n": int(model.nobs),
                        "estimate": europe[0],
                        "ci_low": europe[1],
                        "ci_high": europe[2],
                        "p": europe[3],
                        "r_squared": model.rsquared,
                    },
                    {
                        "outcome": outcome,
                        "label": label,
                        "outcome_group": group,
                        "model": model_name,
                        "term": "Europe minus China interaction",
                        "n": int(model.nobs),
                        "estimate": interaction[0],
                        "ci_low": interaction[1],
                        "ci_high": interaction[2],
                        "p": interaction[3],
                        "r_squared": model.rsquared,
                    },
                ]
            )
    out = pd.DataFrame(rows)
    out["q"] = out.groupby(["model", "term"], group_keys=False)["p"].apply(bh_q)
    return out


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_PATH)
    df = df[df["who5_group"].isin(["LW", "HW"])].copy()
    df["europe_flag"] = df["region_world"].eq("Europe").astype(int)
    models = interaction_models(df)
    models.to_csv(TABLE_DIR / "interaction_model_effects.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
