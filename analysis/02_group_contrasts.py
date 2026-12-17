"""Group contrasts."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf

from scipy import stats

from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "02"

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

MODEL_SPECS = {
    "unadjusted": "{outcome} ~ who5_low_flag",
    "region_adjusted": "{outcome} ~ who5_low_flag + C(region_world)",
    "site_adjusted": "{outcome} ~ who5_low_flag + C(site_key)",
}


def hedges_g(x: pd.Series, y: pd.Series) -> float:
    """Hedges g for x - y, with x=LW and y=HW."""
    x = pd.to_numeric(x, errors="coerce").dropna()
    y = pd.to_numeric(y, errors="coerce").dropna()
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    pooled = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    if pooled == 0 or np.isnan(pooled):
        return np.nan
    d = (x.mean() - y.mean()) / pooled
    correction = 1 - (3 / (4 * (nx + ny) - 9))
    return d * correction


def bootstrap_ci_g(
    lw: pd.Series, hw: pd.Series, seed: int = 20260519, n_boot: int = 3000
) -> tuple[float, float]:
    lw = pd.to_numeric(lw, errors="coerce").dropna().to_numpy()
    hw = pd.to_numeric(hw, errors="coerce").dropna().to_numpy()
    if len(lw) < 5 or len(hw) < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot)
    for i in range(n_boot):
        lw_sample = pd.Series(rng.choice(lw, size=len(lw), replace=True))
        hw_sample = pd.Series(rng.choice(hw, size=len(hw), replace=True))
        values[i] = hedges_g(lw_sample, hw_sample)
    return float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))


def bh_q(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    out = pd.Series(np.nan, index=values.index, dtype="float")
    mask = values.notna()
    if mask.any():
        out.loc[mask] = multipletests(values.loc[mask], method="fdr_bh")[1]
    return out


def group_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome, label, group in OUTCOMES:
        d = df[["who5_group", outcome]].dropna()
        lw = d.loc[d["who5_group"].eq("LW"), outcome]
        hw = d.loc[d["who5_group"].eq("HW"), outcome]
        if len(lw) < 2 or len(hw) < 2:
            continue
        test = stats.ttest_ind(lw, hw, equal_var=False, nan_policy="omit")
        ci_low, ci_high = bootstrap_ci_g(lw, hw, seed=20260519 + len(rows))
        rows.append(
            {
                "outcome": outcome,
                "label": label,
                "outcome_group": group,
                "n_lw": len(lw),
                "n_hw": len(hw),
                "mean_lw": lw.mean(),
                "sd_lw": lw.std(ddof=1),
                "mean_hw": hw.mean(),
                "sd_hw": hw.std(ddof=1),
                "mean_difference_lw_minus_hw": lw.mean() - hw.mean(),
                "hedges_g_lw_minus_hw": hedges_g(lw, hw),
                "hedges_g_ci_low": ci_low,
                "hedges_g_ci_high": ci_high,
                "welch_t": test.statistic,
                "welch_p": test.pvalue,
            }
        )
    out = pd.DataFrame(rows)
    out["welch_q"] = bh_q(out["welch_p"])
    return out


def model_effects(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome, label, group in OUTCOMES:
        for model_name, template in MODEL_SPECS.items():
            needed = ["who5_low_flag", "region_world", "site_key", outcome]
            d = (
                df[[c for c in needed if c in df.columns]]
                .dropna(subset=["who5_low_flag", outcome])
                .copy()
            )
            if model_name == "region_adjusted":
                d = d.dropna(subset=["region_world"])
            if model_name == "site_adjusted":
                d = d.dropna(subset=["site_key"])
            if d["who5_low_flag"].nunique() < 2:
                continue
            formula = template.format(outcome=outcome)
            model = smf.ols(formula, data=d).fit(cov_type="HC3")
            term = "who5_low_flag"
            rows.append(
                {
                    "outcome": outcome,
                    "label": label,
                    "outcome_group": group,
                    "model": model_name,
                    "n": int(model.nobs),
                    "coef_lw_minus_hw": model.params.get(term, np.nan),
                    "ci_low": model.conf_int().loc[term, 0]
                    if term in model.params.index
                    else np.nan,
                    "ci_high": model.conf_int().loc[term, 1]
                    if term in model.params.index
                    else np.nan,
                    "p": model.pvalues.get(term, np.nan),
                    "r_squared": model.rsquared,
                }
            )
    out = pd.DataFrame(rows)
    out["q"] = out.groupby("model", group_keys=False)["p"].apply(bh_q)
    return out


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_PATH)
    df = df[df["who5_group"].isin(["LW", "HW"])].copy()
    contrasts = group_contrasts(df)
    models = model_effects(df)
    contrasts.to_csv(TABLE_DIR / "outcome_group_contrasts.csv", index=False, encoding="utf-8-sig")
    models.to_csv(TABLE_DIR / "model_effects.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
