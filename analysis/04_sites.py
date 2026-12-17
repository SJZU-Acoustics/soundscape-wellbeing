"""Sites."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf

from scipy import stats

from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "04"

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


def site_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["region_world", "site_key", "site_code", "site_label"], dropna=False)
        .agg(
            rows=("row_id", "size"),
            lw_n=("who5_group", lambda s: int((s == "LW").sum())),
            hw_n=("who5_group", lambda s: int((s == "HW").sum())),
            mean_who5=("who5_total", "mean"),
            mean_isop=("isop", "mean"),
            mean_overall=("overall_soundscape", "mean"),
            mean_loudness=("perceived_loudness", "mean"),
        )
        .reset_index()
    )
    summary["lw_pct"] = summary["lw_n"] / summary["rows"] * 100
    summary["has_min_10_each_group"] = (summary["lw_n"] >= 10) & (summary["hw_n"] >= 10)
    return summary.sort_values(["region_world", "site_code", "site_label"])


def site_fixed_effect_models(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome, label, group in OUTCOMES:
        d = df[[outcome, "who5_low_flag", "site_key"]].dropna()
        if d["who5_low_flag"].nunique() < 2:
            continue
        formula = f"{outcome} ~ who5_low_flag + C(site_key)"
        hc3 = smf.ols(formula, data=d).fit(cov_type="HC3")
        cluster = smf.ols(formula, data=d).fit(
            cov_type="cluster", cov_kwds={"groups": d["site_key"]}
        )
        for model_name, model in [("site_fixed_hc3", hc3), ("site_fixed_cluster_by_site", cluster)]:
            term = "who5_low_flag"
            rows.append(
                {
                    "outcome": outcome,
                    "label": label,
                    "outcome_group": group,
                    "model": model_name,
                    "n": int(model.nobs),
                    "site_n": int(d["site_key"].nunique()),
                    "coef_lw_minus_hw": model.params.get(term, np.nan),
                    "ci_low": model.conf_int().loc[term, 0],
                    "ci_high": model.conf_int().loc[term, 1],
                    "p": model.pvalues.get(term, np.nan),
                    "r_squared": model.rsquared,
                }
            )
    out = pd.DataFrame(rows)
    out["q"] = out.groupby("model", group_keys=False)["p"].apply(bh_q)
    return out


def site_level_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome, label, group in OUTCOMES:
        for (region, site_key, site_code, site_label), g in df.groupby(
            ["region_world", "site_key", "site_code", "site_label"], dropna=False
        ):
            d = g[["who5_group", outcome]].dropna()
            lw = d.loc[d["who5_group"].eq("LW"), outcome]
            hw = d.loc[d["who5_group"].eq("HW"), outcome]
            if len(lw) == 0 or len(hw) == 0:
                diff = np.nan
                se = np.nan
                p = np.nan
            else:
                diff = lw.mean() - hw.mean()
                se = (
                    np.sqrt(lw.var(ddof=1) / len(lw) + hw.var(ddof=1) / len(hw))
                    if len(lw) > 1 and len(hw) > 1
                    else np.nan
                )
                p = (
                    stats.ttest_ind(lw, hw, equal_var=False).pvalue
                    if len(lw) > 1 and len(hw) > 1
                    else np.nan
                )
            rows.append(
                {
                    "outcome": outcome,
                    "label": label,
                    "outcome_group": group,
                    "region_world": region,
                    "site_key": site_key,
                    "site_code": site_code,
                    "site_label": site_label,
                    "n_lw": len(lw),
                    "n_hw": len(hw),
                    "mean_lw": lw.mean() if len(lw) else np.nan,
                    "mean_hw": hw.mean() if len(hw) else np.nan,
                    "diff_lw_minus_hw": diff,
                    "se_diff": se,
                    "welch_p": p,
                    "eligible_min_10_each": len(lw) >= 10 and len(hw) >= 10,
                }
            )
    return pd.DataFrame(rows)


def heterogeneity_summary(site_contrasts: pd.DataFrame, fixed_models: pd.DataFrame) -> pd.DataFrame:
    pooled = fixed_models[fixed_models["model"].eq("site_fixed_cluster_by_site")][
        ["outcome", "coef_lw_minus_hw", "q"]
    ].rename(columns={"coef_lw_minus_hw": "site_fixed_cluster_coef", "q": "site_fixed_cluster_q"})
    rows = []
    for (outcome, label, group), g in site_contrasts.groupby(
        ["outcome", "label", "outcome_group"], dropna=False
    ):
        eligible = g[g["eligible_min_10_each"] & g["diff_lw_minus_hw"].notna()].copy()
        if len(eligible) == 0:
            rows.append(
                {
                    "outcome": outcome,
                    "label": label,
                    "outcome_group": group,
                    "eligible_site_n": 0,
                    "same_direction_site_n": 0,
                    "same_direction_pct": np.nan,
                    "fixed_meta_diff": np.nan,
                    "heterogeneity_q": np.nan,
                    "heterogeneity_p": np.nan,
                    "i2_pct": np.nan,
                }
            )
            continue
        weights = 1 / eligible["se_diff"].pow(2)
        weights = weights.replace([np.inf, -np.inf], np.nan)
        weighted = eligible[weights.notna() & eligible["diff_lw_minus_hw"].notna()].copy()
        weights = weights.loc[weighted.index]
        fixed_meta = (
            float(np.average(weighted["diff_lw_minus_hw"], weights=weights))
            if len(weighted)
            else np.nan
        )
        q_stat = (
            float((weights * (weighted["diff_lw_minus_hw"] - fixed_meta).pow(2)).sum())
            if len(weighted)
            else np.nan
        )
        df_q = max(len(weighted) - 1, 1)
        q_p = float(stats.chi2.sf(q_stat, df_q)) if np.isfinite(q_stat) else np.nan
        i2 = max((q_stat - df_q) / q_stat * 100, 0) if np.isfinite(q_stat) and q_stat > 0 else 0
        direction = np.sign(fixed_meta) if np.isfinite(fixed_meta) and fixed_meta != 0 else np.nan
        same = (
            int((np.sign(eligible["diff_lw_minus_hw"]) == direction).sum())
            if np.isfinite(direction)
            else 0
        )
        rows.append(
            {
                "outcome": outcome,
                "label": label,
                "outcome_group": group,
                "eligible_site_n": len(eligible),
                "same_direction_site_n": same,
                "same_direction_pct": same / len(eligible) * 100,
                "fixed_meta_diff": fixed_meta,
                "heterogeneity_q": q_stat,
                "heterogeneity_p": q_p,
                "i2_pct": i2,
            }
        )
    out = pd.DataFrame(rows).merge(pooled, on="outcome", how="left")
    out["robustness_class"] = np.select(
        [
            out["site_fixed_cluster_q"].lt(0.05) & out["same_direction_pct"].ge(70),
            out["site_fixed_cluster_q"].lt(0.05),
            out["same_direction_pct"].ge(70),
        ],
        [
            "robust_within_site",
            "statistically_robust_but_heterogeneous",
            "directionally_consistent_only",
        ],
        default="weak_site_support",
    )
    return out.sort_values(["robustness_class", "site_fixed_cluster_q", "same_direction_pct"])


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_PATH)
    df = df[df["who5_group"].isin(["LW", "HW"])].copy()
    summary = site_summary(df)
    fixed = site_fixed_effect_models(df)
    contrasts = site_level_contrasts(df)
    heterogeneity = heterogeneity_summary(contrasts, fixed)
    summary.to_csv(TABLE_DIR / "site_summary.csv", index=False, encoding="utf-8-sig")
    fixed.to_csv(TABLE_DIR / "site_fixed_effect_models.csv", index=False, encoding="utf-8-sig")
    contrasts.to_csv(TABLE_DIR / "site_level_contrasts.csv", index=False, encoding="utf-8-sig")
    heterogeneity.to_csv(
        TABLE_DIR / "site_heterogeneity_summary.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
