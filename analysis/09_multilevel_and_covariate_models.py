"""Multilevel and covariate models."""

from __future__ import annotations

from pathlib import Path

import warnings

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf


from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "09"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

INPUT_PATH = PROJECT_DIR / "work" / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

PCA_SCORES_PATH = PROJECT_DIR / "work" / "08" / "outcome" / "tables" / "pca_scores.csv"

TABLE_DIR = ANALYSIS_DIR / "outcome" / "tables"

OUTCOMES = [
    ("pc1_appraisal", "Soundscape appraisal profile PC1", "Profile", "positive"),
    ("overall_soundscape", "Overall soundscape", "Integrated evaluation", "positive"),
    ("isop", "ISO pleasantness", "ISO coordinates", "positive"),
    ("pleasant", "Pleasant", "Affective quality", "positive"),
    (
        "soundscape_appropriateness",
        "Soundscape appropriateness",
        "Integrated evaluation",
        "positive",
    ),
    ("visit_frequency_desired", "Desired visit frequency", "Visit behaviour", "positive"),
    ("perceived_loudness", "Perceived loudness", "Integrated evaluation", "negative"),
    ("chaotic", "Chaotic", "Affective quality", "negative"),
    ("annoying", "Annoying", "Affective quality", "negative"),
    ("natural_sounds", "Natural sounds", "Sound source perception", "positive"),
    ("human_sounds", "Human sounds", "Sound source perception", "negative"),
    ("other_noise", "Other noise", "Sound source perception", "negative"),
]


def zscore(series: pd.Series) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce")
    sd = x.std(ddof=0)
    if not sd or not np.isfinite(sd):
        return pd.Series(np.nan, index=series.index)
    return (x - x.mean()) / sd


def bh_q(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    out = pd.Series(np.nan, index=values.index, dtype="float")
    mask = values.notna()
    if mask.any():
        out.loc[mask] = multipletests(values.loc[mask], method="fdr_bh")[1]
    return out


def safe_cat(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("Missing").replace({"": "Missing"})


def simplify_gender(series: pd.Series) -> pd.Series:
    out = series.astype("string").fillna("Missing")
    out = out.where(out.isin(["Male", "Female"]), "Other_or_undisclosed")
    return out


def load_data() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    if PCA_SCORES_PATH.exists():
        pca = pd.read_csv(PCA_SCORES_PATH)[["row_id", "z_PC1_score"]].rename(
            columns={"z_PC1_score": "pc1_appraisal"}
        )
        df = df.merge(pca, on="row_id", how="left")
    else:
        df["pc1_appraisal"] = np.nan

    df["z_who5"] = zscore(df["who5_percent"])
    df["age_numeric"] = pd.to_numeric(df["age"], errors="coerce")
    df["age_missing"] = df["age_numeric"].isna().astype(int)
    age_median = df["age_numeric"].median()
    df["age_z"] = zscore(df["age_numeric"].fillna(age_median))
    df["gender_simple"] = simplify_gender(df["gender"])
    for col in ["education_raw", "occupation_raw", "visitor_status_raw", "companionship_raw"]:
        df[f"{col}_cat"] = safe_cat(df[col])
    return df


def fit_ols(
    data: pd.DataFrame,
    formula: str,
    term: str,
    cluster_col: str = "site_key",
) -> dict[str, float | int | str]:
    model = smf.ols(formula, data=data).fit(
        cov_type="cluster",
        cov_kwds={"groups": data[cluster_col]},
    )
    if term not in model.params.index:
        raise KeyError(f"Term {term} not found in fitted model")
    ci = model.conf_int().loc[term]
    return {
        "n": int(model.nobs),
        "site_n": int(data[cluster_col].nunique()),
        "estimate": float(model.params[term]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p": float(model.pvalues[term]),
        "r_squared": float(model.rsquared),
    }


def design_data(df: pd.DataFrame, outcome: str, scale: str = "global") -> pd.DataFrame:
    d = df.copy()
    if scale == "global":
        d["z_outcome"] = zscore(d[outcome])
    elif scale == "region":
        d["z_outcome"] = d.groupby("region_world", group_keys=False)[outcome].apply(zscore)
    elif scale == "site":
        d["z_outcome"] = d.groupby("site_key", group_keys=False)[outcome].apply(zscore)
    else:
        raise ValueError(f"Unknown scale: {scale}")
    return d.dropna(subset=["z_outcome", "who5_low_flag", "z_who5", "site_key"]).copy()


def covariate_robustness(df: pd.DataFrame) -> pd.DataFrame:
    specs = [
        (
            "base_site",
            "{outcome_term} + C(site_key)",
            "Site fixed effects only",
        ),
        (
            "age_gender",
            "{outcome_term} + C(site_key) + age_z + age_missing + C(gender_simple)",
            "Site fixed effects plus age and gender",
        ),
        (
            "available_demographic_context",
            "{outcome_term} + C(site_key) + age_z + age_missing + C(gender_simple) "
            "+ C(education_raw_cat) + C(occupation_raw_cat) + C(visitor_status_raw_cat) "
            "+ C(companionship_raw_cat)",
            "Site fixed effects plus available demographic and visit-context controls",
        ),
    ]
    exposures = [
        ("binary_lw_hw", "who5_low_flag", "who5_low_flag", "LW-HW"),
        ("continuous_who5", "z_who5", "z_who5", "WHO-5 gradient"),
    ]
    rows = []
    for outcome, label, group, direction in OUTCOMES:
        d = design_data(df, outcome, "global")
        if d["who5_low_flag"].nunique() < 2:
            continue
        for exposure, predictor, term, term_label in exposures:
            for spec_name, rhs_template, spec_label in specs:
                formula = "z_outcome ~ " + rhs_template.format(outcome_term=predictor)
                try:
                    fit = fit_ols(d, formula, term)
                except Exception as exc:
                    rows.append(
                        {
                            "outcome": outcome,
                            "label": label,
                            "outcome_group": group,
                            "higher_is": direction,
                            "exposure": exposure,
                            "term": term_label,
                            "model_spec": spec_name,
                            "model_label": spec_label,
                            "error": str(exc),
                        }
                    )
                    continue
                rows.append(
                    {
                        "outcome": outcome,
                        "label": label,
                        "outcome_group": group,
                        "higher_is": direction,
                        "exposure": exposure,
                        "term": term_label,
                        "model_spec": spec_name,
                        "model_label": spec_label,
                        "error": "",
                        **fit,
                    }
                )
    out = pd.DataFrame(rows)
    out["q"] = out.groupby(["exposure", "model_spec"], group_keys=False)["p"].apply(bh_q)
    return out


def mixed_effects_models(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome, label, group, direction in OUTCOMES:
        d = design_data(df, outcome, "global")
        if d["who5_low_flag"].nunique() < 2 or d["site_key"].nunique() < 3:
            continue
        for exposure, predictor, term, term_label in [
            ("binary_lw_hw", "who5_low_flag", "who5_low_flag", "LW-HW"),
            ("continuous_who5", "z_who5", "z_who5", "WHO-5 gradient"),
        ]:
            for random_spec, re_formula in [
                ("random_intercept_site", "1"),
                ("random_intercept_slope_site", f"~{predictor}"),
            ]:
                formula = f"z_outcome ~ {predictor} + C(region_world)"
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        model = smf.mixedlm(
                            formula,
                            data=d,
                            groups=d["site_key"],
                            re_formula=re_formula,
                        )
                        result = model.fit(method="lbfgs", reml=False, disp=False, maxiter=300)
                    ci = result.conf_int().loc[term]
                    warning_text = " | ".join(sorted({str(w.message) for w in caught}))
                    rows.append(
                        {
                            "outcome": outcome,
                            "label": label,
                            "outcome_group": group,
                            "higher_is": direction,
                            "exposure": exposure,
                            "term": term_label,
                            "random_spec": random_spec,
                            "n": int(result.nobs),
                            "site_n": int(d["site_key"].nunique()),
                            "estimate": float(result.params[term]),
                            "ci_low": float(ci.iloc[0]),
                            "ci_high": float(ci.iloc[1]),
                            "p": float(result.pvalues[term]),
                            "aic": float(result.aic),
                            "converged": bool(result.converged),
                            "warnings": warning_text,
                            "error": "",
                        }
                    )
                except Exception as exc:
                    rows.append(
                        {
                            "outcome": outcome,
                            "label": label,
                            "outcome_group": group,
                            "higher_is": direction,
                            "exposure": exposure,
                            "term": term_label,
                            "random_spec": random_spec,
                            "error": str(exc),
                        }
                    )
    out = pd.DataFrame(rows)
    out["q"] = out.groupby(["exposure", "random_spec"], group_keys=False)["p"].apply(bh_q)
    return out


def leave_one_site_out(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    sites = sorted(df["site_key"].dropna().unique())
    for outcome, label, group, direction in OUTCOMES:
        full = design_data(df, outcome, "global")
        if full["who5_low_flag"].nunique() < 2:
            continue
        full_fit = fit_ols(full, "z_outcome ~ who5_low_flag + C(site_key)", "who5_low_flag")
        for omitted_site in sites:
            d = full.loc[~full["site_key"].eq(omitted_site)].copy()
            if d["site_key"].nunique() < 2 or d["who5_low_flag"].nunique() < 2:
                continue
            fit = fit_ols(d, "z_outcome ~ who5_low_flag + C(site_key)", "who5_low_flag")
            rows.append(
                {
                    "outcome": outcome,
                    "label": label,
                    "outcome_group": group,
                    "higher_is": direction,
                    "omitted_site": omitted_site,
                    "full_estimate": full_fit["estimate"],
                    **fit,
                }
            )
    loo = pd.DataFrame(rows)
    loo["q"] = loo.groupby("omitted_site", group_keys=False)["p"].apply(bh_q)
    summaries = []
    for (outcome, label), g in loo.groupby(["outcome", "label"], sort=False):
        full_estimate = g["full_estimate"].iloc[0]
        signs = np.sign(g["estimate"])
        full_sign = np.sign(full_estimate)
        summaries.append(
            {
                "outcome": outcome,
                "label": label,
                "n_omissions": int(len(g)),
                "full_estimate": full_estimate,
                "min_estimate": float(g["estimate"].min()),
                "max_estimate": float(g["estimate"].max()),
                "range_width": float(g["estimate"].max() - g["estimate"].min()),
                "same_direction_all": bool((signs == full_sign).all()),
                "min_abs_estimate": float(g["estimate"].abs().min()),
                "sig_omission_rate_p05": float(g["p"].lt(0.05).mean()),
                "largest_shift_site": g.assign(shift=(g["estimate"] - full_estimate).abs())
                .sort_values("shift", ascending=False)["omitted_site"]
                .iloc[0],
                "largest_shift": float((g["estimate"] - full_estimate).abs().max()),
            }
        )
    summary = pd.DataFrame(summaries)
    return loo, summary


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    covariates = covariate_robustness(df)
    mixed = mixed_effects_models(df)
    loo, loo_summary = leave_one_site_out(df)
    covariates.to_csv(
        TABLE_DIR / "covariate_robustness_models.csv", index=False, encoding="utf-8-sig"
    )
    mixed.to_csv(TABLE_DIR / "mixed_effects_models.csv", index=False, encoding="utf-8-sig")
    loo.to_csv(TABLE_DIR / "leave_one_site_out.csv", index=False, encoding="utf-8-sig")
    loo_summary.to_csv(TABLE_DIR / "leave_one_site_summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
