"""Desire to return."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf

from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "07"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

INPUT_PATH = PROJECT_DIR / "work" / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

TABLE_DIR = ANALYSIS_DIR / "outcome" / "tables"

OUTCOME = "visit_frequency_desired"

BLOCKS = {
    "base_site": [],
    "source_perception": ["traffic_noise", "human_sounds", "natural_sounds", "other_noise"],
    "iso_coordinates": ["isop", "isoe"],
    "integrated_appraisal": [
        "overall_soundscape",
        "soundscape_appropriateness",
        "perceived_loudness",
    ],
    "all_perceptual_blocks": [
        "traffic_noise",
        "human_sounds",
        "natural_sounds",
        "other_noise",
        "isop",
        "isoe",
        "overall_soundscape",
        "soundscape_appropriateness",
        "perceived_loudness",
    ],
}

VARIABLE_LABELS = {
    "who5_low_flag": "Low wellbeing",
    "traffic_noise": "Traffic noise",
    "human_sounds": "Human sounds",
    "natural_sounds": "Natural sounds",
    "other_noise": "Other noise",
    "isop": "ISO pleasantness",
    "isoe": "ISO eventfulness",
    "overall_soundscape": "Overall soundscape",
    "soundscape_appropriateness": "Soundscape appropriateness",
    "perceived_loudness": "Perceived loudness",
}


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


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    cols = [OUTCOME, "who5_low_flag", "site_key", "region_world"] + sorted(
        {col for values in BLOCKS.values() for col in values}
    )
    d = df[cols].copy()
    d["z_outcome"] = zscore(d[OUTCOME])
    for col in sorted({col for values in BLOCKS.values() for col in values}):
        d[f"z_{col}"] = zscore(d[col])
    return d


def fit_blocks(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_rows = []
    term_rows = []
    base_abs_coef = None
    final_covariates = BLOCKS["all_perceptual_blocks"]
    common_needed = ["z_outcome", "who5_low_flag", "site_key"] + [
        f"z_{c}" for c in final_covariates
    ]
    common_df = d.dropna(subset=common_needed).copy()
    model_order = [
        ("base_site", []),
        ("base_plus_source", BLOCKS["source_perception"]),
        ("base_plus_iso", BLOCKS["iso_coordinates"]),
        ("base_plus_integrated", BLOCKS["integrated_appraisal"]),
        ("base_plus_all", BLOCKS["all_perceptual_blocks"]),
    ]
    for order, (model_name, covariates) in enumerate(model_order, start=1):
        if model_name in {"base_plus_source", "base_plus_iso", "base_plus_integrated"}:
            current_covariates = covariates
        elif model_name == "base_plus_all":
            current_covariates = covariates
        else:
            current_covariates = []
        needed = ["z_outcome", "who5_low_flag", "site_key"] + [f"z_{c}" for c in current_covariates]
        model_df = common_df.dropna(subset=needed).copy()
        cov_formula = " + ".join(f"z_{c}" for c in current_covariates)
        formula = "z_outcome ~ who5_low_flag"
        if cov_formula:
            formula += " + " + cov_formula
        formula += " + C(site_key)"
        model = smf.ols(formula, data=model_df).fit(
            cov_type="cluster", cov_kwds={"groups": model_df["site_key"]}
        )
        low_coef = model.params["who5_low_flag"]
        if model_name == "base_site":
            base_abs_coef = abs(low_coef)
        attenuation = (
            (base_abs_coef - abs(low_coef)) / base_abs_coef * 100 if base_abs_coef else np.nan
        )
        model_rows.append(
            {
                "model_order": order,
                "model": model_name,
                "n": int(model.nobs),
                "site_n": int(model_df["site_key"].nunique()),
                "low_wellbeing_coef_sd": low_coef,
                "low_wellbeing_ci_low": model.conf_int().loc["who5_low_flag", 0],
                "low_wellbeing_ci_high": model.conf_int().loc["who5_low_flag", 1],
                "low_wellbeing_p": model.pvalues["who5_low_flag"],
                "relative_attenuation_pct": attenuation,
                "r_squared": model.rsquared,
                "delta_r2_vs_base": np.nan,
                "covariates": ", ".join(current_covariates),
                "sample_definition": "common_complete_case_all_perceptual_blocks",
            }
        )
        for term in ["who5_low_flag"] + [f"z_{c}" for c in current_covariates]:
            term_rows.append(
                {
                    "model": model_name,
                    "term": term,
                    "label": VARIABLE_LABELS.get(term.replace("z_", ""), term),
                    "estimate": model.params[term],
                    "ci_low": model.conf_int().loc[term, 0],
                    "ci_high": model.conf_int().loc[term, 1],
                    "p": model.pvalues[term],
                }
            )
    models = pd.DataFrame(model_rows)
    base_r2 = float(models.loc[models["model"].eq("base_site"), "r_squared"].iloc[0])
    models["delta_r2_vs_base"] = models["r_squared"] - base_r2
    terms = pd.DataFrame(term_rows)
    terms["q_within_model"] = terms.groupby("model", group_keys=False)["p"].apply(bh_q)
    return models, terms


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_PATH)
    d = prepare_data(df)
    models, terms = fit_blocks(d)
    models.to_csv(TABLE_DIR / "revisit_pathway_models.csv", index=False, encoding="utf-8-sig")
    terms.to_csv(TABLE_DIR / "revisit_pathway_terms.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
