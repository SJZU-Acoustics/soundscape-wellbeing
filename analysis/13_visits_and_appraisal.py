"""Visits and appraisal."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf

from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "13"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

INPUT_PATH = PROJECT_DIR / "work" / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

PCA_SCORES_PATH = PROJECT_DIR / "work" / "08" / "outcome" / "tables" / "pca_scores.csv"

TABLE_DIR = ANALYSIS_DIR / "outcome" / "tables"

OUTCOMES = [
    ("visit_frequency_desired", "Desired engagement with public space"),
    ("visit_frequency_current", "Current visit frequency"),
    ("unmet_desire", "Unmet desire to engage"),
]

REGIONS = ["All", "China", "Europe"]


def zscore(series: pd.Series) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce")
    sd = x.std(ddof=0)
    if not sd or not np.isfinite(sd):
        return pd.Series(np.nan, index=series.index)
    return (x - x.mean()) / sd


def bh_q(values) -> np.ndarray:
    values = pd.to_numeric(pd.Series(values).reset_index(drop=True), errors="coerce")
    out = pd.Series(np.nan, index=values.index, dtype="float")
    mask = values.notna()
    if mask.any():
        out.loc[mask] = multipletests(values.loc[mask], method="fdr_bh")[1]
    return out.to_numpy()


def load_data() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    pca = pd.read_csv(PCA_SCORES_PATH)[["row_id", "z_PC1_score"]].rename(
        columns={"z_PC1_score": "pc1"}
    )
    df = df.merge(pca, on="row_id", how="left")
    df["lw"] = pd.to_numeric(df["who5_low_flag"], errors="coerce")
    df["z_who5"] = zscore(df["who5_percent"])
    vw = pd.to_numeric(df["visit_frequency_desired"], errors="coerce")
    dfv = pd.to_numeric(df["visit_frequency_current"], errors="coerce")
    df["unmet_desire"] = vw - dfv
    return df


def fit_cluster(data: pd.DataFrame, formula: str):
    return smf.ols(formula, data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["site_key"]}
    )


def term(model, name: str) -> dict:
    ci = model.conf_int().loc[name]
    return {
        "estimate": float(model.params[name]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p": float(model.pvalues[name]),
    }


def effect_models(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome, label in OUTCOMES:
        for region in REGIONS:
            sub = df if region == "All" else df[df["region_world"] == region]
            d = sub.copy()
            d["z_outcome"] = zscore(d[outcome])
            for exposure, term_name in [("continuous", "z_who5"), ("binary", "lw")]:
                dd = d.dropna(subset=["z_outcome", term_name, "site_key"])
                if dd[term_name].nunique() < 2:
                    continue
                m = fit_cluster(dd, f"z_outcome ~ {term_name} + C(site_key)")
                r = term(m, term_name)
                rows.append(
                    {
                        "outcome": outcome,
                        "label": label,
                        "region": region,
                        "exposure": exposure,
                        "n": int(m.nobs),
                        **r,
                    }
                )
    out = pd.DataFrame(rows)
    out["q"] = np.nan
    mask = out["region"] == "All"
    out.loc[mask, "q"] = bh_q(out.loc[mask, "p"])
    return out


def appraisal_pathway(df: pd.DataFrame) -> pd.DataFrame:
    """How much of the wellbeing gap in desired engagement travels with the
    PC1 soundscape appraisal profile."""
    rows = []
    d = df.copy()
    d["z_outcome"] = zscore(d["visit_frequency_desired"])
    d = d.dropna(subset=["z_outcome", "z_who5", "lw", "pc1", "site_key"])
    for exposure, term_name, label in [
        ("continuous", "z_who5", "WHO-5 gradient"),
        ("binary", "lw", "LW-HW gap"),
    ]:
        base = fit_cluster(d, f"z_outcome ~ {term_name} + C(site_key)")
        adj = fit_cluster(d, f"z_outcome ~ {term_name} + pc1 + C(site_key)")
        b0 = term(base, term_name)
        b1 = term(adj, term_name)
        rows.append(
            {
                "exposure": exposure,
                "label": label,
                "n": int(base.nobs),
                "base_estimate": b0["estimate"],
                "base_p": b0["p"],
                "appraisal_adjusted_estimate": b1["estimate"],
                "appraisal_adjusted_p": b1["p"],
                "share_via_appraisal_pct": 100 * (b0["estimate"] - b1["estimate"]) / b0["estimate"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    effects = effect_models(df)
    pathway = appraisal_pathway(df)
    effects.to_csv(TABLE_DIR / "engagement_effects.csv", index=False, encoding="utf-8-sig")
    pathway.to_csv(TABLE_DIR / "appraisal_pathway.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
