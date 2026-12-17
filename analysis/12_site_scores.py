"""Site scores."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf

from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "12"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

INPUT_PATH = PROJECT_DIR / "work" / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

PCA_SCORES_PATH = PROJECT_DIR / "work" / "08" / "outcome" / "tables" / "pca_scores.csv"

TABLE_DIR = ANALYSIS_DIR / "outcome" / "tables"

OUTCOMES = [
    ("pc1_appraisal", "Soundscape appraisal profile PC1"),
    ("overall_soundscape", "Overall soundscape"),
]


def zscore(series: pd.Series) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce")
    sd = x.std(ddof=0)
    if not sd or not np.isfinite(sd):
        return pd.Series(np.nan, index=series.index)
    return (x - x.mean()) / sd


def load_data() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    pca = pd.read_csv(PCA_SCORES_PATH)[["row_id", "z_PC1_score"]].rename(
        columns={"z_PC1_score": "pc1_appraisal"}
    )
    df = df.merge(pca, on="row_id", how="left")
    df["lw"] = pd.to_numeric(df["who5_low_flag"], errors="coerce")
    df["z_who5"] = zscore(df["who5_percent"])
    return df


def fit_cluster(data: pd.DataFrame, formula: str):
    return smf.ols(formula, data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["site_key"]}
    )


def site_confound(df: pd.DataFrame, outcome: str, label: str) -> tuple[pd.DataFrame, dict]:
    d = df.copy()
    d["z_outcome"] = zscore(d[outcome])
    d = d.dropna(subset=["z_outcome", "z_who5", "site_key"]).copy()
    model = fit_cluster(d, "z_outcome ~ z_who5 + C(site_key)")
    beta = float(model.params["z_who5"])
    beta_ci = model.conf_int().loc["z_who5"]
    d["adjusted"] = d["z_outcome"] - beta * d["z_who5"]

    site = (
        d.groupby("site_key")
        .agg(
            site_label=("site_label", "first"),
            region=("region_world", "first"),
            n=("z_outcome", "size"),
            lw_pct=("lw", lambda x: 100 * x.mean()),
            site_who5_z=("z_who5", "mean"),
            observed_mean=("z_outcome", "mean"),
            adjusted_mean=("adjusted", "mean"),
        )
        .reset_index()
    )
    site["confound"] = site["observed_mean"] - site["adjusted_mean"]
    site["observed_rank"] = site["observed_mean"].rank(ascending=False, method="first").astype(int)
    site["adjusted_rank"] = site["adjusted_mean"].rank(ascending=False, method="first").astype(int)
    site["rank_shift"] = site["observed_rank"] - site["adjusted_rank"]
    site["outcome"] = outcome
    site["label"] = label

    rho = stats.spearmanr(site["observed_mean"], site["adjusted_mean"]).statistic
    abs_shift = site["rank_shift"].abs()
    mover = site.loc[abs_shift.idxmax()]
    summary = {
        "outcome": outcome,
        "label": label,
        "n_sites": int(len(site)),
        "within_site_who5_slope": beta,
        "who5_slope_ci_low": float(beta_ci.iloc[0]),
        "who5_slope_ci_high": float(beta_ci.iloc[1]),
        "mean_abs_confound": float(site["confound"].abs().mean()),
        "max_abs_confound": float(site["confound"].abs().max()),
        "site_who5_range_sd": float(site["site_who5_z"].max() - site["site_who5_z"].min()),
        "max_pairwise_bias": float(beta * (site["site_who5_z"].max() - site["site_who5_z"].min())),
        "bias_per_1sd_wellbeing_gap": float(abs(beta)),
        "rank_spearman": float(rho),
        "n_sites_shift_ge2": int((abs_shift >= 2).sum()),
        "n_sites_shift_ge3": int((abs_shift >= 3).sum()),
        "max_abs_rank_shift": int(abs_shift.max()),
        "largest_mover": mover["site_label"],
        "largest_mover_shift": int(mover["rank_shift"]),
    }
    return site, summary


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    site_frames, summaries = [], []
    for outcome, label in OUTCOMES:
        site, summ = site_confound(df, outcome, label)
        site_frames.append(site)
        summaries.append(summ)
    sites = pd.concat(site_frames, ignore_index=True)
    summary = pd.DataFrame(summaries)
    cols = [
        "outcome",
        "label",
        "site_key",
        "site_label",
        "region",
        "n",
        "lw_pct",
        "site_who5_z",
        "observed_mean",
        "adjusted_mean",
        "confound",
        "observed_rank",
        "adjusted_rank",
        "rank_shift",
    ]
    sites[cols].to_csv(TABLE_DIR / "site_confound.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(TABLE_DIR / "confound_summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
