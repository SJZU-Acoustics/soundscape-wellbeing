"""Bootstrap ranks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "18"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

INPUT_PATH = PROJECT_DIR / "work" / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

PCA_SCORES_PATH = PROJECT_DIR / "work" / "08" / "outcome" / "tables" / "pca_scores.csv"

TABLE_DIR = ANALYSIS_DIR / "outcome" / "tables"

N_BOOT = 1000

SEED = 20260524

OUTCOMES = [
    ("pc1_appraisal", "Soundscape appraisal profile PC1"),
    ("overall_soundscape", "Overall soundscape"),
]


def zscore(x: pd.Series) -> pd.Series:
    s = pd.to_numeric(x, errors="coerce")
    sd = s.std(ddof=0)
    if not sd or not np.isfinite(sd):
        return pd.Series(np.nan, index=x.index)
    return (s - s.mean()) / sd


def load() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    pca = pd.read_csv(PCA_SCORES_PATH)[["row_id", "z_PC1_score"]].rename(
        columns={"z_PC1_score": "pc1_appraisal"}
    )
    df = df.merge(pca, on="row_id", how="left")
    df["z_who5"] = zscore(df["who5_percent"])
    return df


def fit_within_site_slope(d: pd.DataFrame, outcome: str) -> float:
    sub = d.dropna(subset=[outcome, "z_who5", "site_key"]).copy()
    sub["z_outcome"] = zscore(sub[outcome])
    sub = sub.dropna(subset=["z_outcome"])
    mod = smf.ols("z_outcome ~ z_who5 + C(site_key)", data=sub).fit()
    return float(mod.params["z_who5"])


def site_summary(d: pd.DataFrame, outcome: str, beta: float) -> pd.DataFrame:
    sub = d.dropna(subset=[outcome, "z_who5", "site_key"]).copy()
    sub["z_outcome"] = zscore(sub[outcome])
    sub = sub.dropna(subset=["z_outcome"])
    sub["adjusted"] = sub["z_outcome"] - beta * sub["z_who5"]
    g = sub.groupby("site_key").agg(
        observed_mean=("z_outcome", "mean"),
        adjusted_mean=("adjusted", "mean"),
        n=("z_outcome", "size"),
    )
    g["observed_rank"] = g["observed_mean"].rank(ascending=False, method="first").astype(int)
    g["adjusted_rank"] = g["adjusted_mean"].rank(ascending=False, method="first").astype(int)
    g["rank_shift"] = g["observed_rank"] - g["adjusted_rank"]
    return g.reset_index()


def bootstrap_one(d: pd.DataFrame, outcome: str, rng: np.random.Generator) -> dict:
    # Resample respondents with replacement *within* each site.
    parts = []
    for _, group in d.groupby("site_key", sort=False):
        idx = rng.integers(0, len(group), size=len(group))
        parts.append(group.iloc[idx])
    boot = pd.concat(parts, ignore_index=True)
    beta_b = fit_within_site_slope(boot, outcome)
    site_b = site_summary(boot, outcome, beta_b)
    abs_shift = site_b["rank_shift"].abs()
    return {
        "beta": beta_b,
        "site": site_b[["site_key", "adjusted_mean", "adjusted_rank", "rank_shift"]],
        "n_shift_ge2": int((abs_shift >= 2).sum()),
        "n_shift_ge3": int((abs_shift >= 3).sum()),
        "max_abs_shift": int(abs_shift.max()),
    }


def run_outcome(d: pd.DataFrame, outcome: str, label: str) -> dict:
    beta_obs = fit_within_site_slope(d, outcome)
    obs = site_summary(d, outcome, beta_obs)

    rng = np.random.default_rng(SEED + {"pc1_appraisal": 7768, "overall_soundscape": 3276}[outcome])
    betas = []
    n_ge2_arr = []
    n_ge3_arr = []
    max_arr = []
    # Per-site replicates of adjusted mean and rank shift.
    sites = list(obs["site_key"])
    adj_mat = np.full((N_BOOT, len(sites)), np.nan)
    shift_mat = np.full((N_BOOT, len(sites)), np.nan)
    site_index = {s: i for i, s in enumerate(sites)}

    print(f"  bootstrapping {outcome} ({N_BOOT} reps)...", flush=True)
    for b in range(N_BOOT):
        r = bootstrap_one(d, outcome, rng)
        betas.append(r["beta"])
        n_ge2_arr.append(r["n_shift_ge2"])
        n_ge3_arr.append(r["n_shift_ge3"])
        max_arr.append(r["max_abs_shift"])
        for _, row in r["site"].iterrows():
            j = site_index.get(row["site_key"])
            if j is not None:
                adj_mat[b, j] = row["adjusted_mean"]
                shift_mat[b, j] = row["rank_shift"]
        if (b + 1) % 100 == 0:
            print(f"    {b + 1}/{N_BOOT}", flush=True)

    # Per-site percentile CIs.
    adj_lo = np.nanpercentile(adj_mat, 2.5, axis=0)
    adj_hi = np.nanpercentile(adj_mat, 97.5, axis=0)
    shift_lo = np.nanpercentile(shift_mat, 2.5, axis=0)
    shift_hi = np.nanpercentile(shift_mat, 97.5, axis=0)
    shift_p_nonzero = (shift_mat != 0).mean(axis=0)

    obs["adjusted_ci_lo"] = adj_lo
    obs["adjusted_ci_hi"] = adj_hi
    obs["rank_shift_ci_lo"] = shift_lo
    obs["rank_shift_ci_hi"] = shift_hi
    obs["prob_any_shift"] = shift_p_nonzero
    obs["outcome"] = outcome
    obs["label"] = label

    # Summary CIs.
    summary = {
        "outcome": outcome,
        "label": label,
        "n_sites": int(len(obs)),
        "beta_observed": float(beta_obs),
        "beta_ci_lo": float(np.percentile(betas, 2.5)),
        "beta_ci_hi": float(np.percentile(betas, 97.5)),
        "n_shift_ge2_observed": int((obs["rank_shift"].abs() >= 2).sum()),
        "n_shift_ge2_ci_lo": int(np.percentile(n_ge2_arr, 2.5)),
        "n_shift_ge2_ci_hi": int(np.percentile(n_ge2_arr, 97.5)),
        "n_shift_ge3_observed": int((obs["rank_shift"].abs() >= 3).sum()),
        "n_shift_ge3_ci_lo": int(np.percentile(n_ge3_arr, 2.5)),
        "n_shift_ge3_ci_hi": int(np.percentile(n_ge3_arr, 97.5)),
        "max_abs_shift_observed": int(obs["rank_shift"].abs().max()),
        "max_abs_shift_ci_lo": int(np.percentile(max_arr, 2.5)),
        "max_abs_shift_ci_hi": int(np.percentile(max_arr, 97.5)),
    }
    return {
        "sites": obs,
        "summary": summary,
        "betas": np.array(betas),
        "n_ge2": np.array(n_ge2_arr),
        "n_ge3": np.array(n_ge3_arr),
    }


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    site_frames, summaries = [], []
    for outcome, label in OUTCOMES:
        print(f"Outcome: {outcome}", flush=True)
        r = run_outcome(df, outcome, label)
        site_frames.append(r["sites"])
        summaries.append(r["summary"])

    sites = pd.concat(site_frames, ignore_index=True)
    summ = pd.DataFrame(summaries)
    sites.to_csv(TABLE_DIR / "site_bootstrap_cis.csv", index=False, encoding="utf-8-sig")
    summ.to_csv(TABLE_DIR / "bootstrap_summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
