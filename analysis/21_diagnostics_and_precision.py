"""Diagnostics and precision."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.api as sm

import statsmodels.formula.api as smf

from scipy import stats

from sklearn.decomposition import FactorAnalysis

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "21"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

EXP = PROJECT_DIR / "work"

INPUT_PATH = EXP / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

PCA_SCORES_PATH = EXP / "08" / "outcome" / "tables" / "pca_scores.csv"

PCA_LOADINGS_PATH = EXP / "08" / "outcome" / "tables" / "pca_loadings.csv"

SITE_CONFOUND_PATH = EXP / "12" / "outcome" / "tables" / "site_confound.csv"

CONFOUND_SUMMARY_PATH = EXP / "12" / "outcome" / "tables" / "confound_summary.csv"

TABLE_DIR = ANALYSIS_DIR / "outcome" / "tables"

CORE_OUTCOMES = [
    ("pc1_appraisal", "Soundscape appraisal profile PC1"),
    ("overall_soundscape", "Overall soundscape"),
    ("isop", "ISO pleasantness"),
    ("pleasant", "Pleasant"),
    ("soundscape_appropriateness", "Soundscape appropriateness"),
    ("visit_frequency_desired", "Desired revisit frequency"),
    ("perceived_loudness", "Perceived loudness"),
    ("chaotic", "Chaotic"),
]

FULL_ITEMS = [
    "traffic_noise",
    "human_sounds",
    "natural_sounds",
    "other_noise",
    "isop",
    "isoe",
    "pleasant",
    "chaotic",
    "vibrant",
    "uneventful",
    "calm",
    "annoying",
    "eventful",
    "monotonous",
    "overall_soundscape",
    "soundscape_appropriateness",
    "perceived_loudness",
]

EVENTFULNESS_ITEMS = ["isoe", "eventful", "uneventful", "vibrant", "monotonous"]

CLEAN_ITEMS = [c for c in FULL_ITEMS if c not in EVENTFULNESS_ITEMS]

Z_80 = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)


def zscore(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    sd = x.std(ddof=0)
    return (x - x.mean()) / sd


def load_frame() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    scores = pd.read_csv(PCA_SCORES_PATH)[["row_id", "PC1_score"]]
    df = df.merge(scores, on="row_id", how="left").rename(columns={"PC1_score": "pc1_appraisal"})
    df["europe_flag"] = (df["region_world"] == "Europe").astype(int)
    df["z_who5"] = zscore(df["who5_percent"])
    return df


def fit_both(formula: str, d: pd.DataFrame, term: str) -> dict:
    hc3 = smf.ols(formula, data=d).fit(cov_type="HC3")
    clu = smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["site_key"]})
    return {
        "n": int(hc3.nobs),
        "sites": int(d["site_key"].nunique()),
        "estimate": float(hc3.params[term]),
        "se_hc3": float(hc3.bse[term]),
        "se_cluster": float(clu.bse[term]),
    }


def mde_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome, label in CORE_OUTCOMES:
        d = df.dropna(subset=[outcome, "who5_low_flag", "site_key"]).copy()
        d["z_outcome"] = zscore(d[outcome])
        designs = [
            (
                "Pooled, site fixed effects",
                d,
                "z_outcome ~ who5_low_flag + C(site_key)",
                "who5_low_flag",
            ),
            (
                "China, site fixed effects",
                d[d.region_world == "China"],
                "z_outcome ~ who5_low_flag + C(site_key)",
                "who5_low_flag",
            ),
            (
                "Europe, site fixed effects",
                d[d.region_world == "Europe"],
                "z_outcome ~ who5_low_flag + C(site_key)",
                "who5_low_flag",
            ),
            (
                "Europe minus China interaction",
                d,
                "z_outcome ~ who5_low_flag + who5_low_flag:europe_flag + C(site_key)",
                "who5_low_flag:europe_flag",
            ),
        ]
        for design, dd, formula, term in designs:
            r = fit_both(formula, dd, term)
            r.update({"outcome": outcome, "label": label, "design": design})
            r["mde80_hc3"] = Z_80 * r["se_hc3"]
            r["mde80_cluster"] = Z_80 * r["se_cluster"]
            r["abs_estimate_over_mde_cluster"] = abs(r["estimate"]) / r["mde80_cluster"]
            rows.append(r)
    cols = [
        "outcome",
        "label",
        "design",
        "n",
        "sites",
        "estimate",
        "se_hc3",
        "se_cluster",
        "mde80_hc3",
        "mde80_cluster",
        "abs_estimate_over_mde_cluster",
    ]
    return pd.DataFrame(rows)[cols]


def filliben_r(x: np.ndarray) -> float:
    x = np.sort(x)
    n = len(x)
    i = np.arange(1, n + 1)
    m = np.where(
        i == n, 0.5 ** (1 / n), np.where(i == 1, 1 - 0.5 ** (1 / n), (i - 0.3175) / (n + 0.365))
    )
    q = stats.norm.ppf(m)
    return float(np.corrcoef(x, q)[0, 1])


def mixed_diagnostics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, resid_rows = [], []
    for outcome, label in CORE_OUTCOMES:
        d = df.dropna(subset=[outcome, "who5_low_flag", "z_who5", "site_key"]).copy()
        d["z_outcome"] = zscore(d[outcome])
        for exposure, predictor in [
            ("binary_lw_hw", "who5_low_flag"),
            ("continuous_who5", "z_who5"),
        ]:
            model = smf.mixedlm(
                f"z_outcome ~ {predictor} + C(region_world)",
                data=d,
                groups=d["site_key"],
                re_formula="1",
            )
            res = model.fit(method="lbfgs", reml=False, disp=False, maxiter=300)
            resid = np.asarray(res.resid)
            fitted = np.asarray(res.fittedvalues)
            var_re = float(np.asarray(res.cov_re).ravel()[0])
            var_e = float(res.scale)
            re_vals = np.array(
                [float(np.asarray(v).ravel()[0]) for v in res.random_effects.values()]
            )
            # Breusch–Pagan: squared residuals on fitted values (LM test)
            bp_lm, bp_p, _, _ = sm.stats.diagnostic.het_breuschpagan(resid, sm.add_constant(fitted))
            lw = resid[d["who5_low_flag"].to_numpy() == 1]
            hw = resid[d["who5_low_flag"].to_numpy() == 0]
            lev_stat, lev_p = stats.levene(lw, hw, center="median")
            rows.append(
                {
                    "outcome": outcome,
                    "label": label,
                    "exposure": exposure,
                    "n": int(res.nobs),
                    "sites": int(d["site_key"].nunique()),
                    "converged": bool(res.converged),
                    "estimate": float(res.params[predictor]),
                    "sd_random_intercept": np.sqrt(var_re),
                    "sd_residual": np.sqrt(var_e),
                    "icc": var_re / (var_re + var_e),
                    "resid_skew": float(stats.skew(resid)),
                    "resid_excess_kurtosis": float(stats.kurtosis(resid)),
                    "resid_filliben_r": filliben_r(resid),
                    "bp_lm": float(bp_lm),
                    "bp_p": float(bp_p),
                    "levene_lw_hw_stat": float(lev_stat),
                    "levene_lw_hw_p": float(lev_p),
                    "sd_resid_lw": float(lw.std(ddof=1)),
                    "sd_resid_hw": float(hw.std(ddof=1)),
                    "re_skew": float(stats.skew(re_vals)),
                    "re_filliben_r": filliben_r(re_vals),
                    "re_shapiro_p": float(stats.shapiro(re_vals).pvalue),
                }
            )
            if exposure == "binary_lw_hw":
                order = np.argsort(resid)
                n = len(resid)
                i = np.arange(1, n + 1)
                m = np.where(
                    i == n,
                    0.5 ** (1 / n),
                    np.where(i == 1, 1 - 0.5 ** (1 / n), (i - 0.3175) / (n + 0.365)),
                )
                theo = np.empty(n)
                theo[order] = stats.norm.ppf(m)
                resid_rows.append(
                    pd.DataFrame(
                        {
                            "outcome": outcome,
                            "label": label,
                            "fitted": fitted,
                            "resid": resid,
                            "std_resid": resid / np.sqrt(var_e),
                            "theoretical": theo,
                            "who5_group": np.where(d["who5_low_flag"].to_numpy() == 1, "LW", "HW"),
                        }
                    )
                )
    return pd.DataFrame(rows), pd.concat(resid_rows, ignore_index=True)


def reliability(df: pd.DataFrame) -> pd.DataFrame:
    loadings = pd.read_csv(PCA_LOADINGS_PATH).set_index("variable")["PC1"]
    rows = []
    for name, items in [
        ("17-item PC1 set", FULL_ITEMS),
        ("12-item set without Eventfulness items", CLEAN_ITEMS),
    ]:
        sub = df[items].apply(pd.to_numeric, errors="coerce").dropna()
        z = sub.apply(zscore)
        signs = np.sign(loadings.reindex(items)).replace(0, 1)
        z = z * signs.values  # reverse items loading negatively on PC1
        k = len(items)
        cov = z.cov(ddof=1)
        alpha = k / (k - 1) * (1 - np.trace(cov) / cov.values.sum())
        corr = z.corr().values
        mean_r = corr[np.triu_indices(k, 1)].mean()
        fa = FactorAnalysis(n_components=1, svd_method="lapack", max_iter=100000, tol=1e-6).fit(
            z.values
        )
        if fa.n_iter_ == fa.max_iter:
            raise RuntimeError(f"Factor analysis did not converge for {name}")
        lam = fa.components_[0]
        if lam.sum() < 0:
            lam = -lam
        psi = fa.noise_variance_
        omega = lam.sum() ** 2 / (lam.sum() ** 2 + psi.sum())
        rows.append(
            {
                "item_set": name,
                "n_items": k,
                "n_respondents": int(len(z)),
                "n_reversed": int((signs < 0).sum()),
                "cronbach_alpha": alpha,
                "mcdonald_omega": omega,
                "mean_inter_item_r": mean_r,
                "reversed_items": ", ".join([i for i in items if signs[i] < 0]),
            }
        )
    return pd.DataFrame(rows)


def between_site_spread() -> pd.DataFrame:
    sites = pd.read_csv(SITE_CONFOUND_PATH)
    summ = pd.read_csv(CONFOUND_SUMMARY_PATH).set_index("outcome")
    rows = []
    for outcome, g in sites.groupby("outcome"):
        sd_obs = g["observed_mean"].std(ddof=1)
        sd_adj = g["adjusted_mean"].std(ddof=1)
        slope = float(summ.loc[outcome, "within_site_who5_slope"])
        rows.append(
            {
                "outcome": outcome,
                "label": g["label"].iloc[0],
                "n_sites": len(g),
                "sd_observed_site_means": sd_obs,
                "sd_adjusted_site_means": sd_adj,
                "range_observed_site_means": g["observed_mean"].max() - g["observed_mean"].min(),
                "within_site_who5_slope": slope,
                "slope_share_of_between_site_sd_pct": 100 * slope / sd_obs,
                "sd_site_who5_z": g["site_who5_z"].std(ddof=1),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_frame()
    mde = mde_sensitivity(df)
    diag, resid = mixed_diagnostics(df)
    rel = reliability(df)
    spread = between_site_spread()
    mde.to_csv(TABLE_DIR / "mde_sensitivity.csv", index=False, encoding="utf-8-sig")
    diag.to_csv(TABLE_DIR / "mixed_model_diagnostics.csv", index=False, encoding="utf-8-sig")
    resid.to_csv(TABLE_DIR / "mixed_model_residuals.csv", index=False, encoding="utf-8-sig")
    rel.to_csv(TABLE_DIR / "pc1_reliability.csv", index=False, encoding="utf-8-sig")
    spread.to_csv(TABLE_DIR / "between_site_spread.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
