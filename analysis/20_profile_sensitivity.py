"""Profile sensitivity."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf

from sklearn.decomposition import PCA

from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "20"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

INPUT_PATH = PROJECT_DIR / "work" / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

PCA_SCORES_PATH = PROJECT_DIR / "work" / "08" / "outcome" / "tables" / "pca_scores.csv"

TABLE_DIR = ANALYSIS_DIR / "outcome" / "tables"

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


def zscore(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    sd = x.std(ddof=0)
    if not sd or not np.isfinite(sd):
        return pd.Series(np.nan, index=s.index)
    return (x - x.mean()) / sd


def fit_pc1(
    df: pd.DataFrame, items: list[str], align_to: pd.Series | None = None
) -> tuple[pd.Series, pd.Series, float]:
    sub = df[items].apply(pd.to_numeric, errors="coerce").dropna()
    Z = StandardScaler().fit_transform(sub.values)
    pca = PCA(n_components=1).fit(Z)
    loadings = pd.Series(pca.components_[0], index=items)
    scores = pd.Series(np.nan, index=df.index)
    scores.loc[sub.index] = pca.transform(Z)[:, 0]
    # Sign-align so positive loadings on isop (the canonical positive marker).
    flip = 1.0
    if "isop" in items and loadings["isop"] < 0:
        flip = -1.0
    if align_to is not None:
        common = scores.dropna().index.intersection(align_to.dropna().index)
        if len(common) > 30:
            r = np.corrcoef(scores.loc[common], align_to.loc[common])[0, 1]
            if r < 0:
                flip = -1.0
    scores = scores * flip
    loadings = loadings * flip
    explained = float(pca.explained_variance_ratio_[0])
    return scores, loadings, explained


def estimate_gap(df: pd.DataFrame, score_col: str) -> dict:
    d = df.dropna(subset=[score_col, "who5_group", "site_key"]).copy()
    d["z_score"] = zscore(d[score_col])
    d["z_who5"] = zscore(d["who5_percent"])
    # Binary LW-HW model with site fixed effects.
    d["lw"] = (d["who5_group"] == "LW").astype(int)
    m_lw = smf.ols("z_score ~ lw + C(site_key)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d["site_key"]}
    )
    # Continuous WHO-5 model.
    m_w = smf.ols("z_score ~ z_who5 + C(site_key)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d["site_key"]}
    )
    lw_ci = m_lw.conf_int().loc["lw"]
    w_ci = m_w.conf_int().loc["z_who5"]
    return {
        "n": len(d),
        "lw_beta": float(m_lw.params["lw"]),
        "lw_ci_lo": float(lw_ci.iloc[0]),
        "lw_ci_hi": float(lw_ci.iloc[1]),
        "lw_p": float(m_lw.pvalues["lw"]),
        "who5_beta": float(m_w.params["z_who5"]),
        "who5_ci_lo": float(w_ci.iloc[0]),
        "who5_ci_hi": float(w_ci.iloc[1]),
        "who5_p": float(m_w.pvalues["z_who5"]),
    }


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_PATH)
    pca_orig = pd.read_csv(PCA_SCORES_PATH)[["row_id", "z_PC1_score"]].rename(
        columns={"z_PC1_score": "pc1_original"}
    )
    df = df.merge(pca_orig, on="row_id", how="left")
    full_clean_scores, full_clean_loadings, full_var = fit_pc1(
        df, CLEAN_ITEMS, align_to=df["pc1_original"]
    )
    df["pc1_clean_pool"] = full_clean_scores
    df["pc1_clean_china"] = np.nan
    df["pc1_clean_europe"] = np.nan
    region_summary = []
    for region in ["China", "Europe"]:
        mask = df["region_world"] == region
        sub = df.loc[mask].copy()
        scores_r, loadings_r, var_r = fit_pc1(sub, CLEAN_ITEMS, align_to=sub["pc1_original"])
        col = "pc1_clean_china" if region == "China" else "pc1_clean_europe"
        df.loc[mask, col] = scores_r.values
        region_summary.append(
            {
                "region": region,
                "n": int(mask.sum()),
                "var_explained": var_r,
                **{f"loading_{k}": float(v) for k, v in loadings_r.items()},
            }
        )
    ok = df.dropna(subset=["pc1_original", "pc1_clean_pool"]).copy()
    r_full_clean = float(np.corrcoef(ok["pc1_original"], ok["pc1_clean_pool"])[0, 1])
    rows = []
    for label, col in [
        ("Original 17-item PC1 (pooled)", "pc1_original"),
        ("Cleaned 12-item PC1 (pooled)", "pc1_clean_pool"),
        ("Cleaned 12-item PC1 (China-only fit)", "pc1_clean_china"),
        ("Cleaned 12-item PC1 (Europe-only fit)", "pc1_clean_europe"),
    ]:
        est = estimate_gap(df, col)
        rows.append({"specification": label, **est})
    gap_table = pd.DataFrame(rows)
    gap_table.to_csv(TABLE_DIR / "pc1_robustness_gap.csv", index=False, encoding="utf-8-sig")
    region_df = pd.DataFrame(region_summary)
    region_df.to_csv(
        TABLE_DIR / "pc1_clean_loadings_by_region.csv", index=False, encoding="utf-8-sig"
    )
    summary = {
        "items_dropped": EVENTFULNESS_ITEMS,
        "n_items_clean": len(CLEAN_ITEMS),
        "var_explained_pooled_clean": full_var,
        "corr_pooled_clean_with_original": r_full_clean,
    }
    pd.Series(summary).to_csv(
        TABLE_DIR / "pc1_clean_summary.csv", header=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
