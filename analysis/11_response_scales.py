"""Response scales."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf

from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "11"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

INPUT_PATH = PROJECT_DIR / "work" / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

PCA_SCORES_PATH = PROJECT_DIR / "work" / "08" / "outcome" / "tables" / "pca_scores.csv"

TABLE_DIR = ANALYSIS_DIR / "outcome" / "tables"

PAQ_POSITIVE = ["pleasant", "calm", "vibrant"]

PAQ_NEGATIVE = ["annoying", "chaotic", "monotonous"]

PAQ_NEUTRAL = ["eventful", "uneventful"]

PAQ_ALL = PAQ_POSITIVE + PAQ_NEGATIVE + PAQ_NEUTRAL

ITEM_PROFILE = [
    ("pleasant", "Pleasant", "Pleasantness, positive"),
    ("calm", "Calm", "Pleasantness, positive"),
    ("vibrant", "Vibrant", "Pleasantness, positive"),
    ("annoying", "Annoying", "Pleasantness, negative"),
    ("chaotic", "Chaotic", "Pleasantness, negative"),
    ("monotonous", "Monotonous", "Pleasantness, negative"),
    ("eventful", "Eventful", "Eventfulness, neutral"),
    ("uneventful", "Uneventful", "Eventfulness, neutral"),
    ("natural_sounds", "Natural sounds", "Sound source"),
    ("traffic_noise", "Traffic noise", "Sound source"),
    ("human_sounds", "Human sounds", "Sound source"),
    ("other_noise", "Other noise", "Sound source"),
    ("overall_soundscape", "Overall soundscape", "Integrated appraisal"),
    ("soundscape_appropriateness", "Appropriateness", "Integrated appraisal"),
    ("perceived_loudness", "Perceived loudness", "Perceived intensity"),
]

INDICES = [
    ("paq_positive", "Positive pleasantness items, mean"),
    ("paq_negative", "Negative pleasantness items, mean"),
    ("paq_neutral", "Eventfulness items, mean"),
    ("paq_content", "Pleasantness content, positive minus negative"),
    ("paq_acquiescence", "Acquiescence, mean agreement across all items"),
    ("paq_extremity", "Response extremity, within-person SD"),
    ("paq_endpoint", "Endpoint use, fraction at scale extremes"),
]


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
        columns={"z_PC1_score": "pc1_appraisal"}
    )
    df = df.merge(pca, on="row_id", how="left")
    for col in PAQ_ALL + [c for c, _, _ in ITEM_PROFILE]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["lw"] = pd.to_numeric(df["who5_low_flag"], errors="coerce")
    df["z_who5"] = zscore(df["who5_percent"])

    df["paq_positive"] = df[PAQ_POSITIVE].mean(axis=1)
    df["paq_negative"] = df[PAQ_NEGATIVE].mean(axis=1)
    df["paq_neutral"] = df[PAQ_NEUTRAL].mean(axis=1)
    df["paq_content"] = df["paq_positive"] - df["paq_negative"]
    df["paq_acquiescence"] = df[PAQ_ALL].mean(axis=1)
    df["paq_extremity"] = df[PAQ_ALL].std(axis=1, ddof=1)
    df["paq_endpoint"] = df[PAQ_ALL].isin([1, 5]).mean(axis=1)
    return df


def fit_cluster(data: pd.DataFrame, formula: str):
    return smf.ols(formula, data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["site_key"]}
    )


def term(model, name: str) -> dict:
    ci = model.conf_int().loc[name]
    return {
        "estimate": float(model.params[name]),
        "se": float(model.bse[name]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p": float(model.pvalues[name]),
    }


def who5_on(df: pd.DataFrame, target: str) -> dict:
    d = df.copy()
    d["z_target"] = zscore(d[target])
    d = d.dropna(subset=["z_target", "z_who5", "site_key"])
    m = fit_cluster(d, "z_target ~ z_who5 + C(site_key)")
    out = term(m, "z_who5")
    out["n"] = int(m.nobs)
    return out


def index_models(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, label in INDICES:
        r = who5_on(df, col)
        rows.append({"index": col, "label": label, **r})
    out = pd.DataFrame(rows)
    out["q"] = bh_q(out["p"])
    return out


def item_profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, label, item_type in ITEM_PROFILE:
        r = who5_on(df, col)
        rows.append({"item": col, "label": label, "item_type": item_type, **r})
    out = pd.DataFrame(rows)
    out["q"] = bh_q(out["p"])
    return out


def acquiescence_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    """Does the WHO-5 effect on integrated appraisal survive control for the
    person's agreement tendency, measured from the separate PAQ battery?"""
    rows = []
    for target, label in [
        ("overall_soundscape", "Overall soundscape"),
        ("soundscape_appropriateness", "Soundscape appropriateness"),
        ("perceived_loudness", "Perceived loudness"),
    ]:
        d = df.copy()
        d["z_target"] = zscore(d[target])
        d["z_acq"] = zscore(d["paq_acquiescence"])
        d = d.dropna(subset=["z_target", "z_who5", "z_acq", "site_key"])
        base = fit_cluster(d, "z_target ~ z_who5 + C(site_key)")
        adj = fit_cluster(d, "z_target ~ z_who5 + z_acq + C(site_key)")
        b0 = term(base, "z_who5")
        b1 = term(adj, "z_who5")
        rows.append(
            {
                "target": target,
                "label": label,
                "n": int(base.nobs),
                "who5_base": b0["estimate"],
                "who5_base_p": b0["p"],
                "who5_acq_adjusted": b1["estimate"],
                "who5_acq_adjusted_p": b1["p"],
                "change_pct": 100 * (b1["estimate"] - b0["estimate"]) / b0["estimate"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    indices = index_models(df)
    profile = item_profile(df)
    decomp = acquiescence_decomposition(df)
    indices.to_csv(TABLE_DIR / "rating_indices.csv", index=False, encoding="utf-8-sig")
    profile.to_csv(TABLE_DIR / "item_profile.csv", index=False, encoding="utf-8-sig")
    decomp.to_csv(TABLE_DIR / "acquiescence_decomposition.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
