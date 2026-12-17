"""Space types."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf

from scipy import stats

from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "10"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

INPUT_PATH = PROJECT_DIR / "work" / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

PCA_SCORES_PATH = PROJECT_DIR / "work" / "08" / "outcome" / "tables" / "pca_scores.csv"

TYPOLOGY_PATH = SCRIPT_DIR / "site_typology.csv"

TABLE_DIR = ANALYSIS_DIR / "outcome" / "tables"

OUTCOMES = [
    ("pc1_appraisal", "Soundscape appraisal profile PC1"),
    ("overall_soundscape", "Overall soundscape"),
    ("isop", "ISO pleasantness"),
    ("pleasant", "Pleasant"),
    ("soundscape_appropriateness", "Soundscape appropriateness"),
    ("visit_frequency_desired", "Desired revisit frequency"),
]

ENV_DESCRIPTORS = [
    ("natural_sounds", "Natural sounds"),
    ("traffic_noise", "Traffic noise"),
    ("human_sounds", "Human sounds"),
    ("other_noise", "Other noise"),
    ("perceived_loudness", "Perceived loudness"),
    ("laeq_a", "LAeq"),
]

VERIFY_FLIP = {"CN_003_奥林匹克": "green", "EU_028_RussellSq": "built"}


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


def hedges_g(a, b) -> float:
    """Bias-corrected standardised mean difference, a minus b."""
    a = pd.to_numeric(a, errors="coerce").dropna()
    b = pd.to_numeric(b, errors="coerce").dropna()
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return np.nan
    return ((a.mean() - b.mean()) / sp) * (1 - 3 / (4 * (na + nb) - 9))


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(INPUT_PATH)
    pca = pd.read_csv(PCA_SCORES_PATH)[["row_id", "z_PC1_score"]].rename(
        columns={"z_PC1_score": "pc1_appraisal"}
    )
    df = df.merge(pca, on="row_id", how="left")

    typ = pd.read_csv(TYPOLOGY_PATH)
    df = df.merge(
        typ[["site_key", "space_type", "space_class"]],
        on="site_key",
        how="left",
    )
    unmatched = sorted(df.loc[df["space_type"].isna(), "site_key"].dropna().unique())
    if unmatched:
        raise ValueError(f"Sites without a typology entry: {unmatched}")

    df["lw"] = pd.to_numeric(df["who5_low_flag"], errors="coerce")
    df["built"] = (df["space_type"] == "built").astype(int)
    df["z_who5"] = zscore(df["who5_percent"])
    df["eu"] = (df["region_world"] == "Europe").astype(int)
    return df, typ


def make_design(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    d = df.copy()
    d["z_outcome"] = zscore(d[outcome])
    d = d.dropna(subset=["z_outcome", "lw", "built", "z_who5", "site_key", "region_world"]).copy()
    d["lw_x_built"] = d["lw"] * d["built"]
    d["zwho5_x_built"] = d["z_who5"] * d["built"]
    d["lw_x_eu"] = d["lw"] * d["eu"]
    return d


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


def contrast(model, expr: str) -> dict:
    tt = model.t_test(expr)
    ci = np.ravel(tt.conf_int())
    return {
        "estimate": float(np.ravel(tt.effect)[0]),
        "se": float(np.ravel(tt.sd)[0]),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "p": float(np.ravel(tt.pvalue)[0]),
    }


def space_type_main_effect(df: pd.DataFrame) -> pd.DataFrame:
    """Finding 1. Region-adjusted, between-site space-type effect on appraisal,
    alongside the wellbeing gap from the same model so the two are comparable."""
    rows = []
    for outcome, label in OUTCOMES:
        d = make_design(df, outcome)
        m = fit_cluster(d, "z_outcome ~ lw + built + C(region_world)")
        built = term(m, "built")
        wb = term(m, "lw")
        # green-LW versus built-HW: predicted values differ by (lw - built)
        gap_vs_offset = contrast(m, "lw - built")
        rows.append(
            {
                "outcome": outcome,
                "label": label,
                "n": int(m.nobs),
                "space_type_effect": built["estimate"],
                "space_ci_low": built["ci_low"],
                "space_ci_high": built["ci_high"],
                "space_p": built["p"],
                "wellbeing_gap": wb["estimate"],
                "wb_ci_low": wb["ci_low"],
                "wb_ci_high": wb["ci_high"],
                "wb_p": wb["p"],
                "greenLW_minus_builtHW": gap_vs_offset["estimate"],
                "greenLW_minus_builtHW_ci_low": gap_vs_offset["ci_low"],
                "greenLW_minus_builtHW_ci_high": gap_vs_offset["ci_high"],
                "greenLW_minus_builtHW_p": gap_vs_offset["p"],
            }
        )
    out = pd.DataFrame(rows)
    out["space_q"] = bh_q(out["space_p"])
    out["wb_q"] = bh_q(out["wb_p"])
    return out


def interaction_models(df: pd.DataFrame, exposure: str) -> pd.DataFrame:
    """Finding 2. exposure is 'lw' (binary LW vs HW) or 'z_who5' (gradient)."""
    inter = "lw_x_built" if exposure == "lw" else "zwho5_x_built"
    rows = []
    for outcome, label in OUTCOMES:
        d = make_design(df, outcome)
        m = fit_cluster(d, f"z_outcome ~ {exposure} + {inter} + C(site_key)")
        green = term(m, exposure)
        built = contrast(m, f"{exposure} + {inter}")
        diff = term(m, inter)
        rows.append(
            {
                "outcome": outcome,
                "label": label,
                "n": int(m.nobs),
                "site_n": int(d["site_key"].nunique()),
                "green_effect": green["estimate"],
                "green_ci_low": green["ci_low"],
                "green_ci_high": green["ci_high"],
                "green_p": green["p"],
                "built_effect": built["estimate"],
                "built_ci_low": built["ci_low"],
                "built_ci_high": built["ci_high"],
                "built_p": built["p"],
                "interaction": diff["estimate"],
                "interaction_ci_low": diff["ci_low"],
                "interaction_ci_high": diff["ci_high"],
                "interaction_p": diff["p"],
            }
        )
    out = pd.DataFrame(rows)
    out["interaction_q"] = bh_q(out["interaction_p"])
    out["green_q"] = bh_q(out["green_p"])
    out["built_q"] = bh_q(out["built_p"])
    return out


def consistency_flip(df: pd.DataFrame) -> pd.DataFrame:
    d2 = df.copy()
    d2["space_type"] = d2["site_key"].map(VERIFY_FLIP).fillna(d2["space_type"])
    d2["built"] = (d2["space_type"] == "built").astype(int)
    return interaction_models(d2, "lw")


def typology_validation(df: pd.DataFrame) -> pd.DataFrame:
    """Site-level contrast: 14 green site means versus 16 built site means.
    Hedges g is the individual-level effect size for description."""
    cols = [c for c, _ in ENV_DESCRIPTORS]
    num = df[["site_key", "space_type"]].copy()
    for c in cols:
        num[c] = pd.to_numeric(df[c], errors="coerce")
    site_means = num.groupby(["site_key", "space_type"], observed=True)[cols].mean().reset_index()
    rows = []
    for col, label in ENV_DESCRIPTORS:
        g_sites = site_means.loc[site_means["space_type"] == "green", col].dropna()
        b_sites = site_means.loc[site_means["space_type"] == "built", col].dropna()
        g_ind = num.loc[num["space_type"] == "green", col].dropna()
        b_ind = num.loc[num["space_type"] == "built", col].dropna()
        tt = stats.ttest_ind(b_sites, g_sites, equal_var=False)
        rows.append(
            {
                "descriptor": col,
                "label": label,
                "green_site_mean": float(g_sites.mean()),
                "built_site_mean": float(b_sites.mean()),
                "n_green_sites": int(len(g_sites)),
                "n_built_sites": int(len(b_sites)),
                "g_built_minus_green": hedges_g(b_ind, g_ind),
                "site_level_p": float(tt.pvalue),
            }
        )
    out = pd.DataFrame(rows)
    out["site_level_q"] = bh_q(out["site_level_p"])
    return out


def descriptive_means(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome, label in OUTCOMES:
        zcol = zscore(df[outcome])
        for st in ["green", "built"]:
            for grp in ["LW", "HW"]:
                mask = (df["space_type"] == st) & (df["who5_group"] == grp)
                raw = pd.to_numeric(df.loc[mask, outcome], errors="coerce").dropna()
                z = zcol[mask].dropna()
                se = float(z.std(ddof=1) / np.sqrt(len(z))) if len(z) > 1 else np.nan
                rows.append(
                    {
                        "outcome": outcome,
                        "label": label,
                        "space_type": st,
                        "who5_group": grp,
                        "n": int(len(raw)),
                        "mean_raw": float(raw.mean()) if len(raw) else np.nan,
                        "mean_z": float(z.mean()) if len(z) else np.nan,
                        "se_z": se,
                        "ci_low_z": float(z.mean() - 1.96 * se) if len(z) > 1 else np.nan,
                        "ci_high_z": float(z.mean() + 1.96 * se) if len(z) > 1 else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df, typ = load_data()
    main_effect = space_type_main_effect(df)
    binary = interaction_models(df, "lw")
    flip = consistency_flip(df)
    validation = typology_validation(df)
    dmeans = descriptive_means(df)
    main_effect.to_csv(TABLE_DIR / "space_type_main_effect.csv", index=False, encoding="utf-8-sig")
    binary.to_csv(
        TABLE_DIR / "space_type_interaction_binary.csv", index=False, encoding="utf-8-sig"
    )
    flip.to_csv(TABLE_DIR / "typology_consistency_flip.csv", index=False, encoding="utf-8-sig")
    validation.to_csv(
        TABLE_DIR / "typology_environmental_validation.csv", index=False, encoding="utf-8-sig"
    )
    dmeans.to_csv(TABLE_DIR / "descriptive_means_by_type.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
