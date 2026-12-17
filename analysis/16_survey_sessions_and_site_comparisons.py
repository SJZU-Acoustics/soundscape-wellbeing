"""Survey sessions and site comparisons."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "16"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

INPUT_PATH = PROJECT_DIR / "work" / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

PCA_SCORES_PATH = PROJECT_DIR / "work" / "08" / "outcome" / "tables" / "pca_scores.csv"

TYPOLOGY_PATH = SCRIPT_DIR / "site_typology.csv"

SITE_CONFOUND_PATH = PROJECT_DIR / "work" / "12" / "outcome" / "tables" / "site_confound.csv"

TABLE_DIR = ANALYSIS_DIR / "outcome" / "tables"

OUTCOMES = [
    ("pc1_appraisal", "Soundscape appraisal profile PC1"),
    ("overall_soundscape", "Overall soundscape"),
    ("isop", "ISO pleasantness"),
    ("soundscape_appropriateness", "Soundscape appropriateness"),
    ("visit_frequency_desired", "Desired revisit frequency"),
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
    df["z_who5"] = zscore(df["who5_percent"])
    df["who5_raw_screen"] = pd.to_numeric(df["who5_total"], errors="coerce") < 13
    df["who5_percent_screen"] = pd.to_numeric(df["who5_percent"], errors="coerce") <= 50
    return df


def threshold_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for name, sub in [
        ("All", df),
        ("China", df[df["region_world"] == "China"]),
        ("Europe", df[df["region_world"] == "Europe"]),
    ]:
        for group in ["LW", "HW"]:
            g = sub[sub["who5_group"] == group]
            rows.append(
                {
                    "sample": name,
                    "who5_group": group,
                    "n": int(len(g)),
                    "pct_of_sample": 100 * len(g) / len(sub) if len(sub) else np.nan,
                    "who5_total_mean": g["who5_total"].mean(),
                    "who5_total_min": g["who5_total"].min(),
                    "who5_total_max": g["who5_total"].max(),
                    "who5_percent_mean": g["who5_percent"].mean(),
                    "who5_percent_min": g["who5_percent"].min(),
                    "who5_percent_max": g["who5_percent"].max(),
                }
            )
    composition = pd.DataFrame(rows)

    checks = pd.DataFrame(
        [
            {
                "rule": "WHO-5 percent <= 50",
                "matches_who5_group": bool(
                    (df["who5_percent_screen"] == df["who5_low_flag"].astype(bool)).all()
                ),
                "mismatches": int(
                    (df["who5_percent_screen"] != df["who5_low_flag"].astype(bool)).sum()
                ),
                "lw_max": df.loc[df["who5_group"] == "LW", "who5_percent"].max(),
                "hw_min": df.loc[df["who5_group"] == "HW", "who5_percent"].min(),
            },
            {
                "rule": "WHO-5 raw < 13",
                "matches_who5_group": bool(
                    (df["who5_raw_screen"] == df["who5_low_flag"].astype(bool)).all()
                ),
                "mismatches": int(
                    (df["who5_raw_screen"] != df["who5_low_flag"].astype(bool)).sum()
                ),
                "lw_max": df.loc[df["who5_group"] == "LW", "who5_total"].max(),
                "hw_min": df.loc[df["who5_group"] == "HW", "who5_total"].min(),
            },
        ]
    )
    return composition, checks


def site_monitoring_table(df: pd.DataFrame) -> pd.DataFrame:
    site = pd.read_csv(SITE_CONFOUND_PATH)
    typ = pd.read_csv(TYPOLOGY_PATH)
    pc1 = site[site["outcome"] == "pc1_appraisal"].copy()
    overall = site[site["outcome"] == "overall_soundscape"].copy()

    base = pc1.merge(
        overall[
            [
                "site_key",
                "observed_mean",
                "adjusted_mean",
                "confound",
                "observed_rank",
                "adjusted_rank",
                "rank_shift",
            ]
        ].rename(
            columns={
                "observed_mean": "overall_observed_z",
                "adjusted_mean": "overall_adjusted_z",
                "confound": "overall_composition_component",
                "observed_rank": "overall_observed_rank",
                "adjusted_rank": "overall_adjusted_rank",
                "rank_shift": "overall_rank_shift",
            }
        ),
        on="site_key",
        how="left",
    )
    base = base.rename(
        columns={
            "region": "region_world",
            "observed_mean": "pc1_observed_z",
            "adjusted_mean": "pc1_adjusted_z",
            "confound": "pc1_composition_component",
            "observed_rank": "pc1_observed_rank",
            "adjusted_rank": "pc1_adjusted_rank",
            "rank_shift": "pc1_rank_shift",
        }
    )
    base = base.merge(
        typ[["site_key", "space_type", "space_class"]],
        on="site_key",
        how="left",
    )
    who = (
        df.groupby("site_key")
        .agg(
            who5_percent_mean=("who5_percent", "mean"),
            lw_n=("who5_low_flag", "sum"),
            total_n=("who5_low_flag", "size"),
        )
        .reset_index()
    )
    who["lw_pct_check"] = 100 * who["lw_n"] / who["total_n"]
    base = base.merge(who, on="site_key", how="left")
    keep = [
        "site_key",
        "site_label",
        "region_world",
        "space_type",
        "space_class",
        "n",
        "lw_pct",
        "who5_percent_mean",
        "pc1_observed_z",
        "pc1_adjusted_z",
        "pc1_composition_component",
        "pc1_observed_rank",
        "pc1_adjusted_rank",
        "pc1_rank_shift",
        "overall_observed_z",
        "overall_adjusted_z",
        "overall_composition_component",
        "overall_observed_rank",
        "overall_adjusted_rank",
        "overall_rank_shift",
    ]
    return base[keep].sort_values(["space_type", "pc1_adjusted_z"], ascending=[True, False])


def cluster_fit(data: pd.DataFrame, formula: str, group_col: str):
    groups = data[group_col]
    try:
        return smf.ols(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": groups})
    except Exception:
        return smf.ols(formula, data=data).fit(cov_type="HC3")


def model_row(
    d: pd.DataFrame, outcome: str, label: str, model_name: str, formula: str, group_col: str
) -> dict:
    m = cluster_fit(d, formula, group_col)
    ci = m.conf_int().loc["z_who5"]
    return {
        "outcome": outcome,
        "label": label,
        "model": model_name,
        "n": int(m.nobs),
        "sites": int(d["site_key"].nunique()),
        "sessions": int(d["session_id"].nunique()),
        "estimate": float(m.params["z_who5"]),
        "se": float(m.bse["z_who5"]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p": float(m.pvalues["z_who5"]),
    }


def europe_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    eu = df[df["region_world"] == "Europe"].copy()
    eu["start_dt"] = pd.to_datetime(eu["start_time"], errors="coerce")
    eu["start_hour"] = eu["start_dt"].dt.hour + eu["start_dt"].dt.minute / 60
    eu["start_hour_c"] = eu["start_hour"] - eu["start_hour"].mean()
    rows = []
    for outcome, label in OUTCOMES:
        d = eu.copy()
        d["z_outcome"] = zscore(d[outcome])
        d = d.dropna(
            subset=["z_outcome", "z_who5", "site_key", "session_id", "start_hour_c"]
        ).copy()
        rows.append(
            model_row(
                d,
                outcome,
                label,
                "Europe site fixed effects",
                "z_outcome ~ z_who5 + C(site_key)",
                "site_key",
            )
        )
        rows.append(
            model_row(
                d,
                outcome,
                label,
                "Europe site fixed effects + start hour",
                "z_outcome ~ z_who5 + start_hour_c + C(site_key)",
                "site_key",
            )
        )
        rows.append(
            model_row(
                d,
                outcome,
                label,
                "Europe session fixed effects",
                "z_outcome ~ z_who5 + C(session_id)",
                "session_id",
            )
        )
        rows.append(
            model_row(
                d,
                outcome,
                label,
                "Europe session fixed effects + start hour",
                "z_outcome ~ z_who5 + start_hour_c + C(session_id)",
                "session_id",
            )
        )
    out = pd.DataFrame(rows)
    base = out[out["model"] == "Europe site fixed effects"][["outcome", "estimate"]].rename(
        columns={"estimate": "base_estimate"}
    )
    out = out.merge(base, on="outcome", how="left")
    out["retention_vs_site_fe_pct"] = 100 * out["estimate"] / out["base_estimate"]
    return out


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    composition, checks = threshold_tables(df)
    monitoring = site_monitoring_table(df)
    sensitivity = europe_sensitivity(df)
    composition.to_csv(TABLE_DIR / "who5_sample_composition.csv", index=False)
    checks.to_csv(TABLE_DIR / "who5_threshold_check.csv", index=False)
    monitoring.to_csv(TABLE_DIR / "site_monitoring_synthesis.csv", index=False)
    sensitivity.to_csv(TABLE_DIR / "europe_session_time_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
