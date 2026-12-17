"""Principal components."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import statsmodels.formula.api as smf


from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "08"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

INPUT_PATH = PROJECT_DIR / "work" / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

TABLE_DIR = ANALYSIS_DIR / "outcome" / "tables"

PCA_VARIABLES = [
    ("traffic_noise", "Traffic noise"),
    ("human_sounds", "Human sounds"),
    ("natural_sounds", "Natural sounds"),
    ("other_noise", "Other noise"),
    ("isop", "ISO pleasantness"),
    ("isoe", "ISO eventfulness"),
    ("pleasant", "Pleasant"),
    ("chaotic", "Chaotic"),
    ("vibrant", "Vibrant"),
    ("uneventful", "Uneventful"),
    ("calm", "Calm"),
    ("annoying", "Annoying"),
    ("eventful", "Eventful"),
    ("monotonous", "Monotonous"),
    ("overall_soundscape", "Overall soundscape"),
    ("soundscape_appropriateness", "Soundscape appropriateness"),
    ("perceived_loudness", "Perceived loudness"),
]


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


def run_pca(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cols = [col for col, _ in PCA_VARIABLES]
    labels = dict(PCA_VARIABLES)
    pca_df = df.dropna(
        subset=cols + ["who5_low_flag", "who5_percent", "site_key", "region_world"]
    ).copy()
    z = pca_df[cols].apply(zscore)
    matrix = z.to_numpy()
    _, singular_values, vt = np.linalg.svd(matrix, full_matrices=False)
    loadings = vt.T
    explained = singular_values**2 / np.sum(singular_values**2)
    # SVD signs can change across linear algebra libraries. Keep the axes
    # used in Table S19, applying each sign to both loadings and scores.
    anchors = [
        ("overall_soundscape", 1),
        ("isoe", -1),
        ("traffic_noise", -1),
        ("vibrant", 1),
        ("human_sounds", -1),
    ]
    for axis, (variable, direction) in enumerate(anchors):
        if loadings[cols.index(variable), axis] * direction < 0:
            loadings[:, axis] *= -1
    scores = matrix @ loadings

    loadings_df = pd.DataFrame(loadings[:, :5], columns=[f"PC{i}" for i in range(1, 6)])
    loadings_df.insert(0, "variable", cols)
    loadings_df.insert(1, "label", [labels[c] for c in cols])

    explained_df = pd.DataFrame(
        {
            "component": [f"PC{i}" for i in range(1, len(explained) + 1)],
            "explained_variance_ratio": explained,
            "cumulative_explained_variance": np.cumsum(explained),
        }
    )

    score_cols = [f"PC{i}_score" for i in range(1, 6)]
    scores_df = pca_df[
        [
            "row_id",
            "region_world",
            "site_key",
            "site_label",
            "who5_group",
            "who5_low_flag",
            "who5_percent",
        ]
    ].copy()
    for i, col in enumerate(score_cols):
        scores_df[col] = scores[:, i]
        scores_df[f"z_{col}"] = zscore(scores_df[col])
    return loadings_df, explained_df, scores_df


def component_models(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i in range(1, 6):
        outcome = f"z_PC{i}_score"
        for model_name, formula in {
            "binary_site_adjusted": f"{outcome} ~ who5_low_flag + C(site_key)",
            "continuous_site_adjusted": f"{outcome} ~ z_who5 + C(site_key)",
            "binary_region_interaction": f"{outcome} ~ who5_low_flag + who5_low_flag:europe_flag + C(site_key)",
        }.items():
            d = scores.copy()
            d["z_who5"] = zscore(d["who5_percent"])
            d["europe_flag"] = d["region_world"].eq("Europe").astype(int)
            model = smf.ols(formula, data=d).fit(
                cov_type="cluster", cov_kwds={"groups": d["site_key"]}
            )
            if model_name == "binary_site_adjusted":
                terms = [("LW-HW", "who5_low_flag")]
            elif model_name == "continuous_site_adjusted":
                terms = [("WHO-5 gradient", "z_who5")]
            else:
                terms = [
                    ("LW-HW China", "who5_low_flag"),
                    ("Europe minus China interaction", "who5_low_flag:europe_flag"),
                ]
            for term_label, term in terms:
                rows.append(
                    {
                        "component": f"PC{i}",
                        "model": model_name,
                        "term": term_label,
                        "n": int(model.nobs),
                        "site_n": int(d["site_key"].nunique()),
                        "estimate": model.params[term],
                        "ci_low": model.conf_int().loc[term, 0],
                        "ci_high": model.conf_int().loc[term, 1],
                        "p": model.pvalues[term],
                        "r_squared": model.rsquared,
                    }
                )
    out = pd.DataFrame(rows)
    out["q"] = out.groupby(["model", "term"], group_keys=False)["p"].apply(bh_q)
    return out


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_PATH)
    loadings, explained, scores = run_pca(df)
    models = component_models(scores)
    loadings.to_csv(TABLE_DIR / "pca_loadings.csv", index=False, encoding="utf-8-sig")
    explained.to_csv(TABLE_DIR / "pca_explained_variance.csv", index=False, encoding="utf-8-sig")
    scores.to_csv(TABLE_DIR / "pca_scores.csv", index=False, encoding="utf-8-sig")
    models.to_csv(TABLE_DIR / "pca_component_models.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
