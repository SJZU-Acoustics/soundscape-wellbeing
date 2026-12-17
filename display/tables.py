"""Generate LaTeX tabular fragments and longtable rows for Tables S1–S20."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
EXP = PROJECT / "work"
OUT = PROJECT / "output"


def T(analysis: str, name: str) -> pd.DataFrame:
    return pd.read_csv(EXP / analysis / "outcome" / "tables" / name)


# ----------------------------------------------------------------------------
# formatting
# ----------------------------------------------------------------------------
def num(x, nd: int = 3, plus: bool = False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "---"
    s = f"{abs(x):.{nd}f}"
    if x < 0 and float(s) != 0:
        return "$-$" + s
    if plus and x > 0:
        return "+" + s
    return s


def ci(lo, hi, nd: int = 3) -> str:
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
        return "---"
    return f"[{num(lo, nd)}, {num(hi, nd)}]"


def pval(p) -> str:
    if p is None or not np.isfinite(p):
        return "---"
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def pct(x, nd: int = 1, plus: bool = False) -> str:
    return num(x, nd, plus)


def intn(x) -> str:
    return f"{int(x):,}"


def tabular(
    colspec: str, header: list[str] | str, rows: list[list[str]], extra_head: str = ""
) -> str:
    head = header if isinstance(header, str) else " & ".join(header) + r" \\"
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    return f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{extra_head}{head}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"


def rows_only(rows: list[list[str]]) -> str:
    return "\n".join(" & ".join(r) + r" \\" for r in rows) + "\n"


def write(name: str, text: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text, encoding="utf-8")
    print("wrote", name)


CORE_ORDER = [
    "pc1_appraisal",
    "overall_soundscape",
    "isop",
    "pleasant",
    "soundscape_appropriateness",
    "visit_frequency_desired",
    "perceived_loudness",
    "chaotic",
    "annoying",
    "natural_sounds",
    "human_sounds",
    "other_noise",
]
LABELS = {
    "pc1_appraisal": "Soundscape appraisal profile PC1",
    "overall_soundscape": "Overall soundscape",
    "isop": "ISO pleasantness",
    "isoe": "ISO eventfulness",
    "pleasant": "Pleasant",
    "soundscape_appropriateness": "Soundscape appropriateness",
    "visit_frequency_desired": "Desire to return",
    "visit_frequency_current": "Current visit frequency",
    "perceived_loudness": "Perceived loudness",
    "chaotic": "Chaotic",
    "annoying": "Annoying",
    "natural_sounds": "Natural sounds",
    "human_sounds": "Human sounds",
    "other_noise": "Other noise",
    "traffic_noise": "Traffic noise",
    "calm": "Calm",
    "vibrant": "Vibrant",
    "eventful": "Eventful",
    "uneventful": "Uneventful",
    "monotonous": "Monotonous",
}
CHINA_SITE_EN = {
    1: "Zhongshan Square",
    2: "Dadong Square",
    3: "Olympic Park",
    4: "Zhongshan Park",
    5: "Quan Park",
    6: "Linli Park",
    7: "Changbaidao Park",
    9: "Laomo Park",
    10: "Luoshiquan Ecological Park",
    11: "Fangta Park",
    12: "Nanhu Park",
    13: "Beiling Park",
}


SITE_LABELS = (
    pd.read_csv(Path(__file__).with_name("site_labels.csv")).set_index("source")["label"].to_dict()
)


def site_name(row) -> str:
    if row["region_world"] == "China":
        return CHINA_SITE_EN[int(row["site_code"])]
    return SITE_LABELS[str(row["site_label"])]


def core_sort(df: pd.DataFrame, col: str = "outcome") -> pd.DataFrame:
    order = {k: i for i, k in enumerate(CORE_ORDER)}
    return df.assign(_o=df[col].map(order)).sort_values("_o", kind="stable").drop(columns="_o")


# ----------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------
def sample_by_site() -> None:
    d = T("04", "site_summary.csv")
    rows = []
    for _, r in d.iterrows():
        rows.append(
            [
                r["region_world"],
                site_name(r),
                intn(r["rows"]),
                intn(r["lw_n"]),
                intn(r["hw_n"]),
                f"{r['mean_who5']:.2f}",
                num(r["mean_isop"], 2),
                f"{r['mean_overall']:.2f}",
                f"{r['mean_loudness']:.2f}",
                f"{r['lw_pct']:.1f}",
                "Y" if bool(r["has_min_10_each_group"]) else "N",
            ]
        )
    write(
        "Table_S1.tex",
        tabular(
            "@{} l l r r r r r r r r c @{}",
            [
                "Region",
                "Site",
                "$N$",
                "LW",
                "HW",
                "WHO-5",
                r"\textit{ISO-P}",
                "$\\mathit{OA}$",
                "Loudness",
                "LW \\%",
                "Eligible",
            ],
            rows,
        ),
    )


def per_site_direction() -> None:
    contrasts = pd.read_csv(PROJECT / "work/display/fig2_site_contrasts.csv")
    lower_counts = (
        contrasts[contrasts.eligible_min_10_each & contrasts.diff_lw_minus_hw.lt(0)]
        .groupby("outcome")
        .size()
    )
    d = T("04", "site_heterogeneity_summary.csv")
    order = [
        "overall_soundscape",
        "soundscape_appropriateness",
        "perceived_loudness",
        "isop",
        "isoe",
        "pleasant",
        "calm",
        "vibrant",
        "eventful",
        "annoying",
        "chaotic",
        "monotonous",
        "uneventful",
        "traffic_noise",
        "human_sounds",
        "natural_sounds",
        "other_noise",
        "visit_frequency_desired",
        "visit_frequency_current",
    ]
    fam = {
        "Integrated evaluation": "Integrated evaluation",
        "ISO coordinates": "ISO coordinate",
        "Affective quality": "Affective quality",
        "Sound source perception": "Sound source",
        "Visit behaviour": "Visit behaviour",
    }
    d = d.set_index("outcome").loc[order].reset_index()
    rows = []
    for _, r in d.iterrows():
        worse = intn(lower_counts.get(r["outcome"], 0))
        lab = (
            "Overall sound-environment evaluation"
            if r["outcome"] == "overall_soundscape"
            else LABELS[r["outcome"]]
        )
        rows.append([lab, fam[r["outcome_group"]], intn(r["eligible_site_n"]), worse])
    write(
        "Table_S2.tex",
        tabular(
            "@{} l l r r @{}",
            ["Outcome", "Outcome family", "Eligible sites", "Sites with LW below HW"],
            rows,
        ),
    )


def mixed_models() -> None:
    d = T("09", "mixed_effects_models.csv")
    d = core_sort(d)
    rows = []
    for _, r in d.iterrows():
        exp = "LW $-$ HW" if r["exposure"] == "binary_lw_hw" else "WHO-5 gradient"
        spec = "RIS" if r["random_spec"] == "random_intercept_site" else "RIS + slope"
        rows.append(
            [
                LABELS[r["outcome"]],
                exp,
                spec,
                intn(r["n"]),
                num(r["estimate"]),
                ci(r["ci_low"], r["ci_high"]),
                pval(r["p"]),
                pval(r["q"]),
                f"{r['aic']:.1f}",
                "Y" if bool(r["converged"]) else "N",
            ]
        )
    write("Table_S3.tex", rows_only(rows))


def region_interaction() -> None:
    from region_units import standardised_contrasts

    d = standardised_contrasts()
    d = d[d.model == "site_adjusted_interaction"]
    order = [
        "overall_soundscape",
        "isop",
        "pleasant",
        "soundscape_appropriateness",
        "perceived_loudness",
        "chaotic",
        "visit_frequency_desired",
    ]
    rows = []
    for o in order:
        g = d[d.outcome == o].set_index("term")
        c, e, i = (
            g.loc["LW-HW in China"],
            g.loc["LW-HW in Europe"],
            g.loc["Europe minus China interaction"],
        )
        rows.append(
            [
                LABELS[o],
                intn(c["n"]),
                num(c["estimate"], plus=True),
                ci(c["ci_low"], c["ci_high"]),
                num(e["estimate"], plus=True),
                ci(e["ci_low"], e["ci_high"]),
                num(i["estimate"], plus=True),
                ci(i["ci_low"], i["ci_high"]),
                pval(i["p"]),
                pval(i["q"]),
            ]
        )
    extra = (
        "& & \\multicolumn{2}{c}{China sample} & \\multicolumn{2}{c}{Europe sample} & \\multicolumn{4}{c}{Interaction (Europe $-$ China)} \\\\\n"
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-10}\n"
    )
    write(
        "Table_S4.tex",
        tabular(
            "@{} l c r l r l r l r r @{}",
            [
                "Outcome",
                "$N$",
                "Effect (SD)",
                "95\\% CI",
                "Effect (SD)",
                "95\\% CI",
                "Effect (SD)",
                "95\\% CI",
                "$p$",
                "$q$",
            ],
            rows,
            extra,
        ),
    )


def quantile_gradient() -> None:
    d = T("15", "quantile_gradient.csv")
    rows = []
    for _, r in d.iterrows():
        rows.append(
            [
                r["label"],
                f"{r['tau']:.2f}",
                num(r["estimate"]),
                ci(r["ci_low"], r["ci_high"]),
                num(r["ols_slope"]),
            ]
        )
    write(
        "Table_S6.tex",
        tabular(
            "@{} l c r l r @{}",
            ["Outcome", "Quantile $\\tau$", "Slope", "95\\% CI", "OLS slope"],
            rows,
        ),
    )


def typology_reassignment() -> None:
    d = T("10", "typology_consistency_flip.csv")
    rows = []
    for _, r in d.iterrows():
        rows.append(
            [
                LABELS[r["outcome"]],
                intn(r["n"]),
                intn(r["site_n"]),
                num(r["green_effect"]),
                ci(r["green_ci_low"], r["green_ci_high"]),
                pval(r["green_q"]),
                num(r["built_effect"]),
                ci(r["built_ci_low"], r["built_ci_high"]),
                pval(r["built_q"]),
                num(r["interaction"]),
                ci(r["interaction_ci_low"], r["interaction_ci_high"]),
                pval(r["interaction_p"]),
                pval(r["interaction_q"]),
            ]
        )
    extra = (
        "& & & \\multicolumn{3}{c}{Green / restorative} & \\multicolumn{3}{c}{Built / hard} & \\multicolumn{4}{c}{Interaction} \\\\\n"
        "\\cmidrule(lr){4-6} \\cmidrule(lr){7-9} \\cmidrule(lr){10-13}\n"
    )
    write(
        "Table_S7.tex",
        tabular(
            "@{} l r r r l r r l r r l r r @{}",
            [
                "Outcome",
                "$N$",
                "Sites",
                "Effect",
                "95\\% CI",
                "$q$",
                "Effect",
                "95\\% CI",
                "$q$",
                "Effect",
                "95\\% CI",
                "$p$",
                "$q$",
            ],
            rows,
            extra,
        ),
    )


def covariate_models() -> None:
    d = T("09", "covariate_robustness_models.csv")
    d = core_sort(d)
    spec = {
        "base_site": "Site FE",
        "age_gender": "+ age, gender",
        "available_demographic_context": "+ full controls",
    }
    rows = []
    for _, r in d.iterrows():
        exp = "LW $-$ HW" if r["exposure"] == "binary_lw_hw" else "WHO-5 gradient"
        rows.append(
            [
                LABELS[r["outcome"]],
                exp,
                spec[r["model_spec"]],
                intn(r["n"]),
                num(r["estimate"]),
                ci(r["ci_low"], r["ci_high"]),
                pval(r["p"]),
                f"{r['r_squared']:.3f}",
                pval(r["q"]),
            ]
        )
    write("Table_S9.tex", rows_only(rows))


def ordinal_sensitivity() -> None:
    d = T("17", "ordinal_vs_linear_comparison.csv")
    lab = {
        "overall_soundscape": "Overall sound-environment",
        "pleasant": "Pleasant",
        "visit_frequency_desired": "Desire to return",
        "soundscape_appropriateness": "Soundscape appropriateness",
        "perceived_loudness": "Perceived loudness",
        "chaotic": "Chaotic",
    }
    rows = []
    for exposure, exp_label in [
        ("binary_lw_hw", "LW vs HW"),
        ("continuous_who5", "WHO-5 gradient"),
    ]:
        g = d[d.exposure == exposure].copy()
        g["_a"] = g["log_odds"].abs()
        g = g.sort_values("_a", ascending=False)
        for _, r in g.iterrows():
            rows.append(
                [
                    lab[r["outcome_col"]],
                    exp_label,
                    intn(r["n"]),
                    num(r["log_odds"]),
                    ci(r["ci_lo"], r["ci_hi"]),
                    pval(r["q_value"]),
                    num(r["linear_estimate_sd"]),
                    pval(r["linear_q"]),
                    "yes" if bool(r["same_sign"]) and bool(r["both_q_lt_05"]) else "no",
                ]
            )
    extra = (
        "& & & \\multicolumn{3}{c}{Ordinal mixed model} & \\multicolumn{2}{c}{Linear comparator} & \\\\\n"
        "\\cmidrule(lr){4-6} \\cmidrule(lr){7-8}\n"
    )
    write(
        "Table_S10.tex",
        tabular(
            "@{} l l r r l r r r c @{}",
            [
                "Outcome",
                "Exposure",
                "$N$",
                "Log-odds",
                "95\\% CI",
                "$q$",
                "Effect (SD)",
                "$q$",
                "Agree",
            ],
            rows,
            extra,
        ),
    )


def acoustic_adjusted() -> None:
    d = core_sort(T("05", "acoustic_adjusted_wellbeing_effects.csv"))
    rows = []
    for _, r in d.iterrows():
        rows.append(
            [
                LABELS[r["outcome"]],
                intn(r["n"]),
                intn(r["site_n"]),
                num(r["base_low_wellbeing_coef_sd"]),
                num(r["adjusted_low_wellbeing_coef_sd"]),
                num(r["absolute_attenuation_sd"]),
                pct(r["relative_attenuation_pct"]),
                f"{r['base_r_squared']:.3f}",
                f"{r['adjusted_r_squared']:.3f}",
                f"{r['delta_r_squared']:.3f}",
                pval(r["base_q"]),
                pval(r["adjusted_q"]),
            ]
        )
    write(
        "Table_S11.tex",
        tabular(
            "@{} l r r r r r r r r r r r @{}",
            [
                "Outcome",
                "$N$",
                "Sites",
                "Base (SD)",
                "Adj (SD)",
                "Change (SD)",
                "Atten (\\%)",
                "Base $R^2$",
                "Adj $R^2$",
                "$\\Delta R^2$",
                "Base $q$",
                "Adj $q$",
            ],
            rows,
        ),
    )


def acoustic_subsample() -> None:
    d = T("19", "subsample_balance.csv").set_index("sample")
    full, sub = d.iloc[0], d.iloc[1]
    spec = [
        ("N respondents", "n_total", 0),
        ("N sites", "n_sites", 0),
        ("\\% LW", "pct_lw", 1),
        ("\\% China", "pct_china", 1),
        ("\\% Europe", "pct_europe", 1),
        ("\\% restorative/green", "pct_green", 1),
        ("\\% built/hard", "pct_built", 1),
        ("WHO-5 mean (percentage)", "who5_mean", 2),
        ("WHO-5 SD", "who5_sd", 2),
        ("Mean age (years)", "age_mean", 1),
        ("\\% female", "pct_female", 1),
        ("Mean overall soundscape (1--5)", "mean_overall_soundscape", 3),
        ("Mean ISO pleasantness ($-$1 to +1)", "mean_isop", 3),
        ("Mean soundscape appropriateness", "mean_soundscape_appropriateness", 3),
        ("Mean perceived loudness", "mean_perceived_loudness", 3),
        ("Mean pleasant", "mean_pleasant", 3),
        ("Mean chaotic", "mean_chaotic", 3),
        ("Mean desire to return", "mean_visit_frequency_desired", 3),
    ]
    rows = []
    for lab, col, nd in spec:
        a, b = full[col], sub[col]
        if nd == 0:
            rows.append([lab, intn(a), intn(b), num(b - a, 0, plus=True).replace("$-$", "$-$")])
        else:
            rows.append([lab, f"{a:.{nd}f}", f"{b:.{nd}f}", num(b - a, nd, plus=True)])
    write(
        "Table_S12.tex",
        tabular(
            "@{} l r r r @{}",
            ["Variable", "Full perceptual sample", "Acoustic complete case", "Difference"],
            rows,
        ),
    )


def congruence() -> None:
    r = T("14", "region_congruence.csv")
    rows = [
        [x["comparison"], x["component"].lower(), f"{x['congruence']:.2f}"] for _, x in r.iterrows()
    ]
    write(
        "Table_S13.tex",
        tabular("@{} l l r @{}", ["Comparison", "Component", "Tucker coefficient"], rows),
    )
    l = T("14", "language_congruence.csv")
    lab = {
        "eng": "English (eng)",
        "ita": "Italian (ita)",
        "spa": "Spanish (spa)",
        "普通话": "Mandarin (Putonghua)",
    }
    rows = [
        [lab[x["language"]], intn(x["n"]), f"{x['Pleasantness']:.3f}", f"{x['Eventfulness']:.3f}"]
        for _, x in l.iterrows()
    ]
    write(
        "Table_S14.tex",
        tabular("@{} l c r r @{}", ["Language", "$N$", "pleasantness", "eventfulness"], rows),
    )


def pc1_robustness() -> None:
    d = T("20", "pc1_robustness_gap.csv")
    rows = []
    for _, r in d.iterrows():
        rows.append(
            [
                r["specification"],
                intn(r["n"]),
                num(r["lw_beta"]),
                ci(r["lw_ci_lo"], r["lw_ci_hi"]),
                pval(r["lw_p"]),
                num(r["who5_beta"]),
                ci(r["who5_ci_lo"], r["who5_ci_hi"]),
                pval(r["who5_p"]),
            ]
        )
    extra = (
        "& & \\multicolumn{3}{c}{LW $-$ HW gap (SD)} & \\multicolumn{3}{c}{Continuous WHO-5 (SD/SD)} \\\\\n"
        "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}\n"
    )
    write(
        "Table_S15.tex",
        tabular(
            "@{} l c r l r r l r @{}",
            ["Specification", "$N$", "Effect", "95\\% CI", "$p$", "Effect", "95\\% CI", "$p$"],
            rows,
            extra,
        ),
    )


def europe_session() -> None:
    d = T("16", "europe_session_time_sensitivity.csv")
    rows = []
    for _, r in d.iterrows():
        rows.append(
            [
                LABELS[r["outcome"]],
                r["model"].replace("Europe ", ""),
                intn(r["n"]),
                intn(r["sites"]),
                intn(r["sessions"]),
                num(r["estimate"]),
                f"{r['se']:.3f}",
                ci(r["ci_low"], r["ci_high"]),
                pval(r["p"]),
                f"{r['retention_vs_site_fe_pct']:.1f}",
            ]
        )
    write(
        "Table_S16.tex",
        tabular(
            "@{} l l r r r r r l r r @{}",
            [
                "Outcome",
                "Specification",
                "$N$",
                "Sites",
                "Sessions",
                "Slope",
                "SE",
                "95\\% CI",
                "$p$",
                "Ret. (\\%)",
            ],
            rows,
        ),
    )


def revisit_mediation() -> None:
    d = T("07", "revisit_pathway_models.csv")
    lab = {
        "base_site": "Base (site fixed effects)",
        "base_plus_source": "+ sound-source ratings",
        "base_plus_iso": "+ ISO coordinates",
        "base_plus_integrated": "+ integrated appraisals",
        "base_plus_all": "+ all appraisal blocks",
    }
    rows = []
    for _, r in d.iterrows():
        dr2 = "---" if int(r["model_order"]) == 1 else f"{r['delta_r2_vs_base']:.3f}"
        rows.append(
            [
                str(int(r["model_order"])),
                lab[r["model"]],
                num(r["low_wellbeing_coef_sd"]),
                ci(r["low_wellbeing_ci_low"], r["low_wellbeing_ci_high"]),
                pval(r["low_wellbeing_p"]),
                dr2,
                f"{r['relative_attenuation_pct']:.1f}",
            ]
        )
    write(
        "Table_S17.tex",
        tabular(
            "@{} c l r l r r r @{}",
            [
                "Stage",
                "Covariates added",
                "Effect (SD)",
                "95\\% CI",
                "$p$",
                "$\\Delta R^2$",
                "Atten. (\\%)",
            ],
            rows,
        ),
    )


def pca_components() -> None:
    load = T("08", "pca_loadings.csv")
    var = T("08", "pca_explained_variance.csv").set_index("component")
    mod = T("08", "pca_component_models.csv")
    pcs = [f"PC{i}" for i in range(1, 6)]
    rows = [[r["label"]] + [num(r[pc]) for pc in pcs] for _, r in load.iterrows()]
    rows.append(
        ["\\midrule Variance explained (\\%)"]
        + [f"{100 * var.loc[pc, 'explained_variance_ratio']:.1f}" for pc in pcs]
    )
    rows.append(
        ["Cumulative (\\%)"]
        + [f"{100 * var.loc[pc, 'cumulative_explained_variance']:.1f}" for pc in pcs]
    )
    b = mod[mod.model == "binary_site_adjusted"].set_index("component")
    c = mod[mod.model == "continuous_site_adjusted"].set_index("component")
    rows.append(
        ["\\midrule LW $-$ HW difference (SD)"] + [num(b.loc[pc, "estimate"]) for pc in pcs]
    )
    rows.append(["\\quad 95\\% CI"] + [ci(b.loc[pc, "ci_low"], b.loc[pc, "ci_high"]) for pc in pcs])
    rows.append(["\\quad $q$"] + [pval(b.loc[pc, "q"]) for pc in pcs])
    rows.append(["WHO-5 gradient (SD per SD)"] + [num(c.loc[pc, "estimate"]) for pc in pcs])
    rows.append(["\\quad 95\\% CI"] + [ci(c.loc[pc, "ci_low"], c.loc[pc, "ci_high"]) for pc in pcs])
    rows.append(["\\quad $q$"] + [pval(c.loc[pc, "q"]) for pc in pcs])
    write("Table_S19.tex", tabular("@{} l r r r r r @{}", ["Item"] + pcs, rows))


def response_style() -> None:
    idx = T("11", "rating_indices.csv")
    dec = T("11", "acquiescence_decomposition.csv")
    lab = {
        "paq_positive": "Positive pleasantness items (pleasant, calm, vibrant), mean",
        "paq_negative": "Negative pleasantness items (annoying, chaotic, monotonous), mean",
        "paq_neutral": "Eventfulness items (eventful, uneventful), mean",
        "paq_content": "Positive minus negative mean",
        "paq_acquiescence": "Mean agreement across the eight items",
        "paq_extremity": "Response extremity: within-person SD across the eight items",
        "paq_endpoint": "Endpoint use: share of the eight items answered at 1 or 5",
    }
    rows = [
        ["\\multicolumn{5}{@{}l}{\\textit{Rating indices regressed on WHO-5 (site fixed effects)}}"]
    ]
    for _, r in idx.iterrows():
        rows.append(
            [
                lab[r["index"]],
                intn(r["n"]),
                num(r["estimate"]),
                ci(r["ci_low"], r["ci_high"]),
                pval(r["q"]),
            ]
        )
    rows.append(
        [
            "\\midrule \\multicolumn{5}{@{}l}{\\textit{WHO-5 slope on the integrated evaluations before and after adjusting for mean agreement}}"
        ]
    )
    rows.append(["Outcome", "$N$", "Base slope", "Adjusted slope", "Change (\\%)"])
    for _, r in dec.iterrows():
        rows.append(
            [
                r["label"],
                intn(r["n"]),
                num(r["who5_base"]),
                num(r["who5_acq_adjusted"]),
                pct(r["change_pct"], plus=True),
            ]
        )
    write(
        "Table_S8.tex",
        tabular(
            "@{} p{6.9cm} r r l r @{}",
            ["Index", "$N$", "Estimate (SD per SD)", "95\\% CI", "$q$"],
            rows,
        ),
    )


def mde_sensitivity() -> None:
    d = T("21", "mde_sensitivity.csv")
    design = {
        "Pooled, site fixed effects": "Pooled",
        "China, site fixed effects": "Within China",
        "Europe, site fixed effects": "Within Europe",
        "Europe minus China interaction": "Europe $-$ China interaction",
    }
    rows = []
    for _, r in d.iterrows():
        rows.append(
            [
                LABELS[r["outcome"]],
                design[r["design"]],
                intn(r["n"]),
                intn(r["sites"]),
                num(r["estimate"]),
                f"{r['se_hc3']:.3f}",
                f"{r['se_cluster']:.3f}",
                f"{r['mde80_cluster']:.3f}",
                f"{r['abs_estimate_over_mde_cluster']:.1f}",
            ]
        )
    write(
        "Table_S5.tex",
        tabular(
            "@{} l l r r r r r r r @{}",
            [
                "Outcome",
                "Design",
                "$N$",
                "Sites",
                "Estimate (SD)",
                "SE (HC3)",
                "SE (cluster)",
                "MDE (SD)",
                "$|$Est.$|$/MDE",
            ],
            rows,
        ),
    )


def model_diagnostics() -> None:
    d = T("21", "mixed_model_diagnostics.csv")
    rows = []
    for _, r in d.iterrows():
        exp = "LW $-$ HW" if r["exposure"] == "binary_lw_hw" else "WHO-5 gradient"
        rows.append(
            [
                LABELS[r["outcome"]],
                exp,
                f"{r['icc']:.3f}",
                f"{r['sd_random_intercept']:.3f}",
                f"{r['sd_residual']:.3f}",
                num(r["resid_skew"], 2),
                num(r["resid_excess_kurtosis"], 2),
                f"{r['resid_filliben_r']:.3f}",
                pval(r["bp_p"]),
                f"{r['sd_resid_lw']:.3f}",
                f"{r['sd_resid_hw']:.3f}",
                pval(r["levene_lw_hw_p"]),
                pval(r["re_shapiro_p"]),
            ]
        )
    write(
        "Table_S18.tex",
        tabular(
            "@{} l l r r r r r r r r r r r @{}",
            [
                "Outcome",
                "Exposure",
                "ICC",
                "SD site",
                "SD resid.",
                "Skew",
                "Ex. kurt.",
                "Q--Q $r$",
                "BP $p$",
                "SD LW",
                "SD HW",
                "Levene $p$",
                "Site Shapiro $p$",
            ],
            rows,
        ),
    )


def group_statistics() -> None:
    d = T("02", "outcome_group_contrasts.csv")
    rows = []
    for r in d.itertuples():
        a, b = r.sd_lw**2 / r.n_lw, r.sd_hw**2 / r.n_hw
        df = (a + b) ** 2 / (a * a / (r.n_lw - 1) + b * b / (r.n_hw - 1))
        assert np.isclose((r.mean_lw - r.mean_hw) / np.sqrt(a + b), r.welch_t)
        rows.append(
            [
                LABELS.get(r.outcome, r.label),
                intn(r.n_lw),
                num(r.mean_lw, 2) + " (" + num(r.sd_lw, 2) + ")",
                intn(r.n_hw),
                num(r.mean_hw, 2) + " (" + num(r.sd_hw, 2) + ")",
                num(r.welch_t, 2),
                num(df, 1),
                pval(r.welch_p),
                pval(r.welch_q),
            ]
        )
    write(
        "Table_S20.tex",
        tabular(
            "@{} l r r r r r r r r @{}",
            [
                "Outcome",
                "$n$ LW",
                "LW mean (SD)",
                "$n$ HW",
                "HW mean (SD)",
                "$t$",
                "d.f.",
                "$p$",
                "$q$",
            ],
            rows,
        ),
    )


def main() -> None:
    group_statistics()
    sample_by_site()
    per_site_direction()
    mixed_models()
    region_interaction()
    quantile_gradient()
    typology_reassignment()
    covariate_models()
    ordinal_sensitivity()
    acoustic_adjusted()
    acoustic_subsample()
    congruence()
    pc1_robustness()
    europe_session()
    revisit_mediation()
    pca_components()
    response_style()
    mde_sensitivity()
    model_diagnostics()


if __name__ == "__main__":
    main()
