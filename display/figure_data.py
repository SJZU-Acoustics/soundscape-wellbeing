"""Assemble the input tables used in the figure scripts."""

from pathlib import Path
import shutil, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "work"
DATA = ROOT / "work/display"
T = lambda a, f: EXP / a / "outcome" / "tables" / f

COPY = {
    "fig1_core_contrasts.csv": T("02", "outcome_group_contrasts.csv"),
    "fig1_pca_contrast.csv": T("08", "pca_component_models.csv"),
    "fig2_site_contrasts.csv": T("04", "site_level_contrasts.csv"),
    "fig2_who5_quintiles.csv": T("06", "who5_quintile_descriptives.csv"),
    "fig3_acquiescence.csv": T("11", "acquiescence_decomposition.csv"),
    "fig3_item_profile.csv": T("11", "item_profile.csv"),
    "fig3_pca_loadings.csv": T("08", "pca_loadings.csv"),
    "fig3_pca_variance.csv": T("08", "pca_explained_variance.csv"),
    "si11_model_residuals.csv": T("21", "mixed_model_residuals.csv"),
    "fig4_sound_sources.csv": T("10", "typology_environmental_validation.csv"),
    "fig4_space_interaction.csv": T("10", "space_type_interaction_binary.csv"),
    "fig4_space_main.csv": T("10", "space_type_main_effect.csv"),
    "fig4_space_means.csv": T("10", "descriptive_means_by_type.csv"),
    "fig5_bootstrap_cis.csv": T("18", "site_bootstrap_cis.csv"),
    "fig5_bootstrap_summary.csv": T("18", "bootstrap_summary.csv"),
    "fig5_site_monitoring.csv": T("16", "site_monitoring_synthesis.csv"),
    "si10_appraisal_pathway.csv": T("13", "appraisal_pathway.csv"),
    "si10_engagement_effects.csv": T("13", "engagement_effects.csv"),
    "si12_acoustic_corr.csv": T("05", "acoustic_perception_correlations.csv"),
    "si2_leave_one_summary.csv": T("09", "leave_one_site_summary.csv"),
    "si5_acoustic_adjusted.csv": T("05", "acoustic_adjusted_wellbeing_effects.csv"),
    "si5_acoustic_missingness.csv": T("05", "acoustic_missingness_by_site.csv"),
    "si6_language_congruence.csv": T("14", "language_congruence.csv"),
    "si6_region_congruence.csv": T("14", "region_congruence.csv"),
    "si6_structure_loadings.csv": T("14", "soundscape_structure_loadings.csv"),
    "si7_quantile_gradient.csv": T("15", "quantile_gradient.csv"),
    "si8_europe_session.csv": T("16", "europe_session_time_sensitivity.csv"),
    "si9_revisit_models.csv": T("07", "revisit_pathway_models.csv"),
}


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, src in COPY.items():
        if not src.exists():
            raise SystemExit(f"missing source {src}")
        shutil.copyfile(src, DATA / name)
    core = pd.read_csv(EXP / "01/outcome/clean_data/clean_core_who_complete.csv", low_memory=False)
    from region_units import standardised_contrasts

    standardised_contrasts().to_csv(DATA / "fig2_region_effects.csv", index=False)
    core[["overall_soundscape", "isop", "who5_percent"]].agg(
        ["mean", lambda v: v.std(ddof=0)]
    ).set_axis(["mean", "sd"]).T.rename_axis("outcome").to_csv(DATA / "fig2_scales.csv")
    # fig1_pca_scores: trimmed copy
    sc = pd.read_csv(T("08", "pca_scores.csv"))
    sc[["region_world", "site_key", "site_label", "who5_group", "PC1_score", "z_PC1_score"]].to_csv(
        DATA / "fig1_pca_scores.csv", index=False
    )
    # fig1_who5_distribution: one row per respondent with a WHO-5 group
    core[["region_world", "who5_group", "who5_total", "who5_percent"]].dropna(
        subset=["who5_group"]
    ).to_csv(DATA / "fig1_who5_distribution.csv", index=False)
    # fig4_sound_sources_ci: site-level mean per source and space type, CI from the site SD
    typ = pd.read_csv(ROOT / "analysis/site_typology.csv")
    typ = typ[["site_key", "space_type"]]
    d = core.merge(typ, on="site_key", how="inner")
    rows = []
    for col, label in [
        ("natural_sounds", "Natural sounds"),
        ("traffic_noise", "Traffic noise"),
        ("human_sounds", "Human sounds"),
        ("other_noise", "Other noise"),
    ]:
        site_means = d.groupby(["site_key", "space_type"])[col].mean().reset_index()
        for st, g in site_means.groupby("space_type"):
            m, sd, n = g[col].mean(), g[col].std(ddof=1), len(g)
            se = sd / np.sqrt(n)
            rows.append(
                {
                    "descriptor": col,
                    "label": label,
                    "space_type": st,
                    "n_sites": n,
                    "site_mean": round(m, 4),
                    "site_sd": round(sd, 4),
                    "site_se": round(se, 4),
                    "ci_lo": round(m - 1.96 * se, 4),
                    "ci_hi": round(m + 1.96 * se, 4),
                }
            )
    pd.DataFrame(rows).to_csv(DATA / "fig4_sound_sources_ci.csv", index=False)
    print(f"refreshed {len(COPY)} copies + 5 derived files into {DATA}")


if __name__ == "__main__":
    main()
