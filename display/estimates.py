"""Collect the numerical results cited in the text and check shared estimates."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"


def table(step, name):
    return pd.read_csv(WORK / step / "outcome/tables" / (name + ".csv"))


def main():
    survey = pd.read_csv(
        WORK / "01/outcome/clean_data/clean_core_who_complete.csv", low_memory=False
    )
    sites = survey.groupby("site_key").who5_percent.mean()
    distances = np.array([abs(a - b) for a, b in combinations(sites, 2)]) / survey.who5_percent.std(
        ddof=0
    )
    sample = table("19", "subsample_balance").iloc[1]
    adjustment = table("05", "acoustic_adjusted_wellbeing_effects")
    gap = table("22", "gap_against_site_spread").iloc[0]
    rank = table("22", "ranking_checks").iloc[0]
    bootstrap = table("18", "bootstrap_summary").set_index("outcome")
    ris = table("09", "mixed_effects_models").query("random_spec == 'random_intercept_site'")
    ordinal = table("17", "ordinal_vs_linear_comparison")
    pairs = ordinal.merge(
        ris.rename(columns={"outcome": "outcome_col"}),
        on=["outcome_col", "exposure"],
        validate="one_to_one",
    )
    if len(pairs) != 12:
        raise ValueError("Incomplete ordinal model comparisons.")
    np.testing.assert_allclose(
        pairs[["linear_estimate_sd", "linear_q"]], pairs[["estimate", "q"]], atol=0, rtol=1e-10
    )
    np.testing.assert_allclose(
        adjustment.base_low_wellbeing_coef_sd.abs()
        - adjustment.adjusted_low_wellbeing_coef_sd.abs(),
        adjustment.absolute_attenuation_sd,
        atol=1e-12,
    )
    if rank.n_shift_ge2_common != bootstrap.loc["overall_soundscape", "n_shift_ge2_observed"]:
        raise ValueError("Observed rankings differ across the two calculations.")
    results = {
        "Survey responses": len(survey),
        "Survey sites": len(sites),
        "Lower wellbeing group": int(survey.who5_total.lt(13).sum()),
        "Complete acoustic sample": int(sample.n_total),
        "Sites in acoustic sample": int(sample.n_sites),
        "Maximum absolute change after adjustment (SD)": adjustment.absolute_attenuation_sd.abs().max(),
        "Overall rating difference within sites (SD)": gap.within_site_gap_sd,
        "Overall rating difference within sites (points)": gap.within_site_gap_points,
        "Difference as percentage of SD of site means": gap.gap_share_of_between_site_sd_pct,
        "Median distance between site WHO-5 means (SD)": np.median(distances),
        "Pairs at least one SD apart": int((distances >= 1).sum()),
        "Maximum distance between site WHO-5 means (SD)": distances.max(),
        "Sites moving at least two ranks (regional slopes)": int(rank.n_shift_ge2_regional),
    }
    for _, row in table("22", "rating_shares_by_group").iterrows():
        results[f"Favourable ratings (%) in {row['sample']}, {row.who5_group}"] = (
            row.pct_good_or_very_good
        )
    for outcome, row in bootstrap.iterrows():
        for key in [
            "beta_observed",
            "beta_ci_lo",
            "beta_ci_hi",
            "n_shift_ge2_observed",
            "n_shift_ge2_ci_lo",
            "n_shift_ge2_ci_hi",
        ]:
            results[f"{outcome} {key}"] = row[key]
    for _, row in table("21", "pc1_reliability").iterrows():
        for key in ["cronbach_alpha", "mcdonald_omega", "mean_inter_item_r"]:
            results[f"{row.item_set} {key}"] = row[key]
    pd.DataFrame(results.items(), columns=["measure", "value"]).to_csv(
        ROOT / "output/estimates.csv", index=False
    )


if __name__ == "__main__":
    main()
