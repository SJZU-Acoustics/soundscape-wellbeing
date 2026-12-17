"""Rating differences and ranks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent

ANALYSIS_DIR = SCRIPT_DIR.parent / "work" / "22"

PROJECT_DIR = ANALYSIS_DIR.parents[1]

EXP = PROJECT_DIR / "work"

INPUT_PATH = EXP / "01" / "outcome" / "clean_data" / "clean_core_who_complete.csv"

TABLES = ANALYSIS_DIR / "outcome" / "tables"

OUTCOME = "overall_soundscape"


def centred(x: pd.Series, by: pd.Series) -> pd.Series:
    return x - x.groupby(by).transform("mean")


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(INPUT_PATH, low_memory=False)
    assert len(d) == 3950 and d.site_key.nunique() == 30
    assert d[OUTCOME].notna().all() and set(d[OUTCOME].unique()) <= {1.0, 2.0, 3.0, 4.0, 5.0}
    low = d.who5_low_flag.astype(float)
    assert int(low.sum()) == 925 and ((d.who5_total < 13) == (low == 1)).all()
    rows = []
    for sample, part in [
        ("All", d),
        ("China", d[d.region_world == "China"]),
        ("Europe", d[d.region_world == "Europe"]),
    ]:
        for group, g in part.groupby("who5_group"):
            y = g[OUTCOME]
            rows.append(
                {
                    "sample": sample,
                    "who5_group": group,
                    "n": len(y),
                    "n_good_or_very_good": int((y >= 4).sum()),
                    "pct_good_or_very_good": 100 * (y >= 4).mean(),
                    "n_bad_or_very_bad": int((y <= 2).sum()),
                    "pct_bad_or_very_bad": 100 * (y <= 2).mean(),
                    "mean": y.mean(),
                }
            )
    shares = pd.DataFrame(rows)
    shares.to_csv(TABLES / "rating_shares_by_group.csv", index=False)
    y = d[OUTCOME]
    sd_ind = y.std(ddof=0)
    z = (y - y.mean()) / sd_ind
    yc, lc = centred(y, d.site_key), centred(low, d.site_key)
    gap_raw = float((yc * lc).sum() / (lc**2).sum())
    gap_z = gap_raw / sd_ind
    site_raw = y.groupby(d.site_key).mean()
    site_z = z.groupby(d.site_key).mean()
    q1, med, q3 = np.percentile(site_raw, [25, 50, 75])
    spread = pd.DataFrame(
        [
            {
                "outcome": OUTCOME,
                "n": len(d),
                "n_sites": site_raw.size,
                "individual_sd_points": sd_ind,
                "within_site_gap_points": gap_raw,
                "within_site_gap_sd": gap_z,
                "sd_site_means_points": site_raw.std(ddof=1),
                "sd_site_means_sd": site_z.std(ddof=1),
                "gap_share_of_between_site_sd_pct": 100 * abs(gap_z) / site_z.std(ddof=1),
                "site_mean_q1": q1,
                "site_mean_median": med,
                "site_mean_q3": q3,
                "median_minus_q1_points": med - q1,
                "iqr_points": q3 - q1,
                "gap_share_of_iqr_pct": 100 * abs(gap_raw) / (q3 - q1),
                "gap_over_median_minus_q1": abs(gap_raw) / (med - q1),
            }
        ]
    )
    spread.to_csv(TABLES / "gap_against_site_spread.csv", index=False)
    total_ss = float(((y - y.mean()) ** 2).sum())
    within_ss = float((yc**2).sum())
    variance = pd.DataFrame(
        [
            {
                "outcome": OUTCOME,
                "total_ss": total_ss,
                "within_site_ss": within_ss,
                "within_site_share_pct": 100 * within_ss / total_ss,
                "between_site_share_pct": 100 * (1 - within_ss / total_ss),
            }
        ]
    )
    variance.to_csv(TABLES / "within_site_variance_share.csv", index=False)
    by_site = (
        d.groupby(["region_world", "site_key", "site_label"])
        .agg(n=("who5_low_flag", "size"), n_lw=("who5_low_flag", "sum"))
        .reset_index()
    )
    by_site["lw_pct"] = 100 * by_site.n_lw / by_site.n
    by_site = by_site.sort_values("lw_pct").reset_index(drop=True)
    by_site.to_csv(TABLES / "lw_share_by_site.csv", index=False)
    lw_q1, lw_med, lw_q3 = np.percentile(by_site.lw_pct, [25, 50, 75])
    who_z = (d["who5_percent"] - d["who5_percent"].mean()) / d["who5_percent"].std(ddof=0)
    y_z = (d[OUTCOME] - d[OUTCOME].mean()) / d[OUTCOME].std(ddof=0)
    yc = y_z - y_z.groupby(d["site_key"]).transform("mean")
    wc = who_z - who_z.groupby(d["site_key"]).transform("mean")
    china = d["region_world"].eq("China")
    b_all = float((yc * wc).sum() / (wc**2).sum())
    b_cn = float((yc[china] * wc[china]).sum() / (wc[china] ** 2).sum())
    b_eu = float((yc[~china] * wc[~china]).sum() / (wc[~china] ** 2).sum())
    observed = y_z.groupby(d["site_key"]).mean()
    adj_common = (y_z - b_all * who_z).groupby(d["site_key"]).mean()
    adj_region = (y_z - np.where(china, b_cn, b_eu) * who_z).groupby(d["site_key"]).mean()
    shift_common = (observed.rank() - adj_common.rank()).abs()
    shift_region = (observed.rank() - adj_region.rank()).abs()
    ordered = observed.sort_values()
    nearest = pd.concat([ordered.diff().abs(), ordered.diff(-1).abs()], axis=1).min(axis=1)
    movers = shift_common >= 2
    ranking = pd.DataFrame(
        [
            {
                "slope_common": b_all,
                "slope_china": b_cn,
                "slope_europe": b_eu,
                "n_shift_ge2_common": int(movers.sum()),
                "n_shift_ge2_regional": int((shift_region >= 2).sum()),
                "max_shift_common": int(shift_common.max()),
                "max_shift_regional": int(shift_region.max()),
                "mean_abs_change_common": float((observed - adj_common).abs().mean()),
                "mean_abs_change_regional": float((observed - adj_region).abs().mean()),
                "n_sites_rankings_differ_ge2": int(
                    ((adj_common.rank() - adj_region.rank()).abs() >= 2).sum()
                ),
                "median_nearest_gap_movers_sd": float(nearest[movers].median()),
                "median_nearest_gap_others_sd": float(nearest[~movers].median()),
            }
        ]
    )
    ranking.to_csv(TABLES / "ranking_checks.csv", index=False)


if __name__ == "__main__":
    main()
