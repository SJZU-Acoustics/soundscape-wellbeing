"""Express the interaction model's coefficients and limits in pooled individual SDs."""

from pathlib import Path
import pandas as pd


def standardised_contrasts():
    exp = Path(__file__).resolve().parents[1] / "work"
    core = pd.read_csv(exp / "01/outcome/clean_data/clean_core_who_complete.csv", low_memory=False)
    d = pd.read_csv(exp / "03/outcome/tables/interaction_model_effects.csv")
    variables = core[d.outcome.unique()]
    assert d.outcome.map(variables.count()).eq(d.n).all()
    scales = d.outcome.map(variables.std(ddof=0))
    assert scales.gt(0).all()
    for column in ("estimate", "ci_low", "ci_high"):
        d[column] /= scales
    return d
