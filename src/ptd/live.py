"""Live (causal) house alert rule, shared by the database builder and the
replay engine (which re-applies it after retraining from inspector verdicts)."""
from __future__ import annotations

import pandas as pd

ML_HIGH, ML_WEEKS, LEAK_WEEKS = 0.75, 4, 2
CLEARED_WEEKS, CLEARED_JUMP = 13, 0.10  # a house checked and found OK stays quiet unless its score jumps


def alert_rule(scores: pd.DataFrame, state: pd.DataFrame, hseg: pd.Series, amber: float) -> pd.Series:
    """Causal house alert rule (each week uses only past weeks):

    A) the live model is very sure (probability >= 0.75) for 4 weekly scores in a row, or
    B) the house's line has a sustained leak in the last 2 weeks, the house is one of the
       2 most suspicious on that line, and it is at least Medium risk, for 2 weeks in a row.

    Tuned on the simulation: 24 alerts in a year for 120 houses, 7 of the 10 tamperers.
    """
    days = list(state.columns)
    sc = scores.copy()
    sc["di"] = sc.day.map(days.index)
    sc["seg"] = sc.house_id.map(hseg)
    sc["leak"] = [(state.loc[g].iloc[max(0, d - 13): d + 1] == 2).any() for g, d in zip(sc.seg, sc.di)]
    sc["rank"] = sc.groupby(["day", "seg"]).ml_prob.rank(ascending=False)
    a_cond = sc.ml_prob >= ML_HIGH
    b_cond = sc.leak & (sc["rank"] <= 2) & (sc.ml_prob >= amber)
    out = pd.Series(False, index=sc.index)
    for _, g in sc.sort_values("di").groupby("house_id"):
        ra = rb = 0
        for i in g.index:
            ra = ra + 1 if a_cond[i] else 0
            rb = rb + 1 if b_cond[i] else 0
            out[i] = ra >= ML_WEEKS or rb >= LEAK_WEEKS
    return out
