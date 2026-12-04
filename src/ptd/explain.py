"""Turn model scores into reasons an inspector can read.

TreeSHAP gives, for one customer, how much each feature pushed the theft
score up or down. We take the top features that pushed it *up* and write a
sentence for each, comparing the customer's value with a typical honest
customer (the median over honest training customers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from .features import FEATURE_TEXT


def _pct(v: float) -> str:
    return f"{v * 100:.0f}%"


# feature -> function(value, typical, row) -> sentence
TEMPLATES = {
    "max_sustained_drop": lambda v, t, r: (
        f"Use fell by {_pct(v)} and stayed low for about {r['drop_duration_share'] * 12:.0f} months "
        f"(a typical honest home changes by {_pct(t)})."
    ),
    "drop_duration_share": lambda v, t, r: f"The low-use period lasted about {v * 12:.0f} months of the year.",
    "zero_share": lambda v, t, r: f"The meter read zero on {_pct(v)} of days (typical: {_pct(t)}).",
    "longest_zero_run": lambda v, t, r: f"The meter read zero for {v:.0f} days in a row.",
    "zero_runs": lambda v, t, r: f"There were {v:.0f} separate periods of zero readings, which looks like an on/off bypass.",
    "trend_slope": lambda v, t, r: (
        f"Use has a strong downward trend over the period (typical homes: {'down' if t < 0 else 'up'} {_pct(min(abs(t), 1))})."
        if v < 0 else f"Use has an unusual upward trend over the period (typical: {_pct(min(abs(t), 1))})."
    ),
    "last_q_vs_first_q": lambda v, t, r: f"The last 3 months were at {_pct(v)} of the first 3 months (typical: {_pct(t)}).",
    "min_month_vs_median": lambda v, t, r: f"The lowest month was only {_pct(v)} of a normal month (typical: {_pct(t)}).",
    "flat_share": lambda v, t, r: f"Readings were stuck at nearly the same value on {_pct(v)} of days (typical: {_pct(t)}).",
    "top_clip_share": lambda v, t, r: f"Use hit the same ceiling on {_pct(v)} of days, as if capped.",
    "diff_noise": lambda v, t, r: f"Day-to-day readings jump around more than normal ({v:.2f} vs typical {t:.2f}).",
    "acf1": lambda v, t, r: f"Each day is less like the day before than in normal homes ({v:.2f} vs {t:.2f}).",
    "acf7": lambda v, t, r: f"The usual weekly rhythm is weak ({v:.2f} vs typical {t:.2f}).",
    "peer_corr": lambda v, t, r: f"Use does not follow the neighbourhood pattern (match {v:.2f} vs typical {t:.2f}).",
    "peer_ratio_drop": lambda v, t, r: (
        f"Compared with neighbours, use dropped by {_pct(v)} by the end of the year."
        if v >= 0 else f"Compared with neighbours, use swung up by {_pct(-v)} by the end of the year, an unusual pattern."
    ),
    "peer_ratio_min": lambda v, t, r: f"At its lowest, use was {_pct(v)} of the neighbourhood level for this home.",
    "cv": lambda v, t, r: f"Daily use is {'more' if v > t else 'less'} variable than normal ({v:.2f} vs {t:.2f}).",
    "mean": lambda v, t, r: (
        f"Large consumer: {v:.0f} units/day vs typical {t:.1f}. Large connections have a higher theft rate in the data."
        if v > t else f"Low average use ({v:.1f} units/day vs typical {t:.1f})."
    ),
}


def sentence(feature: str, value: float, typical: float, row: pd.Series) -> str:
    fn = TEMPLATES.get(feature)
    if fn is not None:
        return fn(value, typical, row)
    return f"{FEATURE_TEXT.get(feature, feature).capitalize()}: {value:.2f} (typical {typical:.2f})."


class Explainer:
    def __init__(self, model, feature_cols: list[str], honest_features: pd.DataFrame):
        self.model = model
        self.cols = feature_cols
        self.typical = honest_features[feature_cols].median()
        self.explainer = shap.TreeExplainer(model)

    def shap_values(self, F: pd.DataFrame) -> pd.DataFrame:
        sv = self.explainer.shap_values(F[self.cols])
        return pd.DataFrame(sv, index=F.index, columns=self.cols)

    def reasons(self, F: pd.DataFrame, top: int = 3) -> list[list[dict]]:
        sv = self.shap_values(F)
        out = []
        for idx in F.index:
            row = F.loc[idx]
            contrib = sv.loc[idx].sort_values(ascending=False)
            items = []
            for feat, val in contrib.head(top).items():
                if val <= 0:
                    break
                items.append({
                    "feature": feat,
                    "shap": float(val),
                    "value": float(row[feat]),
                    "typical": float(self.typical[feat]),
                    "text": sentence(feat, float(row[feat]), float(self.typical[feat]), row),
                })
            out.append(items)
        return out


def risk_level(prob: float, amber: float, red: float) -> str:
    return "High" if prob >= red else "Medium" if prob >= amber else "Low"


def top_k_share(sv: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| per feature (global importance)."""
    return sv.abs().mean().sort_values(ascending=False)


__all__ = ["Explainer", "sentence", "risk_level", "top_k_share"]
