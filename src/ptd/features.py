"""Hand-crafted features for theft detection, one row per customer.

Every feature has a plain-English description in ``FEATURE_TEXT`` so that the
explanation layer (step 3) can turn SHAP values into sentences.

Features are designed around how theft *lowers* reported energy (sustained
drops, flattened profiles, zero blocks, noisy scaling) rather than around any
unusual value, so that parties (spikes) are not suspicious. Peer features
compare each customer with the population curve, which cancels shared effects
such as festivals and weather.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_TEXT = {
    "mean": "average daily use",
    "cv": "how much daily use varies",
    "zero_share": "share of days reading zero",
    "longest_zero_run": "longest run of zero-reading days",
    "zero_runs": "number of separate zero-reading periods",
    "max_sustained_drop": "biggest lasting drop in use (4+ weeks) vs before",
    "drop_duration_share": "how long use stayed low after the drop",
    "trend_slope": "overall up/down trend across the year",
    "last_q_vs_first_q": "last 3 months vs first 3 months",
    "min_month_vs_median": "lowest month vs a normal month",
    "flat_share": "share of days stuck at the same level (flattened readings)",
    "top_clip_share": "share of days sitting exactly at the customer's ceiling",
    "diff_noise": "day-to-day jumpiness",
    "acf1": "similarity of each day to the day before",
    "acf7": "weekly rhythm (similarity to the same weekday last week)",
    "weekend_ratio": "weekend vs weekday use",
    "peer_corr": "how closely use follows the neighbourhood pattern",
    "peer_ratio_drop": "drop in use relative to neighbours",
    "peer_ratio_min": "lowest 4-week use relative to neighbours",
    "holiday_ratio": "festival-day use vs normal days",
    "spike_share": "share of days far above normal (parties, guests)",
    "missing_share": "share of days with no meter data",
}


def _rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    c = np.cumsum(np.insert(x, 0, 0.0, axis=1), axis=1)
    return (c[:, w:] - c[:, :-w]) / w


def _zero_runs(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, t = z.shape
    padded = np.zeros((n, t + 2), np.int8)
    padded[:, 1:-1] = z
    d = np.diff(padded, axis=1)
    longest = np.zeros(n)
    count = np.zeros(n)
    for i in np.flatnonzero(z.any(axis=1)):
        s = np.flatnonzero(d[i] == 1)
        e = np.flatnonzero(d[i] == -1)
        longest[i] = (e - s).max()
        count[i] = len(s)
    return longest, count


def _acf(x: np.ndarray, lag: int) -> np.ndarray:
    a = x[:, :-lag] - x[:, :-lag].mean(1, keepdims=True)
    b = x[:, lag:] - x[:, lag:].mean(1, keepdims=True)
    den = np.sqrt((a**2).sum(1) * (b**2).sum(1))
    return np.where(den > 0, (a * b).sum(1) / np.maximum(den, 1e-9), 0.0)


def _sustained_drop(x: np.ndarray, min_seg: int = 28) -> tuple[np.ndarray, np.ndarray]:
    """Largest relative drop between the mean before and after any split point,
    with at least ``min_seg`` days on each side, plus the share of days after
    the best split."""
    n, t = x.shape
    c = np.cumsum(x, axis=1)
    total = c[:, -1:]
    k = np.arange(min_seg, t - min_seg)
    before = c[:, k - 1] / k
    after = (total - c[:, k - 1]) / (t - k)
    rel = (before - after) / np.maximum(before, 1e-6)
    best = rel.argmax(1)
    return rel.max(1), (t - k[best]) / t


def extract_features(
    X: np.ndarray,
    dates: pd.DatetimeIndex,
    population_curve: np.ndarray,
    holiday_mask: np.ndarray,
    missing_share: np.ndarray | None = None,
) -> pd.DataFrame:
    """X: customers x days (kWh). population_curve: per-day median of the
    *training* customers (normalised to mean 1)."""
    X = np.asarray(X, float)
    n, t = X.shape
    mean = X.mean(1)
    safe_mean = np.maximum(mean, 1e-6)
    std = X.std(1)
    med = np.median(X, axis=1)
    z = X <= 1e-9

    f: dict[str, np.ndarray] = {}
    f["mean"] = mean
    f["cv"] = std / safe_mean
    f["zero_share"] = z.mean(1)
    f["longest_zero_run"], f["zero_runs"] = _zero_runs(z)
    f["max_sustained_drop"], f["drop_duration_share"] = _sustained_drop(X)

    tt = np.arange(t) - (t - 1) / 2
    f["trend_slope"] = (X * tt).sum(1) / (tt**2).sum() / safe_mean * t
    q = t // 4
    f["last_q_vs_first_q"] = X[:, -q:].mean(1) / np.maximum(X[:, :q].mean(1), 1e-6)
    m4 = _rolling_mean(X, 28)[:, ::28]
    f["min_month_vs_median"] = m4.min(1) / np.maximum(np.median(m4, axis=1), 1e-6)

    dev = np.abs(X - med[:, None]) / np.maximum(med[:, None], 1e-6)
    f["flat_share"] = ((dev < 0.02) & ~z).mean(1)
    top = np.percentile(X, 95, axis=1)
    f["top_clip_share"] = (np.abs(X - top[:, None]) <= 1e-6 * np.maximum(top[:, None], 1)).mean(1)
    f["diff_noise"] = np.abs(np.diff(X, axis=1)).mean(1) / safe_mean
    f["acf1"] = _acf(X, 1)
    f["acf7"] = _acf(X, 7)

    dow = dates.dayofweek.to_numpy()
    wk = X[:, dow >= 5].mean(1)
    wd = X[:, dow < 5].mean(1)
    f["weekend_ratio"] = wk / np.maximum(wd, 1e-6)

    pop = np.maximum(population_curve / population_curve.mean(), 0.05)
    pc = pop - pop.mean()
    xc = X - X.mean(1, keepdims=True)
    den = np.sqrt((xc**2).sum(1) * (pc**2).sum())
    f["peer_corr"] = np.where(den > 0, (xc * pc).sum(1) / np.maximum(den, 1e-9), 0.0)
    ratio = X / safe_mean[:, None] / pop[None, :]
    r4 = _rolling_mean(ratio, 28)
    f["peer_ratio_drop"] = 1 - r4[:, -1] / np.maximum(r4[:, : r4.shape[1] // 2].mean(1), 1e-6)
    f["peer_ratio_min"] = r4.min(1)

    if holiday_mask.any() and (~holiday_mask).any():
        f["holiday_ratio"] = X[:, holiday_mask].mean(1) / np.maximum(X[:, ~holiday_mask].mean(1), 1e-6)
    else:
        f["holiday_ratio"] = np.ones(n)
    f["spike_share"] = (X > med[:, None] * 2.5 + 1e-6).mean(1)
    if missing_share is not None:
        f["missing_share"] = np.asarray(missing_share, float)
    return pd.DataFrame(f)
