"""Energy balance check per feeder segment, and fusion with the ML score.

For each segment and day:
    loss = feeder_kwh - sum(reported house kWh)
    loss_ratio = loss / feeder_kwh

Normal technical loss is a few percent and fairly stable. Theft (meter
tampering or an illegal hook) adds unexplained loss. A party or festival does
not, because the extra energy is metered.

Detection rule
--------------
* baseline = median loss_ratio over the last 28 *normal* days
  (so the segment's own normal loss is learnt, not assumed, and a long
  leak never becomes the new normal)
* spread = rolling median absolute deviation (MAD), floored at 0.5 percentage points
* a day is "high" if loss_ratio > baseline + k * spread (k = 4)
* SUSTAINED leak: at least 5 of the last 7 days high
* SHORT leak: 1-3 consecutive high days that never become sustained
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BalanceConfig:
    window: int = 28
    k: float = 4.0
    min_spread: float = 0.005
    sustain_days: int = 5
    sustain_window: int = 7
    warmup: int = 28


def segment_loss(feeder: pd.DataFrame, reported: pd.DataFrame, house_segment: pd.Series) -> pd.DataFrame:
    metered = reported.groupby(house_segment.reindex(reported.index).to_numpy()).sum()
    metered = metered.reindex(feeder.index).fillna(0.0)
    return (feeder - metered) / feeder.where(feeder > 0)


def detect(loss_ratio: pd.DataFrame, cfg: BalanceConfig = BalanceConfig()) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Return (high_day flags, state per day, leak events).

    state: 0 normal, 1 short leak day, 2 sustained leak day. The baseline is
    learnt only from past days judged normal, so the same rule can run live
    day by day, and a long leak never becomes the new normal.
    """
    lr = loss_ratio.T  # days x segments
    high = pd.DataFrame(False, index=lr.index, columns=lr.columns)
    base_f = pd.DataFrame(np.nan, index=lr.index, columns=lr.columns)
    for col in lr.columns:
        x = lr[col].to_numpy()
        normal: list[float] = []  # recent loss ratios on days judged normal
        for t, v in enumerate(x):
            if np.isnan(v):
                continue
            if len(normal) >= cfg.warmup // 2:
                ref = np.array(normal[-cfg.window:])
                b = float(np.median(ref))
                spread = max(float(np.median(np.abs(ref - b))), cfg.min_spread) * 1.4826
                base_f.iat[t, lr.columns.get_loc(col)] = b
                if v > b + cfg.k * spread:
                    high.iat[t, lr.columns.get_loc(col)] = True
                    continue  # a leak day never becomes part of "normal"
            normal.append(float(v))
    count = high.rolling(cfg.sustain_window, min_periods=1).sum()
    sustained = count >= cfg.sustain_days
    # extend a sustained flag back over the high days that led into it
    state = pd.DataFrame(0, index=lr.index, columns=lr.columns)
    state[high] = 1
    state[sustained & high] = 2

    events = []
    for col in lr.columns:
        days = np.flatnonzero(high[col].to_numpy())
        st = sustained[col].to_numpy()
        if len(days) == 0:
            continue
        # group high days into runs, allowing gaps of up to 2 normal days
        runs, start, prev = [], days[0], days[0]
        for d in days[1:]:
            if d - prev > 3:
                runs.append((start, prev + 1))
                start = d
            prev = d
        runs.append((start, prev + 1))
        for t, e in runs:
            kind = "sustained_leak" if st[t:e].any() else "short_leak"
            events.append({"segment_id": col, "kind": kind, "start": int(t), "end": int(e),
                           "start_date": str(lr.index[t].date()), "end_date": str(lr.index[e - 1].date()),
                           "mean_loss_ratio": float(lr[col].iloc[t:e].mean()),
                           "baseline": float(base_f[col].iloc[t])})
    return high.T, state.T, events


def fuse(ml_prob: pd.Series, house_segment: pd.Series, leaking: set[str], weight: float = 0.35) -> pd.DataFrame:
    """Combine house ML probability with its segment's leak status.

    Rule-based v1: fused = ml + weight * (1 - ml) if the segment is leaking,
    else ml. Houses in a leaking segment are ranked by ML probability, so the
    inspector knows where to look first. If no house in a leaking segment
    stands out, the likely cause is an unmetered hook on the line.
    """
    seg = house_segment.reindex(ml_prob.index)
    in_leak = seg.isin(leaking)
    fused = ml_prob + weight * (1 - ml_prob) * in_leak
    df = pd.DataFrame({"segment_id": seg, "ml_prob": ml_prob, "segment_leaking": in_leak, "fused": fused})
    df["rank_in_segment"] = df.groupby("segment_id")["ml_prob"].rank(ascending=False, method="first").astype(int)
    return df.sort_values("fused", ascending=False)
