"""Simulated distribution area on a real map location.

Builds transformers, feeder segments (line sections) and houses around a
real Bengaluru coordinate, then assigns each house a customer from the
synthetic *test* split, so we know both what the house really used and what
its meter reported.

Positions and topology are SIMULATED. Consumption comes from the SGCC data
(honest customers), and theft / occasions are injected as described in
``ptd.data.inject``.

What each house and segment carries
-----------------------------------
true_kwh      energy the house really used (the honest SGCC series, plus festival effect)
reported_kwh  what its meter reports (the synthetic series: theft lowers it,
              parties and vacations change both true and reported)
feeder_kwh    per segment: sum(true_kwh) + illegal hooks + technical loss

Planted scenarios
-----------------
meter_tamper  house from the synthetic thieves (6 theft types)
hidden_hook   unmetered load tapped on a segment for weeks (meter looks normal)
event_hook    unmetered load for 1-3 days (weddings, functions)
party         house uses more, meter records it (benign)
vacation      house uses much less, meter records it (benign)
festival      everyone uses more on festival days (benign)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.calendar import KA_FESTIVALS, holiday_frame


@dataclass
class AreaConfig:
    name: str = "Marathahalli, Bengaluru (simulated grid)"
    center: tuple[float, float] = (12.9352, 77.6950)  # lat, lon (approximate)
    n_transformers: int = 4
    segments_per_transformer: int = 3
    houses_per_segment: int = 10
    start_date: str = "2025-11-03"  # first day of the 364-day replay
    tamper_share: float = 0.08      # share of houses that tamper with their meter
    n_hidden_hooks: int = 2
    n_event_hooks: int = 3
    tech_loss: tuple[float, float] = (0.03, 0.08)
    seed: int = 11
    festivals: list = field(default_factory=lambda: KA_FESTIVALS)


M_PER_DEG_LAT = 111_320.0


def _offset(lat: float, lon: float, dx_m: float, dy_m: float) -> tuple[float, float]:
    return lat + dy_m / M_PER_DEG_LAT, lon + dx_m / (M_PER_DEG_LAT * math.cos(math.radians(lat)))


def build_layout(cfg: AreaConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return transformers, segments, houses (positions only)."""
    rng = np.random.default_rng(cfg.seed)
    lat0, lon0 = cfg.center
    side = math.ceil(math.sqrt(cfg.n_transformers))
    tfs, segs, houses = [], [], []
    for t in range(cfg.n_transformers):
        gx, gy = t % side, t // side
        tlat, tlon = _offset(lat0, lon0, (gx - (side - 1) / 2) * 420, (gy - (side - 1) / 2) * 420)
        tid = f"TF{t + 1}"
        tfs.append({"transformer_id": tid, "lat": tlat, "lon": tlon})
        for s in range(cfg.segments_per_transformer):
            angle = 2 * math.pi * s / cfg.segments_per_transformer + rng.uniform(-0.2, 0.2)
            sid = f"{tid}-S{s + 1}"
            length = 30 + 17 * cfg.houses_per_segment
            path = [(tlat, tlon)]
            for k in range(1, 6):
                path.append(_offset(tlat, tlon, math.cos(angle) * length * k / 5, math.sin(angle) * length * k / 5))
            segs.append({"segment_id": sid, "transformer_id": tid, "path": path})
            for h in range(cfg.houses_per_segment):
                along = 30 + 17 * h
                side_off = 12 if h % 2 == 0 else -12
                dx = math.cos(angle) * along - math.sin(angle) * side_off
                dy = math.sin(angle) * along + math.cos(angle) * side_off
                hlat, hlon = _offset(tlat, tlon, dx, dy)
                houses.append({"house_id": f"{sid}-H{h + 1:02d}", "segment_id": sid, "transformer_id": tid,
                               "lat": hlat, "lon": hlon})
    return pd.DataFrame(tfs), pd.DataFrame(segs), pd.DataFrame(houses)


def simulate(
    cfg: AreaConfig,
    honest_true: pd.DataFrame,
    synthetic: pd.DataFrame,
    meta: pd.DataFrame,
) -> dict:
    """Build the area and all daily series.

    honest_true: true usage for synthetic test customers (events, no theft)
    synthetic:   reported series for the same customers
    meta:        synthetic meta for the same customers (label, theft_type, events)
    """
    rng = np.random.default_rng(cfg.seed)
    tfs, segs, houses = build_layout(cfg)
    n_days = synthetic.shape[1]
    dates = pd.date_range(cfg.start_date, periods=n_days, freq="D")

    # pick customers: tamperers from synthetic thieves, the rest honest
    n = len(houses)
    n_tamper = max(1, round(n * cfg.tamper_share))
    thieves = meta.index[meta.label == 1].to_numpy()
    honest = meta.index[meta.label == 0].to_numpy()
    chosen = list(rng.choice(thieves, n_tamper, replace=False)) + list(rng.choice(honest, n - n_tamper, replace=False))
    rng.shuffle(chosen)
    houses["customer_id"] = chosen
    houses["scenario"] = ["meter_tamper" if meta.loc[c, "label"] == 1 else "honest" for c in chosen]
    houses["theft_type"] = [meta.loc[c, "theft_type"] for c in chosen]
    houses["events"] = [meta.loc[c, "events"] for c in chosen]

    true_kwh = honest_true.loc[chosen].to_numpy(float, copy=True)
    reported = synthetic.loc[chosen].to_numpy(float, copy=True)

    # festival effect: everyone uses more, meters record it
    fest = holiday_frame(cfg.festivals)
    fest_mask = dates.isin(fest["date"])
    boost = np.ones(n_days)
    boost[fest_mask] = rng.uniform(1.15, 1.35, fest_mask.sum())
    true_kwh *= boost
    reported *= boost

    # feeder (segment head) meter: sum of true usage + hooks + technical loss
    seg_ids = segs.segment_id.tolist()
    seg_index = {s: i for i, s in enumerate(seg_ids)}
    house_seg = houses.segment_id.map(seg_index).to_numpy()
    seg_true = np.zeros((len(seg_ids), n_days))
    np.add.at(seg_true, house_seg, true_kwh)
    hooks = np.zeros_like(seg_true)
    events = []
    hook_segs = rng.choice(len(seg_ids), cfg.n_hidden_hooks + cfg.n_event_hooks, replace=False)
    for k, si in enumerate(hook_segs):
        seg_mean = seg_true[si].mean()
        if k < cfg.n_hidden_hooks:
            d = int(rng.integers(45, 120))
            kind = "hidden_hook"
            load = seg_mean * rng.uniform(0.10, 0.25)
        else:
            d = int(rng.integers(1, 4))
            kind = "event_hook"
            load = seg_mean * rng.uniform(0.3, 0.6)
        s = int(rng.integers(60, n_days - d))
        hooks[si, s : s + d] += load * rng.uniform(0.8, 1.2, d)
        events.append({"segment_id": seg_ids[si], "scenario": kind, "start": s, "end": s + d,
                       "start_date": str(dates[s].date()), "end_date": str(dates[s + d - 1].date()),
                       "kwh_per_day": float(load)})
    loss_rate = rng.uniform(*cfg.tech_loss, size=len(seg_ids))[:, None] * rng.normal(1, 0.08, (len(seg_ids), n_days))
    feeder = (seg_true + hooks) * (1 + np.clip(loss_rate, 0.0, None))

    # also record tamper events with dates for evaluation
    for i, h in houses[houses.scenario == "meter_tamper"].iterrows():
        m = meta.loc[h.customer_id]
        events.append({"segment_id": h.segment_id, "house_id": h.house_id, "scenario": "meter_tamper",
                       "theft_type": m.theft_type, "start": int(m.theft_start), "end": int(m.theft_end),
                       "start_date": str(dates[int(m.theft_start)].date()),
                       "end_date": str(dates[int(m.theft_end) - 1].date())})
    for i, h in houses.iterrows():
        for ev in filter(None, str(h.events).split(";")):
            kind, se = ev.split(":")
            a, b = map(int, se.split("-"))
            events.append({"segment_id": h.segment_id, "house_id": h.house_id, "scenario": kind,
                           "start": a, "end": b, "start_date": str(dates[a].date()), "end_date": str(dates[b - 1].date())})
    for d in np.flatnonzero(fest_mask):
        events.append({"scenario": "festival", "start": int(d), "end": int(d) + 1, "start_date": str(dates[d].date()),
                       "end_date": str(dates[d].date())})

    return {
        "config": cfg,
        "dates": dates,
        "transformers": tfs,
        "segments": segs,
        "houses": houses,
        "true_kwh": pd.DataFrame(true_kwh, index=houses.house_id, columns=dates),
        "reported_kwh": pd.DataFrame(reported, index=houses.house_id, columns=dates),
        "feeder_kwh": pd.DataFrame(feeder, index=seg_ids, columns=dates),
        "events": pd.DataFrame(events),
    }
