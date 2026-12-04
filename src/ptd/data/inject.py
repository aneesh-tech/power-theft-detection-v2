"""Synthetic theft injection and benign "occasion" scenarios.

Real SGCC labels only say thief / not thief. To also learn *how* theft happens,
and to prove the system does not flag ordinary occasions, we take honest
customers and modify their daily consumption.

Theft types (adapted for daily data from the false-data-injection attacks of
Jokar et al., IEEE Trans. Smart Grid 2016). Each one lowers what the meter
reports during a theft window that covers only part of the history:

1. ``scale``             reported = alpha * real, alpha in [0.2, 0.8]
2. ``intermittent_zero`` meter bypassed on random blocks of days (reports 0)
3. ``random_scale``      reported = alpha_t * real, alpha_t random each day
4. ``mean_scaled``       reported = alpha_t * mean(real) (profile flattened)
5. ``peak_cap``          reported = min(real, cap), cap at a low percentile
6. ``gradual_decline``   alpha slides from 1 to [0.2, 0.6] (slow tampering)

Benign scenarios (label stays 0) that a naive anomaly detector confuses with
theft:

* ``party``    usage x1.5..3 for 1..3 days (guests, functions)
* ``vacation`` usage x0.05..0.3 for 5..20 days (house empty) - a *drop* that
               is not theft, the hardest benign case
* ``festival`` (optional) everyone x1.1..1.4 on holiday days

Randomness is controlled by a numpy Generator so results are reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

THEFT_TYPES = (
    "scale",
    "intermittent_zero",
    "random_scale",
    "mean_scaled",
    "peak_cap",
    "gradual_decline",
)


@dataclass
class InjectConfig:
    theft_share: float = 0.30          # share of honest customers turned into thieves
    min_window_share: float = 0.25     # theft lasts at least this share of the history
    alpha_low: float = 0.2
    alpha_high: float = 0.8
    party_prob: float = 0.30
    vacation_prob: float = 0.15
    festival_boost: bool = False       # real data already contains festival effects
    seed: int = 7
    types: tuple[str, ...] = field(default=THEFT_TYPES)


# ---------------------------------------------------------------- theft types

def _window(rng: np.random.Generator, n: int, min_share: float) -> tuple[int, int]:
    min_len = max(7, int(n * min_share))
    start = int(rng.integers(0, n - min_len + 1))
    end = int(rng.integers(start + min_len, n + 1))
    return start, end


def apply_theft(x: np.ndarray, kind: str, rng: np.random.Generator, cfg: InjectConfig) -> tuple[np.ndarray, dict]:
    """Return (reported_series, info). ``x`` is a 1-D array of daily kWh."""
    n = len(x)
    s, e = _window(rng, n, cfg.min_window_share)
    seg = x[s:e].astype(float)
    lo, hi = cfg.alpha_low, cfg.alpha_high
    info: dict = {"theft_type": kind, "theft_start": s, "theft_end": e}

    if kind == "scale":
        a = rng.uniform(lo, hi)
        new = seg * a
        info["intensity"] = 1 - a
    elif kind == "intermittent_zero":
        new = seg.copy()
        off = np.zeros(len(seg), bool)
        target = rng.uniform(0.3, 0.7)  # share of days bypassed
        while off.mean() < target:
            b = int(rng.integers(0, len(seg)))
            off[b : b + int(rng.integers(3, 15))] = True
        new[off] = 0.0
        info["intensity"] = float(off.mean())
    elif kind == "random_scale":
        a = rng.uniform(lo, hi, size=len(seg))
        new = seg * a
        info["intensity"] = float(1 - a.mean())
    elif kind == "mean_scaled":
        a = rng.uniform(lo, hi, size=len(seg))
        new = seg.mean() * a
        info["intensity"] = float(1 - a.mean())
    elif kind == "peak_cap":
        q = rng.uniform(10, 40)
        cap = np.percentile(seg, q)
        new = np.minimum(seg, cap)
        info["intensity"] = float(1 - new.sum() / max(seg.sum(), 1e-9))
    elif kind == "gradual_decline":
        end_a = rng.uniform(0.2, 0.6)
        a = np.linspace(1.0, end_a, len(seg))
        new = seg * a
        info["intensity"] = float(1 - a.mean())
    else:
        raise ValueError(kind)

    out = x.astype(float).copy()
    out[s:e] = new
    return out, info


# ---------------------------------------------------------- benign scenarios

def apply_party(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list]:
    out = x.astype(float).copy()
    events = []
    for _ in range(int(rng.integers(1, 5))):
        d = int(rng.integers(1, 4))
        s = int(rng.integers(0, len(x) - d))
        f = rng.uniform(1.5, 3.0)
        base = max(np.median(x), 1.0)
        # guests add load on top of normal use, even on a low-use day
        out[s : s + d] = out[s : s + d] * f + base * (f - 1) * 0.5
        events.append(("party", s, s + d))
    return out, events


def apply_vacation(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list]:
    out = x.astype(float).copy()
    d = int(rng.integers(5, 21))
    s = int(rng.integers(0, len(x) - d))
    out[s : s + d] *= rng.uniform(0.05, 0.3)
    return out, [("vacation", s, s + d)]


def apply_festival(x: np.ndarray, holiday_mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = x.astype(float).copy()
    out[holiday_mask] *= rng.uniform(1.1, 1.4)
    return out


# ------------------------------------------------------------- dataset build

def build_synthetic(
    honest: pd.DataFrame,
    cfg: InjectConfig,
    holiday_mask: np.ndarray | None = None,
    return_true: bool = False,
):
    """Inject theft and benign events into honest customers.

    Returns (series, meta), or (series, meta, true_usage) with return_true.
    ``series`` is what the meter reports; ``true_usage`` is what the house
    really used (benign events included, theft not applied).
    ``meta`` has one row per customer: label, theft_type, theft_start,
    theft_end, intensity, events.
    """
    rng = np.random.default_rng(cfg.seed)
    X = honest.to_numpy(dtype=float)
    out = np.empty_like(X)
    true_out = np.empty_like(X)
    rows = []
    for i in range(len(X)):
        x = X[i]
        events: list = []
        if cfg.festival_boost and holiday_mask is not None:
            x = apply_festival(x, holiday_mask, rng)
        if rng.random() < cfg.party_prob:
            x, ev = apply_party(x, rng)
            events += ev
        if rng.random() < cfg.vacation_prob:
            x, ev = apply_vacation(x, rng)
            events += ev
        true_out[i] = np.clip(x, 0, None)
        info = {"label": 0, "theft_type": "none", "theft_start": -1, "theft_end": -1, "intensity": 0.0}
        if rng.random() < cfg.theft_share and x.sum() > 0:
            kind = cfg.types[int(rng.integers(0, len(cfg.types)))]
            x, tinfo = apply_theft(x, kind, rng, cfg)
            info.update(tinfo, label=1)
        info["events"] = ";".join(f"{k}:{s}-{e}" for k, s, e in events)
        out[i] = np.clip(x, 0, None)
        rows.append(info)
    series = pd.DataFrame(out, index=honest.index, columns=honest.columns)
    meta = pd.DataFrame(rows, index=honest.index)
    if return_true:
        return series, meta, pd.DataFrame(true_out, index=honest.index, columns=honest.columns)
    return series, meta
