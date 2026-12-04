"""Load and clean the SGCC electricity theft dataset.

The raw file (data.csv) has one row per customer: CONS_NO, FLAG (1 = thief),
then one column per day (2014-01-01 .. 2016-10-31, unsorted, kWh per day).

Cleaning steps
--------------
1. Sort the day columns chronologically.
2. Keep a fixed window of whole weeks (default 52 weeks ending 2016-10-30),
   because many customers have no data in 2014.
3. Drop customers whose missing share in the window is above a threshold.
4. Fill short gaps (up to ``max_gap`` days) by linear interpolation. Fill
   longer gaps with the customer's own median, not 0, so that a data outage
   never looks like a meter reading zero (which is a theft signal). The
   missing mask is kept separately.
5. Cap extreme readings per customer at mean + k * std (k = 3 by default),
   computed on that customer's own observed readings.
6. Split customers (not days) into train / val / test, stratified by FLAG,
   so no customer appears in two splits.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class CleanConfig:
    window_end: str = "2016-10-30"  # a Sunday, so the window is whole weeks
    n_weeks: int = 52
    max_missing: float = 0.30
    max_gap: int = 3
    cap_k: float = 3.0
    val_size: float = 0.15
    test_size: float = 0.15
    seed: int = 42


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset="CONS_NO").set_index("CONS_NO")
    flag = df.pop("FLAG").astype(int)
    df.columns = pd.to_datetime(df.columns, format="%Y/%m/%d")
    df = df.sort_index(axis=1)
    # the raw file skips some calendar days; add them back as missing
    full = pd.date_range(df.columns.min(), df.columns.max(), freq="D")
    df = df.reindex(columns=full)
    return pd.concat([flag.rename("FLAG"), df], axis=1)


def select_window(df: pd.DataFrame, cfg: CleanConfig) -> pd.DataFrame:
    end = pd.Timestamp(cfg.window_end)
    start = end - pd.Timedelta(days=7 * cfg.n_weeks - 1)
    days = df.drop(columns="FLAG")
    days.columns = pd.DatetimeIndex(days.columns)
    days = days.loc[:, start:end]
    assert days.shape[1] == 7 * cfg.n_weeks, days.shape
    return days


def interpolate_short_gaps(x: pd.DataFrame, max_gap: int) -> pd.DataFrame:
    """Linear interpolation only inside gaps of length <= max_gap."""
    filled = x.T.interpolate(method="linear", limit_area="inside", axis=0).T
    gaps = gap_lengths(x.isna().to_numpy())
    long_gap = gaps > max_gap
    return filled.mask(long_gap)


def gap_lengths(isna: np.ndarray) -> np.ndarray:
    """For a 2-D bool array (rows = customers, cols = days), return for every
    missing cell the length of the run of missing values it belongs to (0 for
    observed cells)."""
    n_rows, n_cols = isna.shape
    out = np.zeros(isna.shape, dtype=np.int32)
    padded = np.zeros((n_rows, n_cols + 2), dtype=np.int8)
    padded[:, 1:-1] = isna
    diff = np.diff(padded, axis=1)
    for r in np.flatnonzero(isna.any(axis=1)):
        starts = np.flatnonzero(diff[r] == 1)
        ends = np.flatnonzero(diff[r] == -1)
        for s, e in zip(starts, ends):
            out[r, s:e] = e - s
    return out


def cap_outliers(x: pd.DataFrame, k: float) -> pd.DataFrame:
    mean = x.mean(axis=1, skipna=True)
    std = x.std(axis=1, skipna=True).fillna(0)
    upper = mean + k * std
    return x.clip(upper=upper, axis=0)


def clean(df: pd.DataFrame, cfg: CleanConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, dict]:
    """Return (consumption, missing_mask, labels, stats)."""
    stats: dict = {"customers_raw": len(df), "thieves_raw": int(df.FLAG.sum())}
    x = select_window(df, cfg)
    miss_share = x.isna().mean(axis=1)
    keep = miss_share <= cfg.max_missing
    x = x[keep]
    y = df.loc[keep, "FLAG"]
    stats.update(
        window_start=str(x.columns[0].date()),
        window_end=str(x.columns[-1].date()),
        days=x.shape[1],
        customers_kept=int(keep.sum()),
        thieves_kept=int(y.sum()),
        missing_share_before_fill=float(x.isna().values.mean()),
        missing_share_by_flag={int(k): float(v) for k, v in miss_share[keep].groupby(y).mean().items()},
    )
    mask = x.isna()
    x = interpolate_short_gaps(x, cfg.max_gap)
    stats["missing_share_after_interp"] = float(x.isna().values.mean())
    x = cap_outliers(x, cfg.cap_k)
    x = x.T.fillna(x.median(axis=1, skipna=True)).T.fillna(0.0)
    assert (x.values >= 0).all()
    return x, mask, y, stats


def split_customers(y: pd.Series, cfg: CleanConfig) -> pd.Series:
    ids = y.index.to_numpy()
    train_ids, rest = train_test_split(
        ids, test_size=cfg.val_size + cfg.test_size, stratify=y.values, random_state=cfg.seed
    )
    rel_test = cfg.test_size / (cfg.val_size + cfg.test_size)
    val_ids, test_ids = train_test_split(
        rest, test_size=rel_test, stratify=y.loc[rest].values, random_state=cfg.seed
    )
    split = pd.Series("train", index=y.index, name="split")
    split.loc[val_ids] = "val"
    split.loc[test_ids] = "test"
    return split
