"""Build the synthetic theft-type dataset from honest SGCC customers.

Each split's honest customers are modified only within that split, so the
synthetic train/val/test sets stay customer-disjoint like the real ones.

Usage: python scripts/02_build_synthetic.py
Writes data/processed/synthetic.parquet, synthetic_meta.parquet, synthetic_stats.json
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ptd.data.calendar import calendar_features  # noqa: E402
from ptd.data.inject import InjectConfig, build_synthetic  # noqa: E402


def main() -> None:
    proc = ROOT / "data/processed"
    table = pd.read_parquet(proc / "sgcc_clean.parquet")
    honest = table[table.FLAG == 0]
    days = honest.columns.drop(["FLAG", "split"])
    hol = calendar_features(pd.DatetimeIndex(pd.to_datetime(days)))["is_holiday"].to_numpy().astype(bool)

    series_parts, meta_parts, true_parts = [], [], []
    for i, s in enumerate(["train", "val", "test"]):
        part = honest[honest.split == s][days]
        cfg = InjectConfig(seed=100 + i)
        series, meta, true = build_synthetic(part, cfg, holiday_mask=hol, return_true=True)
        true_parts.append(true)
        meta.insert(0, "split", s)
        series_parts.append(series)
        meta_parts.append(meta)
    series = pd.concat(series_parts)
    meta = pd.concat(meta_parts)
    series.to_parquet(proc / "synthetic.parquet")
    pd.concat(true_parts).to_parquet(proc / "synthetic_true.parquet")
    meta.to_parquet(proc / "synthetic_meta.parquet")

    stats = {
        "customers": len(meta),
        "thieves": int(meta.label.sum()),
        "by_type": meta.theft_type.value_counts().to_dict(),
        "by_split": meta.groupby("split").label.agg(["count", "sum"]).to_dict(orient="index"),
        "with_party": int(meta.events.str.contains("party").sum()),
        "with_vacation": int(meta.events.str.contains("vacation").sum()),
        "mean_intensity_by_type": meta[meta.label == 1].groupby("theft_type").intensity.mean().round(3).to_dict(),
        "config": {k: v for k, v in InjectConfig().__dict__.items() if k != "seed"},
    }
    (proc / "synthetic_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
