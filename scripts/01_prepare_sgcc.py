"""Clean the raw SGCC file and split customers into train/val/test.

Usage: python scripts/01_prepare_sgcc.py [--raw data/raw/sgcc_data.csv]
Writes data/processed/sgcc_clean.parquet, sgcc_mask.parquet, sgcc_stats.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ptd.data.sgcc import CleanConfig, clean, load_raw, split_customers  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data/raw/sgcc_data.csv"))
    ap.add_argument("--out", default=str(ROOT / "data/processed"))
    args = ap.parse_args()
    cfg = CleanConfig()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_raw(args.raw)
    x, mask, y, stats = clean(df, cfg)
    split = split_customers(y, cfg)

    x.columns = x.columns.strftime("%Y-%m-%d")
    mask.columns = x.columns
    table = x.copy()
    table.insert(0, "split", split)
    table.insert(0, "FLAG", y)
    table.to_parquet(out / "sgcc_clean.parquet")
    mask.to_parquet(out / "sgcc_mask.parquet")

    stats["split_counts"] = {
        s: {"customers": int((split == s).sum()), "thieves": int(y[split == s].sum())}
        for s in ["train", "val", "test"]
    }
    stats["config"] = cfg.__dict__
    (out / "sgcc_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
