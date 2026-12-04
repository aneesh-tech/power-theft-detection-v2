"""Train the "live" model used by the replay.

A live system only has the data seen so far, not a full year. A model trained
on full years misreads partial years (for example a normal seasonal drop in
spring looks like a lasting drop). So this model is trained on random
*prefixes* of the synthetic customers (9 weeks to 52 weeks), with the number
of days as an extra feature. A prefix counts as theft only if the theft had
already been going on for at least 14 days by the cut.

Usage: python scripts/12_train_live_model.py [--size-neutral]
Writes models/live_xgb.json, models/live_xgb_features.json, reports/live_model.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ptd.data.calendar import calendar_features  # noqa: E402
from ptd.features import extract_features  # noqa: E402
from ptd.metrics import best_f1_threshold, evaluate  # noqa: E402

PROC, MODELS = ROOT / "data/processed", ROOT / "models"
CUTS = list(range(63, 365, 7))


def prefix_set(series: pd.DataFrame, meta: pd.DataFrame, rng, per_customer: int, dates, pop, hol):
    X = series.to_numpy(float)
    feats, labels = [], []
    cut_of = rng.choice(CUTS, size=(len(X), per_customer))
    for cut in sorted(set(cut_of.ravel())):
        idx = np.flatnonzero((cut_of == cut).any(axis=1))
        F = extract_features(X[idx, :cut], dates[:cut], pop[:cut], hol[:cut])
        F["n_days"] = cut
        m = meta.iloc[idx]
        y = ((m.label == 1) & (m.theft_start + 14 <= cut)).astype(int).to_numpy()
        feats.append(F)
        labels.append(y)
    return pd.concat(feats, ignore_index=True), np.concatenate(labels)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--size-neutral", action="store_true",
                    help="leave out average daily use, so big households are not flagged just for being big")
    args = ap.parse_args()
    meta = pd.read_parquet(PROC / "synthetic_meta.parquet")
    syn = pd.read_parquet(PROC / "synthetic.parquet")
    dates = pd.DatetimeIndex(pd.to_datetime(syn.columns))
    hol = calendar_features(dates)["is_holiday"].to_numpy().astype(bool)
    pop = np.load(MODELS / "population_curve.npy")
    rng = np.random.default_rng(0)
    sets = {}
    for s, k in [("train", 3), ("val", 2), ("test", 2)]:
        m = meta.split == s
        sets[s] = prefix_set(syn[m], meta[m], rng, k, dates, pop, hol)
        print(s, sets[s][0].shape, sets[s][1].mean().round(3), flush=True)
    drop = {"missing_share"} | ({"mean"} if args.size_neutral else set())
    cols = [c for c in sets["train"][0].columns if c not in drop]
    ytr = sets["train"][1]
    model = XGBClassifier(n_estimators=800, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=5, scale_pos_weight=(ytr == 0).sum() / max(ytr.sum(), 1),
                          eval_metric="aucpr", early_stopping_rounds=50, n_jobs=4, random_state=0)
    model.fit(sets["train"][0][cols], ytr, eval_set=[(sets["val"][0][cols], sets["val"][1])], verbose=False)
    pv = model.predict_proba(sets["val"][0][cols])[:, 1]
    pt = model.predict_proba(sets["test"][0][cols])[:, 1]
    thr = best_f1_threshold(sets["val"][1], pv)
    res = evaluate(sets["test"][1], pt, thr)
    by_len = {}
    Ft = sets["test"][0]
    for lo, hi in [(63, 120), (120, 240), (240, 365)]:
        m = (Ft.n_days >= lo) & (Ft.n_days < hi)
        by_len[f"{lo}-{hi} days"] = evaluate(sets["test"][1][m], pt[m], thr)["auc"]
    model.save_model(MODELS / "live_xgb.json")
    (MODELS / "live_xgb_features.json").write_text(json.dumps(cols))
    out = {"size_neutral": args.size_neutral, "test": res, "auc_by_history_length": by_len, "threshold": thr}
    (ROOT / "reports/live_model.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, indent=1), by_len)


if __name__ == "__main__":
    main()
