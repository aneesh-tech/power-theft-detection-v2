"""Step 2: train and evaluate theft detectors on real SGCC labels and on the
synthetic theft-type dataset.

Models
  iforest_raw   Isolation Forest on normalised daily readings (old project)
  xgb           XGBoost on engineered features (no missing-data feature)
  xgb_missing   same + missing_share (to check the "missing = thief" shortcut)
  cnn           Wide & Deep CNN on the 52 x 7 weekly matrix
  ensemble      mean of xgb and cnn rank scores

Thresholds are picked on the validation split (best F1) and applied to test.
Usage: python scripts/10_train_eval.py [--epochs 30]
Writes reports/results.json, reports/RESULTS.md, models/*, data/processed/scores_*.parquet
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ptd.data.calendar import calendar_features  # noqa: E402
from ptd.features import extract_features  # noqa: E402
from ptd.metrics import best_f1_threshold, evaluate  # noqa: E402
from ptd.models.cnn import predict_cnn, train_cnn  # noqa: E402

PROC = ROOT / "data/processed"
MODELS = ROOT / "models"


def rank01(a: np.ndarray) -> np.ndarray:
    return (rankdata(a) - 1) / max(len(a) - 1, 1)


def xgb_model(ytr: np.ndarray) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=600, max_depth=5, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
        scale_pos_weight=(ytr == 0).sum() / max((ytr == 1).sum(), 1),
        eval_metric="aucpr", early_stopping_rounds=50, n_jobs=4, random_state=0,
    )


def run_track(name, X, F, y, split, epochs, extra_cols=()):
    """X: raw matrix (np), F: features DataFrame, y: labels, split: Series."""
    idx = {s: np.flatnonzero(split.to_numpy() == s) for s in ["train", "val", "test"]}
    scores, results = {}, {}
    base_cols = [c for c in F.columns if c != "missing_share"]

    def finish(model_name, sva, ste):
        thr = best_f1_threshold(y[idx["val"]], sva)
        results[model_name] = evaluate(y[idx["test"]], ste, thr)
        scores[model_name] = (sva, ste, thr)
        r = results[model_name]
        print(f"[{name}] {model_name:12s} AUC {r['auc']:.3f}  PR-AUC {r['pr_auc']:.3f}  "
              f"MAP@100 {r['map@100']:.3f}  P {r['precision']:.3f} R {r['recall']:.3f} "
              f"FPR {r['false_positive_rate']:.3f}", flush=True)

    t = time.time()
    norm = X / np.maximum(X.mean(1, keepdims=True), 1e-6)
    iso = IsolationForest(n_estimators=300, random_state=0, n_jobs=4).fit(norm[idx["train"]])
    finish("iforest_raw", -iso.score_samples(norm[idx["val"]]), -iso.score_samples(norm[idx["test"]]))

    models = {}
    for mname, cols in [("xgb", base_cols)] + ([("xgb_missing", list(F.columns))] if "missing_share" in F else []):
        m = xgb_model(y[idx["train"]])
        m.fit(F.iloc[idx["train"]][cols], y[idx["train"]],
              eval_set=[(F.iloc[idx["val"]][cols], y[idx["val"]])], verbose=False)
        models[mname] = (m, cols)
        finish(mname, m.predict_proba(F.iloc[idx["val"]][cols])[:, 1], m.predict_proba(F.iloc[idx["test"]][cols])[:, 1])

    cnn = train_cnn(X[idx["train"]], y[idx["train"]], X[idx["val"]], y[idx["val"]], epochs=epochs)
    finish("cnn", predict_cnn(cnn, X[idx["val"]]), predict_cnn(cnn, X[idx["test"]]))

    ens_va = (rank01(scores["xgb"][0]) + rank01(scores["cnn"][0])) / 2
    ens_te = (rank01(scores["xgb"][1]) + rank01(scores["cnn"][1])) / 2
    finish("ensemble", ens_va, ens_te)
    print(f"[{name}] done in {time.time() - t:.0f}s")
    return results, scores, models, cnn, idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    MODELS.mkdir(exist_ok=True)

    table = pd.read_parquet(PROC / "sgcc_clean.parquet")
    mask = pd.read_parquet(PROC / "sgcc_mask.parquet")
    days = table.columns.drop(["FLAG", "split"])
    dates = pd.DatetimeIndex(pd.to_datetime(days))
    hol = calendar_features(dates)["is_holiday"].to_numpy().astype(bool)

    X = table[days].to_numpy(float)
    y = table.FLAG.to_numpy()
    split = table.split
    tr_honest = (split == "train").to_numpy() & (y == 0)
    norm_tr = X[tr_honest] / np.maximum(X[tr_honest].mean(1, keepdims=True), 1e-6)
    pop = np.median(norm_tr, axis=0)
    np.save(MODELS / "population_curve.npy", pop)

    F = extract_features(X, dates, pop, hol, missing_share=mask.mean(axis=1).to_numpy())
    real_res, real_scores, real_models, real_cnn, ridx = run_track("real", X, F, y, split, args.epochs)

    syn = pd.read_parquet(PROC / "synthetic.parquet")
    meta = pd.read_parquet(PROC / "synthetic_meta.parquet")
    Xs = syn.to_numpy(float)
    ys = meta.label.to_numpy()
    Fs = extract_features(Xs, dates, pop, hol)
    syn_res, syn_scores, syn_models, syn_cnn, sidx = run_track("synthetic", Xs, Fs, ys, meta.split, args.epochs)

    # per theft type recall and benign false alarms on synthetic test
    test_meta = meta.iloc[sidx["test"]]
    breakdown = {}
    for mname, (_, ste, thr) in syn_scores.items():
        flag = ste >= thr
        honest = (test_meta.label == 0).to_numpy()
        party = honest & test_meta.events.str.contains("party").to_numpy()
        vac = honest & test_meta.events.str.contains("vacation").to_numpy()
        plain = honest & (test_meta.events == "").to_numpy()
        breakdown[mname] = {
            "recall_by_type": {k: float(flag[(test_meta.theft_type == k).to_numpy()].mean())
                               for k in sorted(test_meta.theft_type.unique()) if k != "none"},
            "false_alarm_party": float(flag[party].mean()),
            "false_alarm_vacation": float(flag[vac].mean()),
            "false_alarm_no_event": float(flag[plain].mean()),
            "n": {"party": int(party.sum()), "vacation": int(vac.sum()), "no_event": int(plain.sum())},
        }

    out = {"real_sgcc": real_res, "synthetic": syn_res, "synthetic_breakdown": breakdown}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/results.json").write_text(json.dumps(out, indent=2))

    # save models and test scores for later steps (dashboard, explanations)
    for track, models, cnn in [("real", real_models, real_cnn), ("synthetic", syn_models, syn_cnn)]:
        for mname, (m, cols) in models.items():
            m.save_model(MODELS / f"{track}_{mname}.json")
            (MODELS / f"{track}_{mname}_features.json").write_text(json.dumps(cols))
        import torch
        torch.save(cnn.state_dict(), MODELS / f"{track}_cnn.pt")
    pd.DataFrame({m: s[1] for m, s in real_scores.items()}, index=table.index[ridx["test"]]).to_parquet(PROC / "scores_real_test.parquet")
    pd.DataFrame({m: s[1] for m, s in syn_scores.items()}, index=meta.index[sidx["test"]]).to_parquet(PROC / "scores_synthetic_test.parquet")
    F.to_parquet(PROC / "features_real.parquet")
    Fs.to_parquet(PROC / "features_synthetic.parquet")
    print(json.dumps(breakdown, indent=1))


if __name__ == "__main__":
    main()
