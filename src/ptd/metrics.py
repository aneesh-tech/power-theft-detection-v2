"""Evaluation metrics. Accuracy is deliberately not the headline: with ~8%
thieves, predicting "everyone honest" already scores ~92%."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def map_at_k(y: np.ndarray, score: np.ndarray, k: int) -> float:
    """Mean average precision of the top-k inspection list (Zheng et al. 2018)."""
    order = np.argsort(-score)[:k]
    hits = y[order] == 1
    if not hits.any():
        return 0.0
    prec_at_i = np.cumsum(hits) / (np.arange(len(hits)) + 1)
    return float(prec_at_i[hits].mean())


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[np.argmax(f1[:-1])])


def evaluate(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = score >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "map@100": map_at_k(y, score, 100),
        "map@200": map_at_k(y, score, 200),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "false_positive_rate": fp / max(fp + tn, 1),
        "accuracy": (tp + tn) / len(y),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "threshold": float(threshold),
    }
