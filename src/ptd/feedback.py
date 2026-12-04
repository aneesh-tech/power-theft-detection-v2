"""Learning from inspector verdicts.

The base model never stops being useful: its score is fed to the feedback
model as one more input ("what the base model thinks"), so with a handful of
verdicts the ranking stays close to the base model and moves away from it
only as evidence builds up. With too few verdicts (or only one kind) the
base score is returned unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

MIN_LABELS, MIN_EACH = 20, 5


class FeedbackTrainer:
    def __init__(self, cols: list[str], prior_reference: np.ndarray | None = None, seed: int = 0,
                 min_labels: int = MIN_LABELS, min_each: int = MIN_EACH):
        self.cols = list(cols)
        self.min_labels, self.min_each = min_labels, min_each
        self.seed = seed
        self.model: XGBClassifier | None = None
        self.n_labels = 0
        # prior scores are turned into ranks so models on different scales mix well
        self.ref = np.sort(np.asarray(prior_reference if prior_reference is not None else [0.0, 1.0], float))

    def _prior_rank(self, prior: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.ref, np.asarray(prior, float)) / max(len(self.ref), 1)

    def _frame(self, F: pd.DataFrame, prior: np.ndarray) -> pd.DataFrame:
        Z = F[self.cols].reset_index(drop=True).copy()
        Z["base_model_rank"] = self._prior_rank(prior)
        return Z

    def ready(self, y: np.ndarray) -> bool:
        y = np.asarray(y)
        return len(y) >= self.min_labels and (y == 1).sum() >= self.min_each and (y == 0).sum() >= self.min_each

    def fit(self, F: pd.DataFrame, y: np.ndarray, prior: np.ndarray) -> "FeedbackTrainer":
        y = np.asarray(y).astype(int)
        self.n_labels = len(y)
        if not self.ready(y):
            self.model = None
            return self
        n = len(y)
        self.model = XGBClassifier(
            n_estimators=int(np.clip(n / 4, 60, 400)), max_depth=3 if n < 1000 else 4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=3, reg_lambda=5.0,
            scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1), n_jobs=4, random_state=self.seed,
        )
        self.model.fit(self._frame(F, prior), y, verbose=False)
        return self

    def predict(self, F: pd.DataFrame, prior: np.ndarray) -> np.ndarray:
        if self.model is None or len(F) == 0:
            return np.asarray(prior, float)
        return self.model.predict_proba(self._frame(F, prior))[:, 1]

    def choose(self, score: np.ndarray, done: np.ndarray, k: int, explore: float = 0.1) -> np.ndarray:
        """Pick the next k customers to inspect: mostly the top of the ranking,
        plus a few random ones so the model also learns from cases it would miss."""
        rng = np.random.default_rng(self.seed * 1000 + int(done.sum()))
        free = np.flatnonzero(~done)
        n_rand = int(round(k * explore))
        top = free[np.argsort(-score[free])][: k - n_rand]
        rest = np.setdiff1d(free, top)
        rand = rng.choice(rest, size=min(n_rand, len(rest)), replace=False) if n_rand else np.array([], int)
        return np.concatenate([top, rand]).astype(int)
