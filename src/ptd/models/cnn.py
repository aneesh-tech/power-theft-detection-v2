"""Wide & Deep CNN on the weekly consumption matrix (after Zheng et al.,
IEEE TII 2018). Wide part: MLP on the 364-day vector. Deep part: 2-D
convolutions on the 52 x 7 (weeks x weekdays) matrix, which sees weekly
rhythm and when it breaks."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..metrics import average_precision_score


def prepare(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(1, keepdims=True)
    norm = np.clip(X / np.maximum(mean, 1e-6), 0, 10).astype(np.float32)
    scale = np.log1p(mean).astype(np.float32)
    return norm, scale


class WideDeepCNN(nn.Module):
    def __init__(self, days: int = 364):
        super().__init__()
        self.weeks = days // 7
        self.wide = nn.Sequential(nn.Linear(days + 1, 64), nn.ReLU(), nn.Dropout(0.3))
        self.deep = nn.Sequential(
            nn.Conv2d(1, 16, (3, 3), padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, (3, 3), padding=1), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(32, 32, (3, 3), padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 1)),
            nn.Flatten(), nn.Linear(32 * 4, 64), nn.ReLU(), nn.Dropout(0.3),
        )
        self.head = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        w = self.wide(torch.cat([x, s], dim=1))
        d = self.deep(x.view(-1, 1, self.weeks, 7))
        return self.head(torch.cat([w, d], dim=1)).squeeze(1)


def train_cnn(Xtr, ytr, Xva, yva, epochs: int = 30, patience: int = 5, seed: int = 0, log=print) -> WideDeepCNN:
    torch.manual_seed(seed)
    np.random.seed(seed)
    xtr, str_ = prepare(Xtr)
    xva, sva = prepare(Xva)
    model = WideDeepCNN(Xtr.shape[1])
    pos_w = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, St, Yt = map(torch.from_numpy, (xtr, str_, ytr.astype(np.float32)))
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 256):
            b = perm[i : i + 256]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b], St[b]), Yt[b])
            loss.backward()
            opt.step()
        ap = average_precision_score(yva, predict_cnn(model, Xva))
        log(f"  epoch {ep + 1:2d}  val PR-AUC {ap:.4f}")
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_cnn(model: WideDeepCNN, X: np.ndarray) -> np.ndarray:
    model.eval()
    x, s = prepare(X)
    out = model(torch.from_numpy(x), torch.from_numpy(s))
    return torch.sigmoid(out).numpy()
