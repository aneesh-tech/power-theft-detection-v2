"""Plot one example per theft type and benign scenario (sanity check figure).

Usage: python scripts/03_plot_examples.py -> reports/figures/injection_examples.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ptd.data.inject import THEFT_TYPES, InjectConfig, apply_party, apply_theft, apply_vacation  # noqa: E402


def main() -> None:
    table = pd.read_parquet(ROOT / "data/processed/sgcc_clean.parquet")
    days = table.columns.drop(["FLAG", "split"])
    honest = table[(table.FLAG == 0)][days]
    # a steady, mid-usage customer makes the effects easy to see
    stats = honest.agg(["mean", "std"], axis=1)
    pick = stats[(stats["mean"] > 8) & (stats["mean"] < 20)].sort_values("std").index[len(stats) // 50]
    x = honest.loc[pick].to_numpy(float)
    rng = np.random.default_rng(5)
    cfg = InjectConfig()
    panels = []
    for k in THEFT_TYPES:
        y, info = apply_theft(x, k, rng, cfg)
        panels.append((f"Theft: {k}", y, [(info["theft_start"], info["theft_end"], "#d62728")]))
    y, ev = apply_party(x, rng)
    panels.append(("Benign: party", y, [(s, e, "#2ca02c") for _, s, e in ev]))
    y, ev = apply_vacation(x, rng)
    panels.append(("Benign: vacation", y, [(s, e, "#2ca02c") for _, s, e in ev]))

    fig, axes = plt.subplots(4, 2, figsize=(13, 11), sharex=True)
    for ax, (title, y, spans) in zip(axes.flat, panels):
        ax.plot(x, color="#bbbbbb", lw=1, label="real usage")
        ax.plot(y, color="#1f77b4", lw=1, label="meter reports")
        for s, e, c in spans:
            ax.axvspan(s, e, color=c, alpha=0.12)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("kWh/day")
    axes.flat[0].legend(loc="upper right", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("day in window (2015-11-02 .. 2016-10-30)")
    fig.suptitle("Injected theft types (red window) and benign occasions (green)", fontsize=12)
    fig.tight_layout()
    out = ROOT / "reports/figures/injection_examples.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
