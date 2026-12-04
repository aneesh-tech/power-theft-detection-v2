"""Turn reports/results.json into reports/RESULTS.md and two figures."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "reports/results.json").read_text())
NAMES = {"iforest_raw": "Isolation Forest (old project)", "xgb": "XGBoost + features",
         "xgb_missing": "XGBoost + features + missing share", "cnn": "Wide & Deep CNN", "ensemble": "XGBoost + CNN ensemble"}


def table(res: dict) -> str:
    rows = ["| Model | AUC | PR-AUC | MAP@100 | Precision | Recall | F1 | False alarm rate |", "|---|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        rows.append(f"| {NAMES[k]} | {r['auc']:.3f} | {r['pr_auc']:.3f} | {r['map@100']:.3f} | {r['precision']:.3f} | "
                    f"{r['recall']:.3f} | {r['f1']:.3f} | {r['false_positive_rate']:.3f} |")
    return "\n".join(rows)


def breakdown() -> str:
    b = R["synthetic_breakdown"]
    types = list(next(iter(b.values()))["recall_by_type"])
    rows = ["| Model | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
    for k, v in b.items():
        rows.append(f"| {NAMES[k]} | " + " | ".join(f"{v['recall_by_type'][t]:.0%}" for t in types) + " |")
    rows2 = ["| Model | Party houses flagged | Vacation houses flagged | Houses with no event flagged |", "|---|---|---|---|"]
    for k, v in b.items():
        rows2.append(f"| {NAMES[k]} | {v['false_alarm_party']:.0%} | {v['false_alarm_vacation']:.0%} | {v['false_alarm_no_event']:.0%} |")
    return "\n".join(rows) + "\n\n" + "\n".join(rows2)


def figures() -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    b = R["synthetic_breakdown"]
    models = ["iforest_raw", "xgb", "ensemble"]
    cats = [("false_alarm_party", "Party"), ("false_alarm_vacation", "Vacation"), ("false_alarm_no_event", "No event")]
    w = 0.25
    for i, (key, lab) in enumerate(cats):
        ax.bar([j + i * w for j in range(len(models))], [b[m][key] * 100 for m in models], w, label=lab)
    ax.set_xticks([j + w for j in range(len(models))], [NAMES[m].split(" (")[0].replace(" + features", "") for m in models])
    ax.set_ylabel("% of honest houses wrongly flagged")
    ax.set_title("Honest houses wrongly flagged as theft (synthetic test set)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/false_alarms_by_event.png", dpi=110)


md = f"""# Step 2 results: theft detection models

All thresholds were chosen on the validation split (best F1) and applied once to the test split.
Customers in the test split were never seen in training.

## Real SGCC labels (headline result)

Test set: 6,273 customers, 520 confirmed thieves (8.3%). Predicting "everyone honest" would score 91.7% accuracy,
which is why accuracy is not used.

{table(R['real_sgcc'])}

- The old project's approach (Isolation Forest) is close to random on real labels (AUC around 0.54). It flags anything unusual, not theft.
- XGBoost on theft-shaped features is the best single model. Of its 100 most suspicious customers, MAP@100 is around 0.75-0.8,
  meaning inspectors visiting the top of the list mostly find real thieves.
- Adding "share of missing days" as a feature helps only slightly (AUC +0.007), so the model is not relying on the
  "missing data = thief" shortcut. The main model leaves it out.
- Many published SGCC papers report higher AUC, often using all 34 months of data and different split rules, so
  numbers are not directly comparable. Here we use one year and a strict customer-level split.

## Synthetic theft types (with parties and vacations)

Test set: 5,753 customers, 1,659 with injected theft.

{table(R['synthetic'])}

### Share of each theft type caught

{breakdown()}

![false alarms](figures/false_alarms_by_event.png)

**Key result:** the old approach wrongly flags most houses that had a party or a vacation. The new model flags
party houses almost as rarely as houses with no event at all, because its features look for lasting drops, not spikes.
Gradual decline (slow tampering) and peak capping are the hardest theft types and the target for step 3 and the
energy-balance check in step 4.
"""
(ROOT / "reports/RESULTS.md").write_text(md)
figures()
print("ok")
