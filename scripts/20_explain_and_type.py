"""Step 3: plain-English reasons for each alert, and theft-type classifier.

Usage: python scripts/20_explain_and_type.py   (after 10_train_eval.py)
Writes reports/EXPLAIN.md, reports/figures/{shap_importance,type_confusion}.png,
data/processed/alerts_real_test.json, models/theft_type_xgb.json
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_curve  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ptd.explain import Explainer, risk_level, top_k_share  # noqa: E402
from ptd.features import FEATURE_TEXT  # noqa: E402

PROC, MODELS, REP = ROOT / "data/processed", ROOT / "models", ROOT / "reports"


def main() -> None:
    table = pd.read_parquet(PROC / "sgcc_clean.parquet")
    F = pd.read_parquet(PROC / "features_real.parquet")
    F.index = table.index
    cols = json.loads((MODELS / "real_xgb_features.json").read_text())
    model = XGBClassifier()
    model.load_model(MODELS / "real_xgb.json")
    split, y = table.split, table.FLAG

    # risk bands from the validation split
    val = split == "val"
    pv = model.predict_proba(F[val][cols])[:, 1]
    p, r, t = precision_recall_curve(y[val], pv)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    red = float(t[np.argmax(f1[:-1])])
    amber = float(t[np.argmin(np.abs(r[:-1] - 0.6))])  # catches ~60% of thieves
    amber = min(amber, red * 0.999)

    honest_train = F[(split == "train") & (y == 0)]
    ex = Explainer(model, cols, honest_train)

    test = F[split == "test"]
    prob = model.predict_proba(test[cols])[:, 1]
    reasons = ex.reasons(test, top=3)
    alerts = []
    for cid, pr, rs in zip(test.index, prob, reasons):
        alerts.append({"customer": cid, "probability": float(pr), "risk": risk_level(pr, amber, red),
                       "label": int(y[cid]), "reasons": rs})
    alerts.sort(key=lambda a: -a["probability"])
    (PROC / "alerts_real_test.json").write_text(json.dumps({"amber": amber, "red": red, "alerts": alerts}, indent=1))

    # global importance
    sv = ex.shap_values(test)
    imp = top_k_share(sv).head(12)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh([FEATURE_TEXT[c] for c in imp.index], imp.values, color="#1f77b4")
    ax.set_xlabel("average impact on theft score (mean |SHAP|)")
    ax.set_title("What the model looks at (real SGCC test set)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REP / "figures/shap_importance.png", dpi=110)

    bands = pd.Series([a["risk"] for a in alerts])
    labels = pd.Series([a["label"] for a in alerts])
    band_stats = {b: {"customers": int((bands == b).sum()), "thieves": int(labels[bands == b].sum())}
                  for b in ["High", "Medium", "Low"]}

    # ---------------- theft type classifier (synthetic thieves only)
    meta = pd.read_parquet(PROC / "synthetic_meta.parquet")
    Fs = pd.read_parquet(PROC / "features_synthetic.parquet")
    Fs.index = meta.index
    th = meta.label == 1
    types = sorted(meta.loc[th, "theft_type"].unique())
    enc = {k: i for i, k in enumerate(types)}
    tcols = [c for c in Fs.columns if c != "missing_share"]
    tr = th & (meta.split == "train")
    va = th & (meta.split == "val")
    te = th & (meta.split == "test")
    clf = XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        objective="multi:softprob", eval_metric="mlogloss", early_stopping_rounds=40,
                        n_jobs=4, random_state=0)
    clf.fit(Fs[tr][tcols], meta.loc[tr, "theft_type"].map(enc),
            eval_set=[(Fs[va][tcols], meta.loc[va, "theft_type"].map(enc))], verbose=False)
    clf.save_model(MODELS / "theft_type_xgb.json")
    (MODELS / "theft_type_classes.json").write_text(json.dumps(types))
    yt = meta.loc[te, "theft_type"].map(enc).to_numpy()
    pt = clf.predict(Fs[te][tcols])
    cm = confusion_matrix(yt, pt, normalize="true")
    macro = f1_score(yt, pt, average="macro")
    report = classification_report(yt, pt, target_names=types, output_dict=True)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(types)), types, rotation=35, ha="right")
    ax.set_yticks(range(len(types)), types)
    for i in range(len(types)):
        for j in range(len(types)):
            ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center", color="white" if cm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xlabel("predicted type")
    ax.set_ylabel("true type")
    ax.set_title(f"Theft type classifier (synthetic test, macro F1 {macro:.2f})")
    fig.tight_layout()
    fig.savefig(REP / "figures/type_confusion.png", dpi=110)

    # ---------------- report
    def fmt_alert(a):
        lines = [f"**Customer {a['customer'][:8]}...**: theft risk **{a['risk']}** ({a['probability']:.0%}), "
                 f"actually a thief: {'yes' if a['label'] else 'no'}"]
        lines += [f"- {r['text']}" for r in a["reasons"]]
        return "\n".join(lines)

    examples = "\n\n".join(fmt_alert(a) for a in alerts[:3])
    fp = next(a for a in alerts if a["risk"] == "High" and a["label"] == 0)
    groups = {"scale": "steady reduction", "gradual_decline": "steady reduction", "random_scale": "noisy reduction",
              "mean_scaled": "noisy reduction", "intermittent_zero": "bypass (zero blocks)", "peak_cap": "capped readings"}
    gt = np.array([groups[types[i]] for i in yt])
    gp = np.array([groups[types[i]] for i in pt])
    group_acc = {g: float((gp[gt == g] == g).mean()) for g in sorted(set(groups.values()))}
    group_f1 = f1_score(gt, gp, average="macro")
    (MODELS / "theft_type_groups.json").write_text(json.dumps(groups))
    confused = [(types[i], types[j], cm[i, j]) for i in range(len(types)) for j in range(len(types)) if i != j and cm[i, j] >= 0.15]
    md = f"""# Step 3: explanations and theft types

## Risk bands

Bands are set on the validation split: **High** at the best-F1 threshold (probability {red:.2f}),
**Medium** where the model catches about 60% of thieves (probability {amber:.2f}).

| Band | Test customers | Real thieves among them | Hit rate |
|---|---|---|---|
""" + "\n".join(f"| {b} | {s['customers']} | {s['thieves']} | {s['thieves'] / max(s['customers'], 1):.0%} |" for b, s in band_stats.items()) + f"""

## What the model looks at

![importance](figures/shap_importance.png)

**Watch-out:** average daily use is the strongest signal. In SGCC, confirmed thieves tend to be larger
consumers than honest ones, so the model has learned "bigger connection = riskier". That is a pattern in
this dataset, not proof of theft, and it could unfairly target large households. Step 4 adds the
energy-balance check, which is independent of size. Step 6 tested a size-neutral model (see FEEDBACK.md):
it halves false alarms among the largest homes on real data, and the dashboard's live model now leaves size out.

## Example alerts (top of the real test list)

Each reason comes from the features that pushed this customer's score up most (TreeSHAP), compared with a
typical honest customer.

{examples}

A false alarm, for honesty:

{fmt_alert(fp)}

## Theft type classifier

Trained only on synthetic thieves (real SGCC labels do not say how theft was done), so on real data the
type is shown as "looks like ...", not as a fact.

Macro F1 on the synthetic test set: **{macro:.2f}**.

![confusion](figures/type_confusion.png)

| Type | Precision | Recall |
|---|---|---|
""" + "\n".join(f"| {k} | {report[k]['precision']:.2f} | {report[k]['recall']:.2f} |" for k in types) + """

Pairs confused 15% of the time or more: """ + (", ".join(f"{a} as {b} ({v:.0%})" for a, b, v in confused) or "none") + f"""

These confusions make sense: a steady cut and a slow decline look alike over a year, and a random daily cut
looks like a flattened random profile. So the dashboard shows **four groups** instead of six types:

| Group | Types | Correctly identified |
|---|---|---|
""" + "\n".join(f"| {g} | {', '.join(k for k, v in groups.items() if v == g)} | {a:.0%} |" for g, a in group_acc.items()) + f"""

Macro F1 with the four groups: **{group_f1:.2f}**.
"""
    (REP / "EXPLAIN.md").write_text(md)
    print(md[:3000])


if __name__ == "__main__":
    main()
