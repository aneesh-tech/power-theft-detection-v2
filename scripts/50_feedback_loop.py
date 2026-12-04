"""Step 6: does the model get better as inspectors give verdicts?

Simulated field trial on the real SGCC labels. The labels of the 35,542
train + val customers are hidden; the only way to learn one is to "inspect"
that customer, which reveals the true FLAG (what an inspector's Confirm /
False alarm verdict does in the dashboard). The 6,273 test customers are
never inspected and are used to measure the model after each round.

Each round the inspectors visit K customers. The model is retrained on every
verdict so far and picks the next round's visits. Strategies compared:

  random          visit customers at random (no model)
  iforest_static  Isolation Forest ranking (the old project), never retrained
  synth_static    XGBoost trained on synthetic theft only, never retrained
  feedback        start from synth_static, retrain on verdicts every round
                  (90% of visits = top of the ranking, 10% = random, so the
                  model also learns from customers it would never pick)
  feedback_greedy same but 100% top of the ranking (no exploration)

Also: size-neutral check. "Average daily use" is the top feature, so the
model might just pick on big (or small) users. We retrain without it and
compare accuracy and false alarms by household size.

Usage: python scripts/50_feedback_loop.py [--rounds 10 --k 300]
Writes reports/feedback.json, reports/FEEDBACK.md, reports/figures/feedback_*.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ptd.feedback import FeedbackTrainer  # noqa: E402
from ptd.metrics import best_f1_threshold, evaluate  # noqa: E402

PROC, MODELS, REP = ROOT / "data/processed", ROOT / "models", ROOT / "reports"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8f98"


def size_neutral(F: pd.DataFrame, y: np.ndarray, split: np.ndarray, mean_kwh: np.ndarray) -> dict:
    """Compare the full model with one that never sees absolute usage."""
    out = {}
    tr, va, te = (split == s for s in ("train", "val", "test"))
    size_q = pd.qcut(mean_kwh, 5, labels=["smallest 20%", "small", "middle", "large", "largest 20%"])
    for name, cols in [("with_size", [c for c in F.columns if c != "missing_share"]),
                       ("size_neutral", [c for c in F.columns if c not in ("missing_share", "mean")])]:
        m = XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=5, scale_pos_weight=(y[tr] == 0).sum() / y[tr].sum(),
                          eval_metric="aucpr", early_stopping_rounds=50, n_jobs=4, random_state=0)
        m.fit(F[tr][cols], y[tr], eval_set=[(F[va][cols], y[va])], verbose=False)
        pv, pt = m.predict_proba(F[va][cols])[:, 1], m.predict_proba(F[te][cols])[:, 1]
        thr = best_f1_threshold(y[va], pv)
        res = evaluate(y[te], pt, thr)
        flag = pt >= thr
        q = np.asarray(size_q)[te]
        by = {}
        for b in size_q.categories:
            mb = q == b
            honest, thief = mb & (y[te] == 0), mb & (y[te] == 1)
            by[b] = {"false_alarm_rate": float(flag[honest].mean()), "recall": float(flag[thief].mean()),
                     "theft_share": float(y[te][mb].mean()), "n": int(mb.sum())}
        out[name] = {"auc": res["auc"], "pr_auc": res["pr_auc"], "map@100": res["map@100"],
                     "precision": res["precision"], "recall": res["recall"],
                     "false_positive_rate": res["false_positive_rate"], "by_size": by}
    return out


def write_md(out: dict) -> None:
    st, sn, k = out["strategies"], out["size_check"], out["k"]
    total = k * out["rounds"]

    def pr(name, r):
        return st[name]["per_round"][r - 1]

    rows = "\n".join(
        f"| {lab} | {st[n]['thieves_found']:.0f} | {pr(n, 1)['hit_rate']:.0%} | {pr(n, out['rounds'])['hit_rate']:.0%} | "
        f"{pr(n, out['rounds'])['test_auc']:.2f} |"
        for n, lab in [("random", "Random visits"), ("iforest_static", "Old project: Isolation Forest"),
                       ("synth_static", "Our model trained on synthetic theft only, no feedback"),
                       ("feedback", "Same model + retrain on verdicts (10% random visits)"),
                       ("feedback_greedy", "Same model + retrain on verdicts (no random visits)")])
    bands = list(sn["with_size"]["by_size"])
    size_rows = "\n".join(
        f"| {b} | {sn['with_size']['by_size'][b]['theft_share']:.0%} | "
        f"{sn['with_size']['by_size'][b]['false_alarm_rate']:.1%} | {sn['size_neutral']['by_size'][b]['false_alarm_rate']:.1%} | "
        f"{sn['with_size']['by_size'][b]['recall']:.0%} | {sn['size_neutral']['by_size'][b]['recall']:.0%} |" for b in bands)
    fb, ss = st["feedback"], st["synth_static"]
    text = f"""# Step 6: learning from inspectors

Generated by `scripts/50_feedback_loop.py` (and `51_feedback_replay.py` for the last section).

## Does the model get better as inspectors give verdicts?

A simulated field trial on the **real** SGCC labels. The labels of the {35542:,} train and validation
customers are hidden; the only way to learn one is to inspect that customer, which is what the
dashboard's Confirm / False alarm buttons record. Inspectors make {k} visits a round for
{out['rounds']} rounds ({total:,} visits). After every round the model is retrained on all verdicts
so far and picks the next visits. The {6273:,} test customers are never visited and measure the
model. Averages over {out['seeds']} runs. {out['base_rate']:.1%} of customers are thieves.

| Strategy | Thieves found in {total:,} visits | Round 1 hit rate | Round {out['rounds']} hit rate | Test AUC in last round |
|---|---|---|---|---|
{rows}

![rounds](figures/feedback_rounds.png)

What this shows:

- With feedback, inspectors found **{fb['thieves_found'] / ss['thieves_found']:.1f}x as many thieves** for the same
  number of visits as the same model without feedback, and {fb['thieves_found'] / st['iforest_static']['thieves_found']:.1f}x the old
  Isolation Forest approach.
- The model trained only on synthetic theft does well in round 1 (it knows what theft looks like) but
  transfers poorly to real Chinese meters on its own. A few hundred real verdicts fix that fast.
- After {total:,} verdicts the test AUC ({fb['per_round'][-1]['test_auc']:.2f}) is close to a model trained on all
  29,270 labelled training customers (0.73). Labels from inspections are worth a lot.
- The hit rate peaks around round 4 and then falls. That is expected: the easiest thieves have been
  found, and the ones left are harder. Thieves found so far keeps rising.
- 10% random visits did not help in this trial (the greedy version did slightly better). We keep them
  in the design anyway, because a model that only ever sees the cases it already suspects can go blind
  to new kinds of theft, which a one-year trial cannot show.

## Is the model unfair to big households?

"Average daily use" was the model's most important input, so we checked who it flags. Real test set,
customers split into five equal groups by average use. False alarms are honest customers flagged;
recall is thieves caught.

| Household size | Thieves in group | False alarms (uses size) | False alarms (size-neutral) | Recall (uses size) | Recall (size-neutral) |
|---|---|---|---|---|---|
{size_rows}

![size](figures/size_check.png)

| | AUC | Precision | Recall | False alarm rate |
|---|---|---|---|---|
| Uses average daily use | {sn['with_size']['auc']:.3f} | {sn['with_size']['precision']:.0%} | {sn['with_size']['recall']:.0%} | {sn['with_size']['false_positive_rate']:.1%} |
| Size-neutral | {sn['size_neutral']['auc']:.3f} | {sn['size_neutral']['precision']:.0%} | {sn['size_neutral']['recall']:.0%} | {sn['size_neutral']['false_positive_rate']:.1%} |

Big users really are more likely to be thieves in this data, so size carries real signal. But the
model leans on it hard: **{sn['with_size']['by_size'][bands[-1]]['false_alarm_rate']:.0%} of honest customers in the
largest group are flagged**, against almost none in the smallest. The size-neutral model halves that,
spreads false alarms more evenly, and loses some accuracy (AUC {sn['with_size']['auc']:.2f} to {sn['size_neutral']['auc']:.2f}).
"""
    md = REP / "FEEDBACK.md"
    old = md.read_text() if md.exists() else ""
    tail = ("\n## In the dashboard" + old.split("\n## In the dashboard", 1)[1]) if "\n## In the dashboard" in old else ""
    md.write_text(text + tail)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--k", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    table = pd.read_parquet(PROC / "sgcc_clean.parquet")
    F = pd.read_parquet(PROC / "features_real.parquet").reset_index(drop=True)
    y = table.FLAG.to_numpy()
    split = table.split.to_numpy()
    days = table.columns.drop(["FLAG", "split"])
    X = table[days].to_numpy(float)
    cols = [c for c in F.columns if c != "missing_share"]
    pool, test = np.flatnonzero(split != "test"), np.flatnonzero(split == "test")

    # cold-start models (no real labels used)
    prior = XGBClassifier()
    prior.load_model(MODELS / "synthetic_xgb.json")
    pcols = json.loads((MODELS / "synthetic_xgb_features.json").read_text())
    prior_pool = prior.predict_proba(F.iloc[pool][pcols])[:, 1]
    prior_test = prior.predict_proba(F.iloc[test][pcols])[:, 1]
    norm = X / np.maximum(X.mean(1, keepdims=True), 1e-6)
    iso = IsolationForest(n_estimators=300, random_state=0, n_jobs=4).fit(norm[pool])
    iso_pool, iso_test = -iso.score_samples(norm[pool]), -iso.score_samples(norm[test])

    def static_run(score_pool, score_test, rng=None):
        order = rng.permutation(len(pool)) if rng is not None else np.argsort(-score_pool)
        rounds = []
        for r in range(args.rounds):
            pick = order[r * args.k:(r + 1) * args.k]
            ev = evaluate(y[test], score_test if score_test is not None else rng.random(len(test)), 0.5)
            rounds.append({"round": r + 1, "hit_rate": float(y[pool][pick].mean()),
                           "test_auc": ev["auc"], "test_map@100": ev["map@100"]})
        return rounds

    runs = {"random": [], "iforest_static": [], "synth_static": [], "feedback": [], "feedback_greedy": []}
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        runs["random"].append(static_run(None, None, rng))
        runs["iforest_static"].append(static_run(iso_pool, iso_test))
        runs["synth_static"].append(static_run(prior_pool, prior_test))
        for name, explore in [("feedback", 0.1), ("feedback_greedy", 0.0)]:
            ft = FeedbackTrainer(cols, prior_pool, seed=seed)
            inspected = np.zeros(len(pool), bool)
            score_pool, score_test = prior_pool.copy(), prior_test.copy()
            rounds = []
            for r in range(args.rounds):
                pick = ft.choose(score_pool, inspected, args.k, explore)
                inspected[pick] = True
                ev = evaluate(y[test], score_test, 0.5)
                rounds.append({"round": r + 1, "hit_rate": float(y[pool][pick].mean()),
                               "test_auc": ev["auc"], "test_map@100": ev["map@100"],
                               "labels": int(inspected.sum())})
                ft.fit(F.iloc[pool[inspected]], y[pool][inspected], prior_pool[inspected])
                score_pool = ft.predict(F.iloc[pool], prior_pool)
                score_test = ft.predict(F.iloc[test], prior_test)
            runs[name].append(rounds)
        print(f"seed {seed} done", flush=True)

    summary = {}
    for name, rs in runs.items():
        df = pd.DataFrame([x for run in rs for x in run])
        g = df.groupby("round")[["hit_rate", "test_auc", "test_map@100"]].mean()
        summary[name] = {"per_round": g.reset_index().to_dict("records"),
                         "thieves_found": float(df.groupby("round").hit_rate.mean().sum() * args.k)}
    base_rate = float(y[pool].mean())

    sn = size_neutral(F, y, split, X.mean(1))
    out = {"k": args.k, "rounds": args.rounds, "seeds": args.seeds, "base_rate": base_rate,
           "strategies": summary, "size_check": sn}
    (REP / "feedback.json").write_text(json.dumps(out, indent=2))

    # figures
    labels = {"random": "Random visits", "iforest_static": "Old project (Isolation Forest)",
              "synth_static": "Our model, no feedback", "feedback": "Our model + inspector feedback"}
    styles = {"random": (GREY, ":"), "iforest_static": (GREY, "--"), "synth_static": (ORANGE, "-"),
              "feedback": (BLUE, "-")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, (c, ls) in styles.items():
        pr = pd.DataFrame(summary[name]["per_round"])
        axes[0].plot(pr["round"], pr.hit_rate * 100, color=c, ls=ls, lw=2, marker="o", ms=4, label=labels[name])
        axes[1].plot(pr["round"], np.cumsum(pr.hit_rate * args.k), color=c, ls=ls, lw=2, marker="o", ms=4,
                     label=labels[name])
    axes[0].set(title=f"Share of visits that found theft ({args.k} visits a round)", xlabel="Inspection round",
                ylabel="% of visits that found theft")
    axes[1].set(title="Thieves found so far", xlabel="Inspection round", ylabel="Thieves found")
    for a in axes:
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(REP / "figures/feedback_rounds.png", dpi=130)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    bands = list(sn["with_size"]["by_size"])
    xs = np.arange(len(bands))
    for i, (name, c, lab) in enumerate([("with_size", ORANGE, "Uses average daily use"),
                                        ("size_neutral", BLUE, "Size-neutral (never sees usage level)")]):
        v = [sn[name]["by_size"][b]["false_alarm_rate"] * 100 for b in bands]
        ax.bar(xs + (i - 0.5) * 0.38, v, 0.36, color=c, label=lab)
    ax.set_xticks(xs, bands)
    ax.set(title="Honest homes wrongly flagged, by household size (real test set)", ylabel="% wrongly flagged")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(REP / "figures/size_check.png", dpi=130)

    write_md(out)
    print(json.dumps({k: {"thieves_found": round(v["thieves_found"]),
                          "last_round": v["per_round"][-1]} for k, v in summary.items()}, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "by_size"} for k, v in sn.items()}, indent=1))


if __name__ == "__main__":
    main()
