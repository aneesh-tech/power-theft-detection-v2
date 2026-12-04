"""Step 6b: the feedback loop inside the dashboard's live replay.

Replays the simulated year twice with a stand-in inspector who checks every
new house alert the next day and records the truth as Confirm / False alarm:

  verdicts only   verdicts are saved; a house found OK stays quiet for 13
                  weeks unless its score jumps
  + retraining    the same, plus "Retrain from verdicts" every 4 weeks

Usage: python scripts/51_feedback_replay.py [--db data/ptd.db]
(works on a temporary copy; the database itself is not changed)
Writes reports/feedback_replay.json and appends a section to reports/FEEDBACK.md
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ptd.api.db import connect  # noqa: E402
from ptd.api.engine import Replay  # noqa: E402


def run(db: Path, retrain: bool) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "replay.db"
        shutil.copy(db, path)
        con = connect(path)
        r = Replay(con, ROOT / "data/processed/sim")
        r.reset()
        truth = dict(con.execute("SELECT id, truth FROM houses").fetchall())
        trainings = []
        while (res := r.step()) is not None:
            for a in con.execute("SELECT id, house_id FROM alerts WHERE kind='house_theft' AND status='open'").fetchall():
                v = "false_alarm" if truth[a["house_id"]] == "honest" else "confirmed"
                con.execute("INSERT INTO feedback(alert_id, username, verdict, note, ts, day) VALUES (?,?,?,?,?,?)",
                            (a["id"], "replay-inspector", v, "", res["day"], res["day"]))
                con.execute("UPDATE alerts SET status=? WHERE id=?", (v, a["id"]))
            con.commit()
            if retrain and res["day_index"] % 28 == 27:
                out = r.retrain()
                if out["trained"]:
                    trainings.append({k: out[k] for k in ("trained_on_day", "verdicts", "confirmed", "false_alarm",
                                                          "feedback_weight", "future_alerts_before",
                                                          "future_alerts_after")})
        al = [dict(x) for x in con.execute(
            "SELECT a.house_id, a.opened_day, h.truth FROM alerts a JOIN houses h ON h.id=a.house_id "
            "WHERE a.kind='house_theft' ORDER BY a.opened_day")]
        con.close()
    false = [a for a in al if a["truth"] == "honest"]
    caught = sorted({a["house_id"] for a in al if a["truth"] != "honest"})
    tamperers = sum(1 for t in truth.values() if t != "honest")
    return {"house_alerts": len(al), "false_alarms": len(false),
            "honest_houses_alerted": len({a["house_id"] for a in false}),
            "tamperers_caught": len(caught), "tamperers": tamperers, "trainings": trainings}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data/ptd.db"))
    args = ap.parse_args()
    out = {"verdicts_only": run(Path(args.db), False), "with_retraining": run(Path(args.db), True)}
    (ROOT / "reports/feedback_replay.json").write_text(json.dumps(out, indent=2))
    v, t = out["verdicts_only"], out["with_retraining"]
    live = json.loads((ROOT / "reports/live_model.json").read_text())
    md = ROOT / "reports/FEEDBACK.md"
    text = md.read_text() if md.exists() else ""
    text = text.split("\n## In the dashboard")[0].rstrip() + f"""

## In the dashboard (live replay, 120 simulated houses)

A stand-in inspector checks every new house alert the next day and records the truth.

| | Verdicts only | Verdicts + retrain every 4 weeks |
|---|---|---|
| House alerts in the year | {v['house_alerts']} | {t['house_alerts']} |
| False alarms | {v['false_alarms']} | {t['false_alarms']} |
| Honest houses visited at least once | {v['honest_houses_alerted']} | {t['honest_houses_alerted']} |
| Tampering houses caught | {v['tamperers_caught']} of {v['tamperers']} | {t['tamperers_caught']} of {t['tamperers']} |

The first retraining happened on {t['trainings'][0]['trained_on_day'] if t['trainings'] else 'n/a'} (the first day
with at least 10 house verdicts, 3 of each kind). Retraining cut false alarms by
{1 - t['false_alarms'] / max(v['false_alarms'], 1):.0%} and caught {t['tamperers_caught']} of the tampering houses
(verdicts only: {v['tamperers_caught']}). With only {t['trainings'][-1]['verdicts'] if t['trainings'] else 0} verdicts in a
whole year this is a small sample, so the feedback model only gets a partial say (at most half,
growing with the number of verdicts), and the larger study above, with thousands of verdicts, is the
better guide to what the loop can do.

Without verdicts an alert simply stays open, so "verdicts only" has more alerts than the plain
replay in SIMULATION.md: a house found OK can be alerted again after 13 weeks if it still looks
suspicious, which is what a real re-inspection cycle would do.

The dashboard's live model is the **size-neutral** one (`scripts/12_train_live_model.py --size-neutral`),
following the size check above. On the simulated test histories it scores AUC {live['test']['auc']:.3f}
(with size: 0.865), so leaving size out costs nothing there.
"""
    md.write_text(text + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
