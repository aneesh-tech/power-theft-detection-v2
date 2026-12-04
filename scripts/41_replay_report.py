"""Replay the whole year through the backend on a copy of the database and
report which alerts the live system raised. Appends to reports/SIMULATION.md."""
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    tmp = Path(tempfile.mkdtemp()) / "ptd.db"
    shutil.copy(ROOT / "data/ptd.db", tmp)
    os.environ["PTD_DB"] = str(tmp)
    from fastapi.testclient import TestClient

    import ptd.api.app as appmod

    with TestClient(appmod.app) as c:
        tok = c.post("/api/auth/login", json={"username": "admin", "password": "admin123"}).json()["token"]
        c.post("/api/sim/step?days=364", headers={"Authorization": f"Bearer {tok}"})
    con = sqlite3.connect(tmp)
    by_kind = con.execute("SELECT kind, COUNT(*) FROM alerts GROUP BY kind").fetchall()
    house = dict(con.execute("SELECT h.truth, COUNT(*) FROM alerts a JOIN houses h ON h.id=a.house_id "
                             "WHERE a.kind='house_theft' GROUP BY h.truth").fetchall())
    n_tamper = con.execute("SELECT COUNT(*) FROM houses WHERE truth='meter_tamper'").fetchone()[0]
    segs = con.execute("SELECT segment_id, opened_day FROM alerts WHERE kind='segment_leak' ORDER BY opened_day").fetchall()
    theft_segs = {r[0] for r in con.execute("SELECT segment_id FROM houses WHERE truth='meter_tamper'")}
    ev = __import__("pandas").read_parquet(ROOT / "data/processed/sim/events.parquet")
    theft_segs |= set(ev.loc[ev.scenario.isin(["hidden_hook", "event_hook"]), "segment_id"])
    n_real = sum(s in theft_segs for s, _ in segs)
    short = con.execute("SELECT segment_id, opened_day FROM alerts WHERE kind='short_leak' ORDER BY opened_day").fetchall()
    md = f"""

## Live replay (what the dashboard actually raises)

The backend replays the year day by day. The live model scores each house weekly on the data seen so far
(it was trained on partial histories, see `scripts/12_train_live_model.py`), and a house alert needs
persistence: very sure for 4 weeks in a row, or among the 2 most suspicious houses on a leaking line for 2 weeks.

| Alert type | Count |
|---|---|
""" + "\n".join(f"| {k} | {n} |" for k, n in by_kind) + f"""

- House theft alerts: **{house.get('meter_tamper', 0)} of {n_tamper}** tampering houses caught,
  plus {house.get('honest', 0)} honest houses sent for inspection (about {house.get('honest', 0) / max(sum(house.values()), 1):.0%}
  of house alerts are false alarms, against a base rate of {n_tamper / 120:.0%} thieves).
- Line leak alerts (High): {', '.join(f'{s} on {d}' for s, d in segs)}. {n_real} of {len(segs)} are on lines with real theft.
- Short-term leak digests (Low): {', '.join(f'{s} on {d}' for s, d in short)}.
"""
    p = ROOT / "reports/SIMULATION.md"
    text = p.read_text()
    if "## Live replay" in text:
        text = text[: text.index("\n\n## Live replay")]
    p.write_text(text + md)
    print(md)


if __name__ == "__main__":
    main()
