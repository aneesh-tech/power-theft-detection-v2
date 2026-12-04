"""Replay engine: reveals the simulated year one day at a time, as if meters
were sending readings live, and raises alerts and notifications.

Alert rules (from the plan)
* segment_leak  (High)  the line's energy balance shows a sustained leak
* short_leak    (Low)   1-3 day gap that never became sustained (event hook);
                        sent as a digest, not an urgent alert
* house_theft   (High)  the persistence rule in scripts/40_build_db.py fires:
                        model very sure for 4 weeks in a row, or the house's
                        line is leaking and it is among the 2 most suspicious
                        houses there for 2 weeks (a one-off party never alerts)
Consumers never receive theft alerts about themselves.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..billing import compute_bill
from .db import get_kv, set_kv
from .notify import Notifier


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Replay:
    def __init__(self, con: sqlite3.Connection, sim_dir: Path, notifier: Notifier | None = None):
        self.con = con
        self.notifier = notifier or Notifier()
        self.reported = pd.read_parquet(sim_dir / "reported_kwh.parquet")
        self.feeder = pd.read_parquet(sim_dir / "feeder_kwh.parquet")
        self.loss = pd.read_parquet(sim_dir / "loss_ratio.parquet")
        self.state = pd.read_parquet(sim_dir / "leak_state.parquet")
        leaks = pd.read_parquet(sim_dir / "leaks.parquet")
        self.short_leaks = leaks[leaks.kind == "short_leak"] if len(leaks) else leaks
        self.leak_base = {(r.segment_id, r.start): r.baseline for r in leaks.itertuples()} if len(leaks) else {}
        sched = pd.read_parquet(sim_dir / "score_schedule.parquet")
        self.scores = {d: g for d, g in sched.groupby("day")}
        self.days = list(self.reported.columns)
        self.seg_tf = dict(con.execute("SELECT id, transformer_id FROM segments").fetchall())
        self.house_tf = dict(con.execute("SELECT id, transformer_id FROM houses").fetchall())

    @property
    def day_index(self) -> int:
        return int(get_kv(self.con, "day_index", "-1"))

    def reset(self) -> None:
        for t in ["readings", "feeder_readings", "segment_status", "house_scores", "alerts", "feedback", "notifications"]:
            self.con.execute(f"DELETE FROM {t}")
        set_kv(self.con, "day_index", -1)
        self.con.commit()

    # ------------------------------------------------------------------ step
    def step(self) -> dict | None:
        d = self.day_index + 1
        if d >= len(self.days):
            return None
        day = self.days[d]
        c = self.con
        c.executemany("INSERT OR REPLACE INTO readings VALUES (?,?,?)",
                      [(h, day, float(v)) for h, v in self.reported[day].items()])
        c.executemany("INSERT OR REPLACE INTO feeder_readings VALUES (?,?,?)",
                      [(s, day, float(v)) for s, v in self.feeder[day].items()])
        c.executemany("INSERT OR REPLACE INTO segment_status VALUES (?,?,?,?)",
                      [(s, day, float(self.loss.at[s, day]), int(self.state.at[s, day])) for s in self.loss.index])
        new_alerts = []
        new_alerts += self._segment_alerts(d, day)
        new_alerts += self._house_alerts(d, day)
        self._consumer_notices(d, day)
        set_kv(c, "day_index", d)
        c.commit()
        return {"day_index": d, "day": day, "new_alerts": new_alerts}

    def _open_alert(self, kind, house, segment, day, risk, score, group, reasons) -> dict | None:
        tf = self.house_tf.get(house) if house else self.seg_tf.get(segment)
        cur = self.con.execute(
            "INSERT OR IGNORE INTO alerts(kind, house_id, segment_id, transformer_id, opened_day, last_day, risk, score,"
            " theft_group, reasons) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (kind, house, segment, tf, day, day, risk, score, group, json.dumps(reasons)))
        if not cur.rowcount:
            return None
        alert = {"id": cur.lastrowid, "kind": kind, "house_id": house, "segment_id": segment, "transformer_id": tf,
                 "risk": risk, "day": day, "reasons": reasons}
        self._notify(alert)
        return alert

    def _segment_alerts(self, d: int, day: str) -> list:
        out = []
        for seg in self.state.index:
            st = int(self.state.at[seg, day])
            open_row = self.con.execute(
                "SELECT id FROM alerts WHERE kind='segment_leak' AND segment_id=? AND status='open'", (seg,)).fetchone()
            if st == 2:
                if open_row:
                    self.con.execute("UPDATE alerts SET last_day=? WHERE id=?", (day, open_row["id"]))
                else:
                    loss = float(self.loss.at[seg, day])
                    base = float(self.loss.loc[seg].iloc[max(0, d - 35): max(1, d - 7)].median())
                    reasons = [{"text": f"{loss:.0%} of the energy sent into this line is not reaching any meter "
                                        f"(normal for this line: {base:.0%}).", "feature": "energy_balance"},
                               {"text": "The gap has lasted 5 of the last 7 days, so it is not a one-off.",
                                "feature": "persistence"}]
                    a = self._open_alert("segment_leak", None, seg, day, "High", loss, "", reasons)
                    if a:
                        out.append(a)
        if len(self.short_leaks):
            for r in self.short_leaks[self.short_leaks.end - 1 == d].itertuples():
                reasons = [{"text": f"For {r.end - r.start} day(s) from {r.start_date}, {r.mean_loss_ratio:.0%} of the "
                                    f"energy on this line was unbilled (normal {r.baseline:.0%}). Looks like a "
                                    f"temporary hook, for example for a function.", "feature": "energy_balance"}]
                a = self._open_alert("short_leak", None, r.segment_id, day, "Low", float(r.mean_loss_ratio), "", reasons)
                if a:
                    out.append(a)
        return out

    def _house_alerts(self, d: int, day: str) -> list:
        g = self.scores.get(day)
        if g is None:
            return []
        self.con.executemany(
            "INSERT OR REPLACE INTO house_scores VALUES (?,?,?,?,?,?,?)",
            [(r.house_id, day, r.ml_prob, r.fused, r.risk, r.theft_group, r.reasons) for r in g.itertuples()])
        out = []
        for r in g[g.alert].itertuples():
            exists = self.con.execute(
                "SELECT 1 FROM alerts WHERE kind='house_theft' AND house_id=? AND status IN ('open','confirmed')",
                (r.house_id,)).fetchone()
            if exists:
                continue
            risk = "High" if r.risk == "High" else "Medium"
            a = self._open_alert("house_theft", r.house_id, self.house_seg(r.house_id), day, risk, r.fused,
                                 r.theft_group, json.loads(r.reasons))
            if a:
                out.append(a)
        return out

    def house_seg(self, house: str) -> str:
        return self.con.execute("SELECT segment_id FROM houses WHERE id=?", (house,)).fetchone()["segment_id"]

    # ------------------------------------------------------ consumer notices
    def _consumer_notices(self, d: int, day: str) -> None:
        """Helpful usage and bill notices for consumers. Never theft alerts."""
        c = self.con
        month = day[:7]
        last_of_month = d + 1 >= len(self.days) or self.days[d + 1][:7] != month
        houses = c.execute("SELECT id, sanctioned_kw, gj_entitlement FROM houses").fetchall()
        notes = []
        mtd = dict(c.execute("SELECT house_id, SUM(kwh) FROM readings WHERE substr(day,1,7)=? GROUP BY house_id",
                             (month,)).fetchall())
        days_so_far = int(day[8:10])
        dim = pd.Period(month).days_in_month
        for h in houses:
            user = f"c-{h['id']}"
            units = mtd.get(h["id"], 0.0)
            ent = h["gj_entitlement"]
            if last_of_month:
                b = compute_bill(units, h["sanctioned_kw"], month, ent, days_in_period=days_so_far)
                notes.append((user, f"Bill estimate for {month} is ready",
                              f"{units:.0f} units, estimated amount Rs {b.payable:,.0f}"
                              + (" (covered by Gruha Jyothi)" if b.status == "fully_covered" else ""),
                              "/my/bill", "bill"))
            elif ent and 10 <= days_so_far <= 25:
                projected = units / days_so_far * dim
                key = f"gj_warn:{h['id']}:{month}"
                if projected > 0.9 * ent and get_kv(c, key) is None:
                    set_kv(c, key, 1)
                    notes.append((user, "You may cross your free Gruha Jyothi limit",
                                  f"At this pace you will use about {projected:.0f} units this month; your free "
                                  f"limit is {ent:.0f} units.", "/my/usage", "usage"))
        if pd.Timestamp(day).dayofweek == 6 and d >= 35:  # Sundays: weekly usage check
            wk = dict(c.execute("SELECT house_id, SUM(kwh) FROM readings WHERE day > date(?, '-7 day') AND day <= ? "
                                "GROUP BY house_id", (day, day)).fetchall())
            prev = dict(c.execute("SELECT house_id, SUM(kwh)/4.0 FROM readings WHERE day > date(?, '-35 day') AND "
                                  "day <= date(?, '-7 day') GROUP BY house_id", (day, day)).fetchall())
            for hid, w in wk.items():
                p = prev.get(hid) or 0
                if p > 0 and w > 1.5 * p:
                    notes.append((f"c-{hid}", "Higher usage this week",
                                  f"You used {w:.0f} units this week, {w / p - 1:.0%} more than your usual week. "
                                  "If you had guests or a function, no action is needed.", "/my/usage", "usage"))
        if notes:
            c.executemany("INSERT INTO notifications(username, title, body, link, day, ts, kind) VALUES (?,?,?,?,?,?,?)",
                          [(u, t, b, l, day, _now(), k) for u, t, b, l, k in notes])

    # ----------------------------------------------------------- notifications
    def _notify(self, a: dict) -> None:
        if a["kind"] == "house_theft":
            title = f"Likely theft at house {a['house_id']}"
        elif a["kind"] == "segment_leak":
            title = f"Power going missing on line {a['segment_id']}"
        else:
            title = f"Short-term leak on line {a['segment_id']} (digest)"
        body = a["reasons"][0]["text"] if a["reasons"] else ""
        link = f"/alerts/{a['id']}"
        users = self.con.execute(
            "SELECT username FROM users WHERE role='admin' OR (role='inspector' AND zone=?)", (a["transformer_id"],)).fetchall()
        self.con.executemany(
            "INSERT INTO notifications(username, title, body, link, day, ts, kind) VALUES (?,?,?,?,?,?,?)",
            [(u["username"], title, body, link, a["day"], _now(), "digest" if a["risk"] == "Low" else "alert") for u in users])
        if a["risk"] == "High":
            self.notifier.send(f"{title}\n{body}\nRisk: {a['risk']} | Day: {a['day']}")
