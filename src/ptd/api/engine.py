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

Learning from inspectors
* A house an inspector checked and marked "False alarm" is not alerted again
  for 8 weeks unless its score jumps by 0.10 or more.
* "Retrain from verdicts" (admin) trains a feedback model on every verdict so
  far (ptd.feedback) and re-scores the weeks that have not happened yet.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..balance import fuse
from ..explain import risk_level
from ..feedback import FeedbackTrainer
from ..live import CLEARED_JUMP, CLEARED_WEEKS, alert_rule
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
        self.base_sched = pd.read_parquet(sim_dir / "score_schedule.parquet")
        feats_path = sim_dir / "score_features.parquet"
        self.features = pd.read_parquet(feats_path) if feats_path.exists() else None
        self.days = list(self.reported.columns)
        self.seg_tf = dict(con.execute("SELECT id, transformer_id FROM segments").fetchall())
        self.house_tf = dict(con.execute("SELECT id, transformer_id FROM houses").fetchall())
        self.hseg = pd.Series(dict(con.execute("SELECT id, segment_id FROM houses").fetchall()))
        db_file = con.execute("PRAGMA database_list").fetchone()[2]
        self.adjusted_path = Path(db_file).with_suffix(".feedback_schedule.parquet") if db_file else None
        sched = self.base_sched
        if get_kv(con, "feedback_model") and self.adjusted_path and self.adjusted_path.exists():
            sched = pd.read_parquet(self.adjusted_path)
        self._use(sched)

    def _use(self, sched: pd.DataFrame) -> None:
        self.sched = sched
        self.scores = {d: g for d, g in sched.groupby("day")}

    @property
    def day_index(self) -> int:
        return int(get_kv(self.con, "day_index", "-1"))

    def reset(self) -> None:
        for t in ["readings", "feeder_readings", "segment_status", "house_scores", "alerts", "feedback", "notifications"]:
            self.con.execute(f"DELETE FROM {t}")
        set_kv(self.con, "day_index", -1)
        self.con.execute("DELETE FROM kv WHERE key='feedback_model'")
        self.con.commit()
        if self.adjusted_path and self.adjusted_path.exists():
            self.adjusted_path.unlink()
        self._use(self.base_sched)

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
            if exists or self._cleared(r.house_id, day, r.ml_prob):
                continue
            risk = "High" if r.risk == "High" else "Medium"
            a = self._open_alert("house_theft", r.house_id, self.house_seg(r.house_id), day, risk, r.fused,
                                 r.theft_group, json.loads(r.reasons))
            if a:
                out.append(a)
        return out

    def _cleared(self, house: str, day: str, prob: float) -> bool:
        """True if an inspector recently checked this house and found nothing,
        and its score has not jumped since."""
        row = self.con.execute(
            "SELECT f.day, a.score FROM feedback f JOIN alerts a ON a.id=f.alert_id WHERE a.house_id=? AND "
            "a.kind='house_theft' AND f.verdict='false_alarm' AND f.day IS NOT NULL ORDER BY f.day DESC LIMIT 1",
            (house,)).fetchone()
        if not row:
            return False
        age = (pd.Timestamp(day) - pd.Timestamp(row["day"])).days
        return age < CLEARED_WEEKS * 7 and prob < float(row["score"]) + CLEARED_JUMP

    # ------------------------------------------------- learning from verdicts
    def verdict_rows(self) -> pd.DataFrame:
        """One labelled example per house verdict: the house's inputs in the week the alert opened."""
        v = pd.DataFrame([dict(r) for r in self.con.execute(
            "SELECT a.house_id, a.opened_day, f.verdict FROM feedback f JOIN alerts a ON a.id=f.alert_id "
            "WHERE a.kind='house_theft' AND f.id IN (SELECT MAX(id) FROM feedback GROUP BY alert_id)")])
        if v.empty or self.features is None:
            return pd.DataFrame()
        fdays = np.array(sorted(self.features.day.unique()))
        # the last weekly score on or before the alert day
        v["day"] = [fdays[max(0, np.searchsorted(fdays, d, side="right") - 1)] for d in v.opened_day]
        m = v.merge(self.features, on=["house_id", "day"]).merge(
            self.base_sched[["house_id", "day", "ml_prob"]], on=["house_id", "day"])
        m["label"] = (m.verdict == "confirmed").astype(int)
        return m

    def retrain(self, min_labels: int = 10, min_each: int = 3) -> dict:
        m = self.verdict_rows()
        n1 = int(m.label.sum()) if len(m) else 0
        n0 = len(m) - n1
        status = {"verdicts": len(m), "confirmed": n1, "false_alarm": n0,
                  "needed": {"total": min_labels, "each": min_each}}
        if len(m) < min_labels or n1 < min_each or n0 < min_each:
            return {**status, "trained": False,
                    "message": f"Need at least {min_labels} house verdicts with {min_each} of each kind "
                               f"(have {n1} confirmed, {n0} false alarms)."}
        cols = [c for c in self.features.columns if c not in ("house_id", "day")]
        ft = FeedbackTrainer(cols, self.base_sched.ml_prob.to_numpy(), min_labels=min_labels,
                             min_each=min_each).fit(m[cols], m.label, m.ml_prob)
        di = self.day_index
        today = self.days[di] if di >= 0 else ""
        sched = self.sched.copy().reset_index(drop=True)
        fut = sched.day > today
        base = self.base_sched[["house_id", "day", "ml_prob"]].rename(columns={"ml_prob": "base_prob"})
        f = sched[fut][["house_id", "day"]].merge(base, on=["house_id", "day"], how="left").merge(
            self.features, on=["house_id", "day"], how="left")
        # few verdicts = small say: blend the feedback model with the base model,
        # giving it more weight as verdicts build up (at most half)
        w = min(0.5, len(m) / (len(m) + 40))
        base_p = f.base_prob.to_numpy()
        new = (1 - w) * base_p + w * ft.predict(f[cols], base_p)
        before = sched.loc[fut, "ml_prob"].to_numpy()
        old_alert = sched.alert.copy()
        sched.loc[fut, "ml_prob"] = new
        bands = json.loads(get_kv(self.con, "risk_bands", '{"amber": 0.5, "red": 0.7}'))
        for day in sched.loc[fut, "day"].unique():
            i = sched.index[sched.day == day]
            d = self.days.index(day)
            recent = self.state.iloc[:, max(0, d - 6): d + 1]
            leaking = set(recent.index[(recent == 2).any(axis=1)])
            fz = fuse(sched.loc[i].set_index("house_id").ml_prob, self.hseg, leaking)
            sched.loc[i, "fused"] = sched.loc[i, "house_id"].map(fz.fused).to_numpy()
            sched.loc[i, "risk"] = [risk_level(x, bands["amber"], bands["red"]) for x in sched.loc[i, "fused"]]
        sched["alert"] = alert_rule(sched, self.state, self.hseg, bands["amber"])
        sched.loc[~fut, "alert"] = old_alert[~fut]
        if self.adjusted_path:
            sched.to_parquet(self.adjusted_path)
        info = {**status, "trained": True, "trained_on_day": today or None,
                "future_alerts_before": int(old_alert[fut].sum()),
                "future_alerts_after": int(sched.loc[fut, "alert"].sum()),
                "feedback_weight": round(w, 2),
                "mean_score_change": float(np.mean(new - before)) if len(new) else 0.0}
        set_kv(self.con, "feedback_model", json.dumps(info))
        self.con.commit()
        self._use(sched)
        return {**info, "message": f"Retrained on {len(m)} verdicts. Weeks from now on are re-scored."}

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
