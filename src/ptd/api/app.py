"""FastAPI backend for the dashboard.

Run:  uvicorn ptd.api.app:app --reload   (with src/ on PYTHONPATH)
Env:  PTD_DB (default data/ptd.db), PTD_SIM_DIR (default data/processed/sim; both fall back to demo/),
      PTD_INGEST_KEY (enables POST /api/ingest for real meters),
      TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID (optional alerts),
      PTD_TARIFF_AVG (average Rs per unit used for loss in rupees, default 7.5)
"""
from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..billing import SAVING_TIPS, compute_bill, load_tariff
from . import reports
from .auth import check_password, make_token, read_token
from .db import connect, get_kv
from .engine import Replay

ROOT = Path(__file__).resolve().parents[3]
DB_PATH = Path(os.environ.get("PTD_DB", ROOT / "data/ptd.db"))
SIM_DIR = Path(os.environ.get("PTD_SIM_DIR", ROOT / "data/processed/sim"))
# Ready-made demo (demo/ in git): lets the dashboard run without the dataset or the training pipeline.
DEMO = ROOT / "demo"
if not SIM_DIR.exists() and "PTD_SIM_DIR" not in os.environ and (DEMO / "sim").exists():
    SIM_DIR = DEMO / "sim"
if not DB_PATH.exists() and "PTD_DB" not in os.environ and (DEMO / "ptd.db").exists():
    import shutil

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(DEMO / "ptd.db", DB_PATH)  # work on a copy, the demo file stays clean
RESULTS = ROOT / "reports/results.json"
FEEDBACK_STUDY = ROOT / "reports/feedback.json"
TARIFF_AVG = float(os.environ.get("PTD_TARIFF_AVG", "7.5"))


class Sim:
    def __init__(self):
        self.task: asyncio.Task | None = None
        self.seconds_per_day = 3.0
        self.sockets: set[WebSocket] = set()

    async def broadcast(self, msg: dict) -> None:
        dead = []
        for ws in self.sockets:
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.sockets.discard(ws)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.con = connect(DB_PATH)  # used only by the replay engine
    app.state.replay = Replay(app.state.con, SIM_DIR)
    app.state.sim = Sim()
    yield
    if app.state.sim.task:
        app.state.sim.task.cancel()
    app.state.con.close()


app = FastAPI(title="Power Theft Detection v2", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ helpers
import threading  # noqa: E402

_local = threading.local()


def con():
    """One SQLite connection per worker thread (sqlite3 connections must not be
    shared across threads). The replay engine has its own connection."""
    c = getattr(_local, "con", None)
    if c is None:
        c = _local.con = connect(DB_PATH)
    return c


def current_day() -> str | None:
    d = int(get_kv(con(), "day_index", "-1"))
    return json.loads(get_kv(con(), "days"))[d] if d >= 0 else None


def user(authorization: str = Header(default="")) -> dict:
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, "login required")
    try:
        claims = read_token(authorization[7:])
    except Exception:
        raise HTTPException(401, "invalid or expired token")
    row = con().execute("SELECT * FROM users WHERE username=?", (claims["sub"],)).fetchone()
    if not row:
        raise HTTPException(401, "unknown user")
    return dict(row)


def staff(u: dict = Depends(user)) -> dict:
    if u["role"] not in ("admin", "inspector"):
        raise HTTPException(403, "staff only")
    return u


def admin(u: dict = Depends(user)) -> dict:
    if u["role"] != "admin":
        raise HTTPException(403, "admin only")
    return u


def zone_filter(u: dict, col: str = "transformer_id") -> tuple[str, list]:
    if u["role"] == "inspector":
        return f" AND {col} = ?", [u["zone"]]
    return "", []


def rows(sql: str, params=()) -> list[dict]:
    return [dict(r) for r in con().execute(sql, params).fetchall()]


# --------------------------------------------------------------------- auth
class Login(BaseModel):
    username: str
    password: str


@app.post("/api/auth/login")
def login(body: Login):
    row = con().execute("SELECT * FROM users WHERE username=?", (body.username,)).fetchone()
    if not row or not check_password(body.password, row["pw_hash"]):
        raise HTTPException(401, "wrong username or password")
    return {"token": make_token(row["username"], row["role"]), "role": row["role"],
            "display_name": row["display_name"], "house_id": row["house_id"], "zone": row["zone"]}


@app.get("/api/me")
def me(u: dict = Depends(user)):
    return {k: u[k] for k in ("username", "role", "display_name", "house_id", "zone")}


# --------------------------------------------------------------- simulation
class SimSpeed(BaseModel):
    seconds_per_day: float = 3.0


async def _run(sim: Sim, replay: Replay):
    while True:
        res = replay.step()
        if res is None:
            await sim.broadcast({"type": "finished"})
            break
        await sim.broadcast({"type": "day", **res})
        await asyncio.sleep(sim.seconds_per_day)


@app.get("/api/sim/status")
def sim_status(u: dict = Depends(user)):
    s = app.state.sim
    days = json.loads(get_kv(con(), "days"))
    return {"running": bool(s.task and not s.task.done()), "seconds_per_day": s.seconds_per_day,
            "day_index": int(get_kv(con(), "day_index", "-1")), "day": current_day(), "total_days": len(days),
            "area": json.loads(get_kv(con(), "area", "{}"))}


@app.post("/api/sim/start")
async def sim_start(body: SimSpeed, u: dict = Depends(admin)):
    s = app.state.sim
    s.seconds_per_day = max(0.05, body.seconds_per_day)
    if not (s.task and not s.task.done()):
        s.task = asyncio.create_task(_run(s, app.state.replay))
    return {"running": True}


@app.post("/api/sim/stop")
async def sim_stop(u: dict = Depends(admin)):
    s = app.state.sim
    if s.task:
        s.task.cancel()
    return {"running": False}


@app.post("/api/sim/step")
async def sim_step(days: int = Query(1, ge=1, le=364), u: dict = Depends(admin)):
    out = None
    alerts = []
    for _ in range(days):
        res = app.state.replay.step()
        if res is None:
            break
        out = res
        alerts += res["new_alerts"]
    await app.state.sim.broadcast({"type": "day", "day": out["day"] if out else None, "new_alerts": []})
    return {"day": out["day"] if out else current_day(), "new_alerts": alerts}


@app.post("/api/sim/reset")
async def sim_reset(u: dict = Depends(admin)):
    await sim_stop(u)
    app.state.replay.reset()
    return {"day": None}


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    app.state.sim.sockets.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        app.state.sim.sockets.discard(websocket)


# ----------------------------------------------------------------- overview
@app.get("/api/overview")
def overview(days: int = 30, u: dict = Depends(staff)):
    day = current_day()
    if day is None:
        return {"day": None}
    zf, zp = zone_filter(u, "s.transformer_id")
    trend = rows(
        "SELECT f.day, SUM(f.kwh) AS supplied FROM feeder_readings f JOIN segments s ON s.id=f.segment_id "
        f"WHERE 1=1{zf} GROUP BY f.day ORDER BY f.day DESC LIMIT ?", zp + [days])[::-1]
    zf2, zp2 = zone_filter(u, "h.transformer_id")
    billed = {r["day"]: r["billed"] for r in rows(
        "SELECT r.day, SUM(r.kwh) AS billed FROM readings r JOIN houses h ON h.id=r.house_id "
        f"WHERE r.day >= ?{zf2} GROUP BY r.day", [trend[0]["day"]] + zp2)}
    # expected technical loss = each line's normal loss rate (median of normal days)
    normal = {r["segment_id"]: r["m"] for r in rows(
        "SELECT segment_id, AVG(loss_ratio) AS m FROM segment_status WHERE state = 0 GROUP BY segment_id")}
    seg_rows = rows(
        "SELECT f.segment_id, f.day, f.kwh FROM feeder_readings f JOIN segments s ON s.id=f.segment_id "
        f"WHERE f.day >= ?{zf}", [trend[0]["day"]] + zp)
    tech_by_day: dict[str, float] = {}
    for r in seg_rows:
        tech_by_day[r["day"]] = tech_by_day.get(r["day"], 0.0) + r["kwh"] * normal.get(r["segment_id"], 0.05)
    for t in trend:
        t["billed"] = billed.get(t["day"], 0.0)
        t["technical_loss"] = tech_by_day.get(t["day"], 0.0)
        t["unexplained"] = max(0.0, t["supplied"] - t["billed"] - t["technical_loss"])
    sup = sum(t["supplied"] for t in trend)
    bil = sum(t["billed"] for t in trend)
    unexplained = sum(t["unexplained"] for t in trend)
    zf3, zp3 = zone_filter(u)
    counts = {r["risk"]: r["n"] for r in rows(
        f"SELECT risk, COUNT(*) AS n FROM alerts WHERE status='open'{zf3} GROUP BY risk", zp3)}
    leaking = rows("SELECT ss.segment_id FROM segment_status ss JOIN segments s ON s.id=ss.segment_id "
                   f"WHERE ss.day=? AND ss.state=2{zf}", [day] + zp)
    return {
        "day": day, "period_days": len(trend), "supplied_kwh": sup, "billed_kwh": bil,
        "unexplained_kwh": unexplained, "unexplained_rupees": unexplained * TARIFF_AVG,
        "loss_share": (sup - bil) / sup if sup else 0.0, "open_alerts": counts,
        "lines_leaking_now": [r["segment_id"] for r in leaking], "trend": trend, "tariff_avg": TARIFF_AVG,
    }


# ---------------------------------------------------------------------- map
@app.get("/api/map")
def map_data(u: dict = Depends(staff)):
    day = current_day() or "0000-00-00"
    zf, zp = zone_filter(u)
    tfs = rows(f"SELECT id, lat, lon FROM transformers WHERE 1=1{zone_filter(u, 'id')[0]}", zone_filter(u, "id")[1])
    segs = rows(f"SELECT id, transformer_id, path FROM segments WHERE 1=1{zf}", zp)
    status = {r["segment_id"]: r for r in rows("SELECT * FROM segment_status WHERE day=?", (day,))} if day else {}
    for s in segs:
        s["path"] = json.loads(s["path"])
        st = status.get(s["id"])
        s["loss_ratio"] = st["loss_ratio"] if st else None
        s["state"] = st["state"] if st else 0
    last_score_day = con().execute("SELECT MAX(day) AS d FROM house_scores").fetchone()["d"]
    scores = {r["house_id"]: r for r in rows("SELECT house_id, risk, fused FROM house_scores WHERE day=?", (last_score_day,))}
    use7 = {r["house_id"]: r["avg"] for r in rows(
        "SELECT house_id, AVG(kwh) AS avg FROM readings WHERE day > date(?, '-7 day') GROUP BY house_id", (day,))} if day else {}
    houses = rows(f"SELECT id, segment_id, transformer_id, lat, lon FROM houses WHERE 1=1{zf}", zp)
    alerted = {r["house_id"] for r in rows("SELECT house_id FROM alerts WHERE kind='house_theft' AND status IN ('open','confirmed')")}
    for h in houses:
        sc = scores.get(h["id"])
        h["risk"] = display_risk(sc["risk"] if sc else "Low", h["id"] in alerted)
        h["score"] = sc["fused"] if sc else 0.0
        h["avg_kwh_7d"] = use7.get(h["id"])
    area = json.loads(get_kv(con(), "area", "{}"))
    return {"day": day, "area": area, "transformers": tfs, "segments": segs, "houses": houses,
            "legend": {"Low": "normal", "Medium": "watch", "High": "likely theft"}, "simulated_positions": True}


# ------------------------------------------------------------------- alerts
@app.get("/api/alerts")
def alerts(status: str = "open", risk: str | None = None, kind: str | None = None,
           page: int = 1, page_size: int = 20, u: dict = Depends(staff)):
    where, params = ["1=1"], []
    if status != "all":
        where.append("status = ?")
        params.append(status)
    if risk:
        where.append("risk = ?")
        params.append(risk)
    if kind:
        where.append("kind = ?")
        params.append(kind)
    zf, zp = zone_filter(u)
    sql = f"FROM alerts WHERE {' AND '.join(where)}{zf}"
    total = con().execute(f"SELECT COUNT(*) {sql}", params + zp).fetchone()[0]
    items = rows(f"SELECT * {sql} ORDER BY CASE risk WHEN 'High' THEN 0 WHEN 'Medium' THEN 1 ELSE 2 END, "
                 "score DESC LIMIT ? OFFSET ?", params + zp + [page_size, (page - 1) * page_size])
    for a in items:
        a["reasons"] = json.loads(a["reasons"] or "[]")
    return {"total": total, "page": page, "items": items}


@app.get("/api/alerts/{alert_id}")
def alert_detail(alert_id: int, u: dict = Depends(staff)):
    a = con().execute("SELECT * FROM alerts WHERE id=?", (alert_id,)).fetchone()
    if not a or (u["role"] == "inspector" and a["transformer_id"] != u["zone"]):
        raise HTTPException(404, "alert not found")
    a = dict(a)
    a["reasons"] = json.loads(a["reasons"] or "[]")
    a["feedback"] = rows("SELECT username, verdict, note, ts FROM feedback WHERE alert_id=?", (alert_id,))
    return a


class Feedback(BaseModel):
    verdict: str  # confirmed | false_alarm
    note: str = ""


@app.post("/api/alerts/{alert_id}/feedback")
def alert_feedback(alert_id: int, body: Feedback, u: dict = Depends(staff)):
    if body.verdict not in ("confirmed", "false_alarm"):
        raise HTTPException(400, "verdict must be confirmed or false_alarm")
    alert_detail(alert_id, u)
    con().execute("INSERT INTO feedback(alert_id, username, verdict, note, ts, day) VALUES (?,?,?,?,?,?)",
                  (alert_id, u["username"], body.verdict, body.note,
                   datetime.now(timezone.utc).isoformat(timespec="seconds"), current_day()))
    con().execute("UPDATE alerts SET status=? WHERE id=?", (body.verdict, alert_id))
    con().commit()
    return {"ok": True, "status": body.verdict}


def display_risk(weekly_risk: str, has_alert: bool) -> str:
    """What the screens show. 'Likely theft' (High) only once the persistence
    rule has raised an alert; a single high week shows as 'Watch'."""
    if has_alert:
        return "High"
    return "Medium" if weekly_risk in ("High", "Medium") else "Low"


# -------------------------------------------------------------- house detail
def house_series(house_id: str, days: int = 120) -> dict:
    day = current_day()
    seg = con().execute("SELECT segment_id FROM houses WHERE id=?", (house_id,)).fetchone()
    if not seg:
        raise HTTPException(404, "house not found")
    own = rows("SELECT day, kwh FROM readings WHERE house_id=? AND day > date(?, ?) ORDER BY day",
               (house_id, day, f"-{days} day"))
    peers = {r["day"]: r["med"] for r in rows(
        "SELECT day, AVG(kwh) AS med FROM readings WHERE house_id IN (SELECT id FROM houses WHERE segment_id=?) "
        "AND house_id != ? AND day > date(?, ?) GROUP BY day", (seg["segment_id"], house_id, day, f"-{days} day"))}
    # expected band: this house's own level in the 8 weeks before the window
    hist = [r["kwh"] for r in rows("SELECT kwh FROM readings WHERE house_id=? AND day <= date(?, ?) ORDER BY day DESC LIMIT 56",
                                   (house_id, day, f"-{days} day"))]
    lo = hi = None
    if len(hist) >= 14:
        hist.sort()
        lo, hi = hist[int(len(hist) * 0.1)], hist[int(len(hist) * 0.9)]
    for r in own:
        r["neighbours_avg"] = peers.get(r["day"])
        r["expected_low"], r["expected_high"] = lo, hi
    return {"segment_id": seg["segment_id"], "series": own}


@app.get("/api/houses/{house_id}")
def house(house_id: str, days: int = 120, u: dict = Depends(staff)):
    h = con().execute("SELECT * FROM houses WHERE id=?", (house_id,)).fetchone()
    if not h or (u["role"] == "inspector" and h["transformer_id"] != u["zone"]):
        raise HTTPException(404, "house not found")
    h = dict(h)
    h.pop("truth", None)  # ground truth is never shown in the app
    score = con().execute("SELECT * FROM house_scores WHERE house_id=? ORDER BY day DESC LIMIT 1", (house_id,)).fetchone()
    history = rows("SELECT day, fused, risk FROM house_scores WHERE house_id=? ORDER BY day", (house_id,))
    out = {**h, **house_series(house_id, days), "score_history": history,
           "alerts": rows("SELECT id, kind, risk, status, opened_day FROM alerts WHERE house_id=? OR "
                          "(house_id IS NULL AND segment_id=?) ORDER BY opened_day DESC", (house_id, h["segment_id"]))}
    if score:
        has_alert = any(a["kind"] == "house_theft" and a["status"] in ("open", "confirmed") for a in out["alerts"])
        out.update(risk=display_risk(score["risk"], has_alert), score=score["fused"], ml_prob=score["ml_prob"],
                   theft_group=score["theft_group"], reasons=json.loads(score["reasons"]))
    return out


# -------------------------------------------------------- model performance
@app.get("/api/model/performance")
def performance(u: dict = Depends(staff)):
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    fb = rows("SELECT a.kind, f.verdict, COUNT(*) AS n FROM feedback f JOIN alerts a ON a.id=f.alert_id GROUP BY a.kind, f.verdict")
    study = json.loads(FEEDBACK_STUDY.read_text()) if FEEDBACK_STUDY.exists() else None
    model = json.loads(get_kv(con(), "feedback_model", "null"))
    return {"offline": res, "inspector_feedback": fb, "feedback_study": study, "feedback_model": model}


@app.post("/api/model/retrain")
async def retrain(u: dict = Depends(admin)):
    """Retrain from inspector verdicts and re-score the weeks still to come."""
    return app.state.replay.retrain()  # same thread as the replay (shares its connection)


# ---------------------------------------------------------- notifications
@app.get("/api/notifications")
def notifications(unread_only: bool = False, u: dict = Depends(user)):
    q = "SELECT * FROM notifications WHERE username=?" + (" AND read=0" if unread_only else "") + " ORDER BY id DESC LIMIT 50"
    items = rows(q, (u["username"],))
    unread = con().execute("SELECT COUNT(*) FROM notifications WHERE username=? AND read=0", (u["username"],)).fetchone()[0]
    return {"unread": unread, "items": items}


@app.post("/api/notifications/read")
def notifications_read(u: dict = Depends(user)):
    con().execute("UPDATE notifications SET read=1 WHERE username=?", (u["username"],))
    con().commit()
    return {"ok": True}


# --------------------------------------------------------------------- tips
class Tip(BaseModel):
    description: str
    house_id: str | None = None
    lat: float | None = None
    lon: float | None = None


@app.post("/api/tips")
def tip(body: Tip, u: dict = Depends(user)):
    # stored without the reporter's name: tips are anonymous
    con().execute("INSERT INTO tips(reporter, house_id, description, lat, lon, ts) VALUES (?,?,?,?,?,?)",
                  (None, body.house_id, body.description[:1000], body.lat, body.lon,
                   datetime.now(timezone.utc).isoformat(timespec="seconds")))
    con().commit()
    return {"ok": True, "message": "Thank you. Your report is anonymous and goes to the inspection team."}


@app.get("/api/tips")
def tips(u: dict = Depends(staff)):
    return rows("SELECT id, house_id, description, lat, lon, ts FROM tips ORDER BY id DESC LIMIT 100")


# ------------------------------------------------------------ meter ingest
class Reading(BaseModel):
    meter_id: str
    kind: str  # house | feeder
    day: str
    kwh: float


@app.post("/api/ingest")
def ingest(readings: list[Reading], x_api_key: str = Header(default="")):
    """For real meters (ESP32) later: same storage as the simulator."""
    key = os.environ.get("PTD_INGEST_KEY")
    if not key or x_api_key != key:
        raise HTTPException(403, "ingest disabled or wrong key")
    for r in readings:
        table = "readings" if r.kind == "house" else "feeder_readings"
        con().execute(f"INSERT OR REPLACE INTO {table} VALUES (?,?,?)", (r.meter_id, r.day, r.kwh))
    con().commit()
    return {"stored": len(readings)}


# ----------------------------------------------------------------- consumer
def consumer(u: dict = Depends(user)) -> dict:
    if u["role"] != "consumer":
        raise HTTPException(403, "consumers only")
    return u


def _usage(house_id: str, days: int = 90) -> dict:
    data = house_series(house_id, days)
    s = data["series"]
    monthly = rows("SELECT substr(day,1,7) AS month, SUM(kwh) AS units FROM readings WHERE house_id=? "
                   "GROUP BY month ORDER BY month", (house_id,))
    tips = []
    if len(s) >= 28:
        recent = sum(r["kwh"] for r in s[-14:]) / 14
        before = sum(r["kwh"] for r in s[-28:-14]) / 14
        nb = [r["neighbours_avg"] for r in s[-28:] if r["neighbours_avg"]]
        nb_avg = sum(nb) / len(nb) if nb else None
        low_days = sorted(r["kwh"] for r in s[-28:])[:7]
        if before and recent > 1.15 * before:
            tips.append(SAVING_TIPS["rising"])
        if nb_avg and min(low_days) > 0.8 * nb_avg:
            tips.append(SAVING_TIPS["high_base"])
        wk = [r["kwh"] for r in s[-28:] if __import__("datetime").date.fromisoformat(r["day"]).weekday() >= 5]
        wd = [r["kwh"] for r in s[-28:] if __import__("datetime").date.fromisoformat(r["day"]).weekday() < 5]
        if wk and wd and sum(wk) / len(wk) > 1.3 * sum(wd) / len(wd):
            tips.append(SAVING_TIPS["weekend"])
        compare = (f"Over the last 4 weeks you used {recent:.1f} units/day; similar homes nearby used "
                   f"{nb_avg:.1f}.") if nb_avg else ""
    else:
        compare = ""
    tips.append(SAVING_TIPS["default"])
    return {**data, "monthly": monthly, "comparison": compare, "tips": tips}


def _bill(house_id: str, month: str | None) -> tuple[dict, object]:
    h = con().execute("SELECT * FROM houses WHERE id=?", (house_id,)).fetchone()
    day = current_day()
    if day is None:
        raise HTTPException(409, "no data yet")
    month = month or day[:7]
    r = con().execute("SELECT SUM(kwh) AS u, COUNT(*) AS n FROM readings WHERE house_id=? AND substr(day,1,7)=?",
                      (house_id, month)).fetchone()
    units, n = r["u"] or 0.0, r["n"]
    bill = compute_bill(units, h["sanctioned_kw"], month, h["gj_entitlement"], days_in_period=max(n, 1))
    out = {"month": month, "days_counted": n, "lines": bill.lines(), "status": bill.status, "notes": bill.notes,
           "units": units, "payable": bill.payable, "gross": bill.gross, "entitlement": bill.gruha_jyothi_entitlement}
    if month == day[:7]:
        import pandas as pd
        dim = pd.Period(month).days_in_month
        proj_units = units / max(n, 1) * dim
        pb = compute_bill(proj_units, h["sanctioned_kw"], month, h["gj_entitlement"])
        out["projection"] = {"units": proj_units, "payable": pb.payable, "status": pb.status}
    t = load_tariff()
    out["tariff"] = {"name": t["name"], "source": t["source"], "note": t["verify_note"]}
    out["payment_url"] = t["payment_url"]
    return out, bill


@app.get("/api/my/usage")
def my_usage(days: int = 90, u: dict = Depends(consumer)):
    return _usage(u["house_id"], days)


@app.get("/api/my/bill")
def my_bill(month: str | None = None, u: dict = Depends(consumer)):
    return _bill(u["house_id"], month)[0]


@app.get("/api/my/months")
def my_months(u: dict = Depends(consumer)):
    return [r["m"] for r in rows("SELECT DISTINCT substr(day,1,7) AS m FROM readings WHERE house_id=? ORDER BY m DESC",
                                 (u["house_id"],))]


def _pdf(data: bytes, name: str) -> Response:
    return Response(data, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/my/report.pdf")
def my_report(month: str | None = None, u: dict = Depends(consumer)):
    info, bill = _bill(u["house_id"], month)
    use = _usage(u["house_id"], 400)
    use["series"] = [r for r in use["series"] if r["day"].startswith(info["month"])]
    return _pdf(reports.consumer_report(u["house_id"], info["month"], use, bill),
                f"bill-{u['house_id']}-{info['month']}.pdf")


# ------------------------------------------------------------------ reports
@app.get("/api/reports/area.pdf")
def area_pdf(u: dict = Depends(admin)):
    ov = overview(30, u)
    if ov.get("day") is None:
        raise HTTPException(409, "no data yet")
    al = alerts("open", None, None, 1, 200, u)["items"]
    area = json.loads(get_kv(con(), "area", "{}")).get("area", "")
    return _pdf(reports.area_report(ov, al, area), f"area-report-{ov['day']}.pdf")


@app.get("/api/reports/house/{house_id}.pdf")
def house_pdf(house_id: str, u: dict = Depends(staff)):
    return _pdf(reports.house_report(house(house_id, 120, u)), f"house-{house_id}.pdf")


# ----------------------------------------------------------- static frontend
FRONTEND = ROOT / "frontend/dist"
if FRONTEND.exists():
    from fastapi.responses import FileResponse

    app.mount("/assets", StaticFiles(directory=FRONTEND / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        """Serve the React app; unknown paths fall back to index.html (client-side routes)."""
        if path.startswith("api/"):
            raise HTTPException(404, "not found")
        f = (FRONTEND / path).resolve()
        if path and f.is_file() and FRONTEND.resolve() in f.parents:
            return FileResponse(f)
        return FileResponse(FRONTEND / "index.html")
else:
    from fastapi.responses import HTMLResponse

    @app.get("/", include_in_schema=False)
    def not_built():
        return HTMLResponse("<h2>The API is running, but the dashboard has not been built yet.</h2>"
                            "<p>In a second terminal run: <code>cd frontend</code>, <code>npm install</code>, "
                            "<code>npm run build</code>, then restart this server and reload the page.</p>"
                            "<p>API docs: <a href='/docs'>/docs</a></p>")
