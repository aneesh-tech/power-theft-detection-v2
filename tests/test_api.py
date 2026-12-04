"""API smoke test on a fresh copy of the demo database (needs scripts 30 + 40 run first)."""
import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DB = ROOT / "data/ptd.db"
pytestmark = pytest.mark.skipif(not DB.exists(), reason="run scripts/30_simulate.py and 40_build_db.py first")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("db") / "ptd.db"
    shutil.copy(DB, tmp)
    os.environ["PTD_DB"] = str(tmp)
    import importlib

    import ptd.api.app as appmod
    importlib.reload(appmod)
    from fastapi.testclient import TestClient

    with TestClient(appmod.app) as c:
        yield c


def login(c, user, pw):
    r = c.post("/api/auth/login", json={"username": user, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_full_year_flow(client):
    adm = login(client, "admin", "admin123")
    assert client.post("/api/auth/login", json={"username": "admin", "password": "x"}).status_code == 401
    client.post("/api/sim/reset", headers=adm)
    r = client.post("/api/sim/step?days=364", headers=adm).json()
    assert r["day"] == "2026-11-01"
    kinds = {a["kind"] for a in r["new_alerts"]}
    assert {"segment_leak", "short_leak", "house_theft"} <= kinds

    ov = client.get("/api/overview", headers=adm).json()
    assert ov["supplied_kwh"] > ov["billed_kwh"] > 0
    m = client.get("/api/map", headers=adm).json()
    assert len(m["houses"]) == 120 and len(m["segments"]) == 12

    al = client.get("/api/alerts?status=all&kind=house_theft", headers=adm).json()
    assert al["total"] > 0 and al["items"][0]["reasons"]
    aid = al["items"][0]["id"]
    h = client.get(f"/api/houses/{al['items'][0]['house_id']}", headers=adm).json()
    assert "truth" not in h and h["series"] and h["reasons"]
    assert client.post(f"/api/alerts/{aid}/feedback", json={"verdict": "confirmed"}, headers=adm).json()["status"] == "confirmed"

    notes = client.get("/api/notifications", headers=adm).json()
    assert notes["unread"] > 0


def test_roles(client):
    insp = login(client, "inspector1", "inspect123")
    m = client.get("/api/map", headers=insp).json()
    assert {h["transformer_id"] for h in m["houses"]} == {"TF1"}
    cons = login(client, "c-TF1-S1-H01", "consumer123")
    assert client.get("/api/alerts", headers=cons).status_code == 403
    assert client.post("/api/sim/reset", headers=insp).status_code == 403
    assert client.post("/api/tips", json={"description": "wire on pole"}, headers=cons).json()["ok"]


def test_consumer_bill_and_reports(client):
    adm = login(client, "admin", "admin123")
    cons = login(client, "c-TF1-S1-H01", "consumer123")
    b = client.get("/api/my/bill?month=2026-06", headers=cons).json()
    assert b["units"] > 0 and b["status"] in {"fully_covered", "partly_covered", "above_cap", "not_enrolled"}
    assert b["payment_url"].startswith("https://")
    use = client.get("/api/my/usage", headers=cons).json()
    assert use["series"] and use["tips"]
    for url, hdr in [("/api/my/report.pdf?month=2026-06", cons), ("/api/reports/area.pdf", adm),
                     ("/api/reports/house/TF1-S1-H01.pdf", adm)]:
        r = client.get(url, headers=hdr)
        assert r.status_code == 200 and r.content[:4] == b"%PDF", url
    notes = client.get("/api/notifications", headers=cons).json()["items"]
    assert notes and not any("theft" in n["title"].lower() for n in notes)
    assert client.get("/api/reports/area.pdf", headers=cons).status_code == 403


def test_feedback_retrain(client):
    """Verdicts mid-year: too few -> no retrain; enough -> future weeks re-scored."""
    adm = login(client, "admin", "admin123")
    insp = login(client, "inspector1", "inspect123")
    assert client.post("/api/model/retrain", headers=insp).status_code == 403
    client.post("/api/sim/reset", headers=adm)
    r = client.post("/api/model/retrain", headers=adm).json()
    assert r["trained"] is False and "Need at least" in r["message"]
    # play to late summer, recording a verdict for every house alert from the hidden truth
    import sqlite3
    db = sqlite3.connect(os.environ["PTD_DB"])
    truth = dict(db.execute("SELECT id, truth FROM houses").fetchall())
    for _ in range(40):
        client.post("/api/sim/step?days=7", headers=adm)
        for a in client.get("/api/alerts?status=open&kind=house_theft", headers=adm).json()["items"]:
            v = "false_alarm" if truth[a["house_id"]] == "honest" else "confirmed"
            client.post(f"/api/alerts/{a['id']}/feedback", json={"verdict": v}, headers=adm)
        r = client.post("/api/model/retrain", headers=adm).json()
        if r["trained"]:
            break
    assert r["trained"], r
    assert 0 < r["feedback_weight"] <= 0.5
    perf = client.get("/api/model/performance", headers=adm).json()
    assert perf["feedback_model"]["verdicts"] == r["verdicts"]
    assert perf["feedback_study"]["strategies"]["feedback"]["thieves_found"] > 0
    # the rest of the year still plays, and reset goes back to the base model
    client.post("/api/sim/step?days=364", headers=adm)
    client.post("/api/sim/reset", headers=adm)
    assert client.get("/api/model/performance", headers=adm).json()["feedback_model"] is None
