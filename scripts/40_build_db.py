"""Step 4b: precompute the day-by-day replay and create the dashboard database.

Everything the replay reveals is computed causally: the score for day d uses
only readings up to day d (weekly ML scores on the data so far, the
energy-balance state learnt from past normal days).

Usage: python scripts/40_build_db.py [--db data/ptd.db]
Creates demo users (change the passwords for any real use):
  admin / admin123, inspector1..4 / inspect123 (one per transformer zone),
  consumer accounts c-<house id> / consumer123 for every house.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ptd.api.auth import hash_password  # noqa: E402
from ptd.api.db import connect, set_kv  # noqa: E402
from ptd.balance import fuse  # noqa: E402
from ptd.data.calendar import KA_FESTIVALS, calendar_features  # noqa: E402
from ptd.explain import Explainer, risk_level  # noqa: E402
from ptd.features import extract_features  # noqa: E402

PROC, MODELS = ROOT / "data/processed", ROOT / "models"
SIM = PROC / "sim"


ML_HIGH, ML_WEEKS, LEAK_WEEKS = 0.75, 4, 2


def alert_rule(scores: pd.DataFrame, state: pd.DataFrame, hseg: pd.Series, amber: float) -> pd.Series:
    """Causal house alert rule (each week uses only past weeks):

    A) the live model is very sure (probability >= 0.75) for 4 weekly scores in a row, or
    B) the house's line has a sustained leak in the last 2 weeks, the house is one of the
       2 most suspicious on that line, and it is at least Medium risk, for 2 weeks in a row.

    Tuned on the simulation: 24 alerts in a year for 120 houses, 7 of the 10 tamperers.
    """
    days = list(state.columns)
    sc = scores.copy()
    sc["di"] = sc.day.map(days.index)
    sc["seg"] = sc.house_id.map(hseg)
    sc["leak"] = [(state.loc[g].iloc[max(0, d - 13): d + 1] == 2).any() for g, d in zip(sc.seg, sc.di)]
    sc["rank"] = sc.groupby(["day", "seg"]).ml_prob.rank(ascending=False)
    a_cond = sc.ml_prob >= ML_HIGH
    b_cond = sc.leak & (sc["rank"] <= 2) & (sc.ml_prob >= amber)
    out = pd.Series(False, index=sc.index)
    for _, g in sc.sort_values("di").groupby("house_id"):
        ra = rb = 0
        for i in g.index:
            ra = ra + 1 if a_cond[i] else 0
            rb = rb + 1 if b_cond[i] else 0
            out[i] = ra >= ML_WEEKS or rb >= LEAK_WEEKS
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data/ptd.db"))
    args = ap.parse_args()

    houses = pd.read_parquet(SIM / "houses.parquet")
    reported = pd.read_parquet(SIM / "reported_kwh.parquet")
    state = pd.read_parquet(SIM / "leak_state.parquet")
    days = list(reported.columns)
    dates = pd.DatetimeIndex(pd.to_datetime(days))
    hseg = houses.set_index("house_id").segment_id

    model = XGBClassifier()
    model.load_model(MODELS / "live_xgb.json")  # trained on partial histories (scripts/12)
    cols = json.loads((MODELS / "live_xgb_features.json").read_text())
    typer = XGBClassifier()
    typer.load_model(MODELS / "theft_type_xgb.json")
    types = json.loads((MODELS / "theft_type_classes.json").read_text())
    groups = json.loads((MODELS / "theft_type_groups.json").read_text())
    pop = np.load(MODELS / "population_curve.npy")
    hol = calendar_features(dates, KA_FESTIVALS)["is_holiday"].to_numpy().astype(bool)

    # risk bands on the synthetic validation split (full-year histories)
    meta = pd.read_parquet(PROC / "synthetic_meta.parquet")
    Fv = pd.read_parquet(PROC / "features_synthetic.parquet")
    Fv.index = meta.index
    Fv["n_days"] = 364
    val = meta.split == "val"
    p, r, t = precision_recall_curve(meta.label[val], model.predict_proba(Fv[val][cols])[:, 1])
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    red = float(t[np.argmax(f1[:-1])])
    amber = min(float(t[np.argmin(np.abs(r[:-1] - 0.8))]), red * 0.999)
    honest_train = Fv[(meta.split == "train") & (meta.label == 0)]
    ex = Explainer(model, cols, honest_train)

    rows = []
    X = reported.to_numpy(float)
    for d in range(62, len(days), 7):  # first score after 9 weeks of data
        F = extract_features(X[:, : d + 1], dates[: d + 1], pop[: d + 1], hol[: d + 1])
        F.index = houses.house_id
        F["n_days"] = d + 1
        prob = pd.Series(model.predict_proba(F[cols])[:, 1], index=F.index)
        recent = state.iloc[:, max(0, d - 6): d + 1]
        leaking = set(recent.index[(recent == 2).any(axis=1)])
        fz = fuse(prob, hseg, leaking)
        risk = fz.fused.apply(lambda v: risk_level(v, amber, red))
        flagged = risk.index[risk != "Low"]
        reasons = dict(zip(flagged, ex.reasons(F.loc[flagged]))) if len(flagged) else {}
        tcols = json.loads((MODELS / "synthetic_xgb_features.json").read_text())
        tp = typer.predict(F.loc[flagged, tcols]) if len(flagged) else []
        tgroup = {h: groups[types[int(k)]] for h, k in zip(flagged, tp)}
        for h in F.index:
            rows.append({"house_id": h, "day": days[d], "ml_prob": float(prob[h]), "fused": float(fz.fused[h]),
                         "risk": risk[h], "theft_group": tgroup.get(h, ""), "reasons": json.dumps(reasons.get(h, []))})
    scores = pd.DataFrame(rows)
    scores["alert"] = alert_rule(scores, state, hseg, amber)
    scores.to_parquet(SIM / "score_schedule.parquet")

    db = Path(args.db)
    if db.exists():
        db.unlink()
    con = connect(db)
    for _, tf in pd.read_parquet(SIM / "transformers.parquet").iterrows():
        con.execute("INSERT INTO transformers VALUES (?,?,?)", (tf.transformer_id, tf.lat, tf.lon))
    for _, s in pd.read_parquet(SIM / "segments.parquet").iterrows():
        con.execute("INSERT INTO segments VALUES (?,?,?)", (s.segment_id, s.transformer_id, s.path))
    rng = np.random.default_rng(3)
    # Gruha Jyothi entitlement: baseline monthly average (first 60 days stand in for
    # the 2022-23 average) + 10%, capped at 200 units; ~10% of homes not enrolled
    true_kwh = pd.read_parquet(SIM / "true_kwh.parquet")
    for _, h in houses.iterrows():
        base = float(true_kwh.loc[h.house_id].iloc[:60].mean() * 30.4)
        if rng.random() < 0.1:
            ent = None  # not enrolled
        elif base < 1:
            ent = 53.0  # no usable history: new-connection entitlement
        else:
            ent = round(min(200.0, base * 1.10), 1)
        con.execute("INSERT INTO houses(id, segment_id, transformer_id, lat, lon, sanctioned_kw, truth, gj_entitlement)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    (h.house_id, h.segment_id, h.transformer_id, h.lat, h.lon, float(rng.choice([1, 2, 3, 4, 5])),
                     h.scenario, ent))
    con.execute("INSERT INTO users VALUES (?,?,?,?,?,?)", ("admin", hash_password("admin123"), "admin", "Admin", None, None))
    for i, tf in enumerate(sorted(houses.transformer_id.unique()), 1):
        con.execute("INSERT INTO users VALUES (?,?,?,?,?,?)",
                    (f"inspector{i}", hash_password("inspect123"), "inspector", f"Inspector {i} ({tf})", None, tf))
    pw = hash_password("consumer123")
    for h in houses.house_id:
        con.execute("INSERT INTO users VALUES (?,?,?,?,?,?)", (f"c-{h}", pw, "consumer", f"House {h}", h, None))
    set_kv(con, "day_index", -1)
    set_kv(con, "days", json.dumps(days))
    set_kv(con, "risk_bands", json.dumps({"amber": amber, "red": red}))
    set_kv(con, "area", (SIM / "meta.json").read_text())
    con.commit()
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # so the single .db file is complete and copyable
    con.close()
    print(f"db {db}: {len(houses)} houses, {len(days)} days, {len(scores)} score rows, bands amber {amber:.2f} red {red:.2f}")


if __name__ == "__main__":
    main()
