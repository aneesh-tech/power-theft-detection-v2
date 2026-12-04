import React, { useEffect, useState } from "react";
import { api, getSession } from "../api.js";
import { Card, Help, Loading } from "../components/ui.jsx";
import { FeedbackChart, SizeChart } from "../components/charts.jsx";

const NAMES = { iforest_raw: "Old project (Isolation Forest)", xgb: "New model (XGBoost)", xgb_missing: "XGBoost + missing-data feature", cnn: "Deep model (CNN)", ensemble: "XGBoost + CNN" };

function MetricTable({ res }) {
  return (
    <table className="list">
      <thead>
        <tr>
          <th>Model</th>
          <th>Ranking quality (AUC) <Help>1.0 is perfect, 0.5 is random guessing.</Help></th>
          <th>Top-100 hit rate <Help>How good the 100 most suspicious customers are (MAP@100).</Help></th>
          <th>Thieves caught</th>
          <th>Alerts that were right</th>
          <th>Honest homes flagged</th>
        </tr>
      </thead>
      <tbody>
        {Object.entries(res).map(([k, r]) => (
          <tr key={k} style={k === "iforest_raw" ? { color: "#666" } : {}}>
            <td><b>{NAMES[k] || k}</b></td>
            <td>{r.auc.toFixed(2)}</td>
            <td>{Math.round(r["map@100"] * 100)}%</td>
            <td>{Math.round(r.recall * 100)}%</td>
            <td>{Math.round(r.precision * 100)}%</td>
            <td>{Math.round(r.false_positive_rate * 100)}%</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function Performance() {
  const [d, setD] = useState(null);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");
  const load = () => api("/api/model/performance").then(setD).catch((e) => setErr(e.message));
  useEffect(() => { load(); }, []);
  if (!d) return <Loading error={err} />;
  const isAdmin = getSession()?.role === "admin";
  const retrain = async () => {
    setBusy(true);
    setMsg("");
    try {
      const r = await api("/api/model/retrain", { method: "POST" });
      setMsg(r.message);
      load();
    } catch (e) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };
  const st = d.feedback_study;
  const fm = d.feedback_model;
  const b = d.offline.synthetic_breakdown || {};
  const fb = d.inspector_feedback;
  const conf = fb.filter((x) => x.verdict === "confirmed").reduce((s, x) => s + x.n, 0);
  const fa = fb.filter((x) => x.verdict === "false_alarm").reduce((s, x) => s + x.n, 0);
  return (
    <div className="page">
      <h1>Model performance</h1>
      <p className="lead">How well the models work, measured on customers they never saw during training.</p>
      <Card title="On real theft cases (SGCC dataset, 6,273 customers, 520 thieves)">
        <div style={{ overflowX: "auto" }}><MetricTable res={d.offline.real_sgcc} /></div>
      </Card>
      <div className="grid two" style={{ marginTop: 16 }}>
        <Card title="Parties and vacations are not theft" explain="Share of honest homes wrongly flagged, by what happened at the home (simulated test set).">
          <table className="list">
            <thead><tr><th>Model</th><th>Had a party</th><th>On vacation</th><th>Nothing special</th></tr></thead>
            <tbody>
              {Object.entries(b).map(([k, v]) => (
                <tr key={k}><td>{NAMES[k] || k}</td><td>{Math.round(v.false_alarm_party * 100)}%</td><td>{Math.round(v.false_alarm_vacation * 100)}%</td><td>{Math.round(v.false_alarm_no_event * 100)}%</td></tr>
              ))}
            </tbody>
          </table>
        </Card>
        <Card title="Inspector feedback so far" explain="Every Confirm / False alarm verdict is saved. A home found OK is not alerted again for 13 weeks unless its score jumps.">
          <p style={{ fontSize: 18 }}>✔ {conf} confirmed · ✖ {fa} false alarms</p>
          <p className="muted">{conf + fa > 0 ? `${Math.round((conf / (conf + fa)) * 100)}% of inspected alerts were real theft.` : "No verdicts yet."}</p>
          {fm ? (
            <p>
              <b>Model retrained</b> on {fm.verdicts} house verdicts ({fm.confirmed} confirmed, {fm.false_alarm} false alarms)
              {fm.trained_on_day ? ` on ${fm.trained_on_day}` : ""}. Verdicts now have a {Math.round(fm.feedback_weight * 100)}% say in
              each score; the rest still comes from the base model.
            </p>
          ) : (
            <p className="muted">Not retrained yet. Retraining needs at least 10 house verdicts, with 3 confirmed and 3 false alarms.</p>
          )}
          {isAdmin && (
            <button className="btn primary" disabled={busy} onClick={retrain}>{busy ? "Retraining…" : "Retrain from verdicts"}</button>
          )}
          {msg && <p className="muted" style={{ marginTop: 8 }}>{msg}</p>}
        </Card>
      </div>
      {st && (
        <div className="grid two" style={{ marginTop: 16 }}>
          <Card title="The model learns from inspectors"
            explain={`Field trial on real meters: inspectors make ${st.k} visits a round, and after each round the model learns from what they found. With feedback they found ${Math.round(st.strategies.feedback.thieves_found)} thieves in ${(st.k * st.rounds).toLocaleString()} visits, against ${Math.round(st.strategies.synth_static.thieves_found)} without it.`}>
            <FeedbackChart study={st} />
          </Card>
          <Card title="Fair to big households"
            explain={`Big homes use more power, which is not theft. A model that looks at household size wrongly flagged ${Math.round(st.size_check.with_size.by_size["largest 20%"].false_alarm_rate * 100)}% of the biggest honest homes. This dashboard uses the size-neutral model, which halves that.`}>
            <SizeChart check={st.size_check} />
          </Card>
        </div>
      )}
    </div>
  );
}
