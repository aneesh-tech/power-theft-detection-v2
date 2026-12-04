import React, { useContext, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { LiveContext } from "../App.jsx";
import { api, downloadPdf, fmt } from "../api.js";
import { ScoreChart, UsageChart } from "../components/charts.jsx";
import { Card, Help, Kpi, Loading, RiskBadge } from "../components/ui.jsx";
import Verdict from "../components/Verdict.jsx";

export default function House() {
  const { id } = useParams();
  const { tick } = useContext(LiveContext);
  const [h, setH] = useState(null);
  const [alert, setAlert] = useState(null);
  const [err, setErr] = useState("");
  const load = () =>
    api(`/api/houses/${id}`)
      .then((d) => {
        setH(d);
        const own = d.alerts.find((a) => a.kind === "house_theft");
        if (own) api(`/api/alerts/${own.id}`).then(setAlert);
        else setAlert(null);
      })
      .catch((e) => setErr(e.message));
  useEffect(() => { load(); }, [id, tick]);
  if (!h) return <Loading error={err} />;
  const risk = h.risk || "Low";
  return (
    <div className="page">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <div>
          <h1>House {h.id}</h1>
          <p className="lead">Line {h.segment_id} · zone {h.transformer_id} · sanctioned load {h.sanctioned_kw} kW</p>
        </div>
        <button className="btn" onClick={() => downloadPdf(`/api/reports/house/${h.id}.pdf`, `house-${h.id}.pdf`)}>⬇ Investigation report (PDF)</button>
      </div>
      <div className="grid kpis">
        <div className="card kpi"><div className="label">Theft risk</div><div className="value"><RiskBadge risk={risk} /></div></div>
        <Kpi label="Risk score" value={h.score != null ? fmt.pct(h.score) : "-"} help="Combines the model's view of this home's pattern with whether its line is losing power." />
        <Kpi label="Looks like" value={h.theft_group || "-"} help="The most likely way of stealing, learnt from simulated examples. A hint for the inspector, not a fact." />
        <Kpi label="Line status" value={h.alerts.some((a) => a.kind === "segment_leak" && a.status === "open") ? "⚠ leaking" : "✓ balanced"} />
      </div>
      <div className="grid two" style={{ marginTop: 16 }}>
        <Card title="Why this house" explain="The strongest reasons behind the score, compared with a typical honest home.">
          {h.reasons?.length ? (
            <ul className="reasons">{h.reasons.map((r, i) => <li key={i}>{r.text}</li>)}</ul>
          ) : (
            <p>✓ No strong theft signals in the latest weekly check.</p>
          )}
        </Card>
        <Card title="Inspector verdict">
          {alert ? <Verdict alert={alert} onDone={load} /> : <p className="muted">No open alert for this house.</p>}
        </Card>
      </div>
      <div style={{ marginTop: 16 }}>
        <Card
          title="Daily use, last 120 days (units)"
          explain="Blue is this home's meter. Orange is the average of the other homes on the same line. The grey band is this home's own normal range from before."
          help="Theft usually shows as the blue line dropping below its grey band and away from the neighbours, and staying there. A short spike (guests, a function) is normal."
        >
          <UsageChart series={h.series} />
        </Card>
      </div>
      <div style={{ marginTop: 16 }}>
        <Card title="Risk score over time" explain="Checked once a week. Red dashed line: likely-theft level. Yellow dashed line: watch level. An alert needs the score to stay high, not just one bad week.">
          <ScoreChart history={h.score_history} />
        </Card>
      </div>
      <p style={{ marginTop: 16 }}><Link to="/alerts">← Back to alerts</Link></p>
    </div>
  );
}
