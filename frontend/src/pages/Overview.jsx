import React, { useContext, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { LiveContext } from "../App.jsx";
import { api, downloadPdf, fmt, getSession } from "../api.js";
import { LossBars, SupplyChart } from "../components/charts.jsx";
import { Card, Kpi, Loading, RiskBadge } from "../components/ui.jsx";

export default function Overview() {
  const { tick } = useContext(LiveContext);
  const [ov, setOv] = useState(null);
  const [top, setTop] = useState([]);
  const [err, setErr] = useState("");
  useEffect(() => {
    api("/api/overview").then(setOv).catch((e) => setErr(e.message));
    api("/api/alerts?page_size=5").then((r) => setTop(r.items)).catch(() => {});
  }, [tick]);
  if (!ov) return <Loading error={err} />;
  if (!ov.day)
    return (
      <div className="page">
        <h1>Overview</h1>
        <p className="notice">No readings yet. {getSession().role === "admin" ? "Press ▶ Play at the top to start the replay of the simulated year." : "Waiting for the admin to start the replay."}</p>
      </div>
    );
  const admin = getSession().role === "admin";
  return (
    <div className="page">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <div>
          <h1>Overview</h1>
          <p className="lead">Last {ov.period_days} days, up to {fmt.date(ov.day)}.</p>
        </div>
        {admin && <button className="btn" onClick={() => downloadPdf("/api/reports/area.pdf", `area-report-${ov.day}.pdf`)}>⬇ Download area report (PDF)</button>}
      </div>
      <div className="grid kpis">
        <Kpi label="Energy sent into the area" value={fmt.units(ov.supplied_kwh)} help="Measured by the meters at the start of each line (at the transformer)." />
        <Kpi label="Energy billed to homes" value={fmt.units(ov.billed_kwh)} sub={`${fmt.pct(1 - ov.loss_share)} of what was sent`} />
        <Kpi label="Missing energy" value={fmt.units(ov.unexplained_kwh)} sub="beyond normal line losses" help="Every line loses a few percent as heat. This is only the energy missing on top of that, which is where theft shows up." />
        <Kpi label="Estimated money lost" value={fmt.rupees(ov.unexplained_rupees)} sub={`at about ₹${ov.tariff_avg}/unit`} />
      </div>
      <div className="grid two" style={{ marginTop: 16 }}>
        <Card title="Energy sent vs billed" explain="When the orange line drops below the blue line by more than usual, power is going missing.">
          <SupplyChart trend={ov.trend} />
        </Card>
        <Card title="Missing energy per day (units)" explain="Energy not reaching any meter, after allowing for normal line losses.">
          <LossBars trend={ov.trend} />
        </Card>
      </div>
      <div className="grid two" style={{ marginTop: 16 }}>
        <Card title="Lines with power going missing now" help="A line is flagged when its gap stays high on at least 5 of the last 7 days, so a one-off spike never triggers it.">
          {ov.lines_leaking_now.length === 0 ? (
            <p>✓ All lines are balanced today.</p>
          ) : (
            <div className="row">{ov.lines_leaking_now.map((s) => <span key={s} className="badge High">⚠ {s}</span>)}</div>
          )}
          <p className="muted" style={{ marginTop: 10 }}>
            Open alerts: {Object.entries(ov.open_alerts).map(([k, v]) => `${v} ${k === "High" ? "likely theft" : k === "Medium" ? "watch" : "low"}`).join(", ") || "none"}
          </p>
        </Card>
        <Card title="Inspect first" right={<Link to="/alerts">All alerts →</Link>}>
          <table className="list">
            <tbody>
              {top.map((a) => (
                <tr key={a.id} className="clickable" onClick={() => (location.href = `/alerts/${a.id}`)}>
                  <td><RiskBadge risk={a.risk} /></td>
                  <td><b>{a.house_id ? `House ${a.house_id}` : `Line ${a.segment_id}`}</b><div className="muted">{a.reasons[0]?.text}</div></td>
                </tr>
              ))}
              {top.length === 0 && <tr><td className="muted">No open alerts.</td></tr>}
            </tbody>
          </table>
        </Card>
      </div>
    </div>
  );
}
