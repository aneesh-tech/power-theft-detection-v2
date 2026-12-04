import React, { useContext, useEffect, useState } from "react";
import { LiveContext } from "../App.jsx";
import { api, downloadPdf, fmt, getSession } from "../api.js";
import { Card, Help, Kpi, Loading } from "../components/ui.jsx";

const STATUS = {
  fully_covered: ["✓", "Covered by Gruha Jyothi: the Government pays this bill.", "Low"],
  partly_covered: ["!", "Above your free limit: you pay for the extra units.", "Medium"],
  above_cap: ["⚠", "Above 200 units: the full bill is payable.", "High"],
  not_enrolled: ["ℹ", "Not enrolled in Gruha Jyothi: the full bill is payable.", "Medium"],
};

export default function MyBill() {
  const { tick } = useContext(LiveContext);
  const [months, setMonths] = useState([]);
  const [month, setMonth] = useState("");
  const [b, setB] = useState(null);
  const [err, setErr] = useState("");
  useEffect(() => { api("/api/my/months").then((m) => { setMonths(m); if (!month && m[0]) setMonth(m[0]); }).catch((e) => setErr(e.message)); }, [tick]);
  useEffect(() => { if (month) api(`/api/my/bill?month=${month}`).then(setB).catch((e) => setErr(e.message)); }, [month, tick]);
  if (!b) return <Loading error={err} />;
  const [icon, text, risk] = STATUS[b.status];
  const house = getSession().house_id;
  return (
    <div className="page">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <div>
          <h1>My bill</h1>
          <p className="lead">Estimate from the official BESCOM domestic tariff. Your official bill comes from BESCOM.</p>
        </div>
        <div className="row">
          <select value={month} onChange={(e) => setMonth(e.target.value)} aria-label="month">
            {months.map((m) => <option key={m}>{m}</option>)}
          </select>
          <button className="btn" onClick={() => downloadPdf(`/api/my/report.pdf?month=${month}`, `bill-${house}-${month}.pdf`)}>⬇ Download PDF</button>
          <a className="btn primary" href={b.payment_url} target="_blank" rel="noreferrer" style={{ textDecoration: "none" }}>Pay on BESCOM website ↗</a>
        </div>
      </div>
      <div className="grid kpis">
        <Kpi label="Units used" value={`${b.units.toFixed(0)}`} sub={`${b.days_counted} days counted`} />
        <Kpi label="Bill before scheme" value={fmt.rupees(b.gross)} />
        <Kpi label="You pay (estimate)" value={fmt.rupees(b.payable)} />
        <Kpi label="Free limit (Gruha Jyothi)" value={b.status === "not_enrolled" ? "not enrolled" : `${b.entitlement.toFixed(0)} units`}
          help="Your free limit is your past monthly average plus 10%, up to 200 units. Within it, the Government pays the bill." />
      </div>
      <p style={{ marginTop: 12 }}><span className={`badge ${risk}`}>{icon} {text}</span></p>
      {b.projection && (
        <p className="notice">
          At your current pace this month will reach about <b>{b.projection.units.toFixed(0)} units</b>, an estimated payment of{" "}
          <b>{fmt.rupees(b.projection.payable)}</b>. {b.projection.status === "fully_covered" ? "That is within your free limit." : ""}
        </p>
      )}
      <div className="grid two" style={{ marginTop: 16 }}>
        <Card title="Bill breakdown" help="Fixed charge depends on your sanctioned load (kW). Energy charge is per unit used.">
          <table className="list">
            <tbody>
              {b.lines.map(([k, v]) => (
                <tr key={k} style={k.startsWith("You pay") || k.startsWith("Total") ? { fontWeight: 700 } : {}}>
                  <td>{k}</td><td style={{ textAlign: "right" }}>{v < 0 ? "−" : ""}₹{Math.abs(v).toLocaleString("en-IN", { maximumFractionDigits: 2, minimumFractionDigits: 2 })}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
        <Card title="About this estimate">
          <p>{b.tariff.name}.</p>
          <p className="muted">{b.tariff.source}.</p>
          <p className="muted">{b.tariff.note}</p>
          {b.notes.map((n, i) => <p key={i}>{n}</p>)}
        </Card>
      </div>
    </div>
  );
}
