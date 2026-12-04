import React, { useContext, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { LiveContext } from "../App.jsx";
import { api, fmt } from "../api.js";
import { Help, Loading, RiskBadge } from "../components/ui.jsx";

const KIND = { house_theft: "House", segment_leak: "Line leak", short_leak: "Short leak" };

export default function Alerts() {
  const { tick } = useContext(LiveContext);
  const [status, setStatus] = useState("open");
  const [risk, setRisk] = useState("");
  const [kind, setKind] = useState("");
  const [page, setPage] = useState(1);
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const nav = useNavigate();
  useEffect(() => {
    const q = new URLSearchParams({ status, page, page_size: 15 });
    if (risk) q.set("risk", risk);
    if (kind) q.set("kind", kind);
    api(`/api/alerts?${q}`).then(setData).catch((e) => setErr(e.message));
  }, [status, risk, kind, page, tick]);
  if (!data) return <Loading error={err} />;
  const pages = Math.max(1, Math.ceil(data.total / 15));
  return (
    <div className="page">
      <h1>Alerts</h1>
      <p className="lead">
        The inspection list, most suspicious first. An alert is a reason to inspect, not proof of theft.{" "}
        <Help>House alerts need the pattern to last (4 weeks, or 2 weeks when the line is also leaking), so a party or festival never raises one. Short leaks are 1-3 day gaps, often a temporary hook for a function.</Help>
      </p>
      <div className="row" style={{ marginBottom: 12 }}>
        <select value={status} onChange={(e) => { setStatus(e.target.value); setPage(1); }}>
          <option value="open">Open</option>
          <option value="confirmed">Confirmed theft</option>
          <option value="false_alarm">False alarm</option>
          <option value="all">All</option>
        </select>
        <select value={risk} onChange={(e) => { setRisk(e.target.value); setPage(1); }}>
          <option value="">Any risk</option>
          <option value="High">⚠ Likely theft</option>
          <option value="Medium">! Watch</option>
          <option value="Low">✓ Low</option>
        </select>
        <select value={kind} onChange={(e) => { setKind(e.target.value); setPage(1); }}>
          <option value="">All types</option>
          <option value="house_theft">House</option>
          <option value="segment_leak">Line leak</option>
          <option value="short_leak">Short leak</option>
        </select>
        <span className="muted">{data.total} alerts</span>
      </div>
      <div className="card" style={{ overflowX: "auto" }}>
        <table className="list">
          <thead>
            <tr><th>Risk</th><th>Type</th><th>Where</th><th>Since</th><th>Looks like</th><th>Main reason</th><th>Status</th></tr>
          </thead>
          <tbody>
            {data.items.map((a) => (
              <tr key={a.id} className="clickable" onClick={() => nav(`/alerts/${a.id}`)}>
                <td><RiskBadge risk={a.risk} /></td>
                <td>{KIND[a.kind]}</td>
                <td><b>{a.house_id || a.segment_id}</b><div className="muted">zone {a.transformer_id}</div></td>
                <td>{fmt.date(a.opened_day)}</td>
                <td>{a.theft_group || "-"}</td>
                <td style={{ maxWidth: 380 }}>{a.reasons[0]?.text}</td>
                <td>{a.status.replace("_", " ")}</td>
              </tr>
            ))}
            {data.items.length === 0 && <tr><td colSpan={7} className="muted">Nothing here.</td></tr>}
          </tbody>
        </table>
        <div className="row" style={{ marginTop: 10 }}>
          <button className="btn" disabled={page <= 1} onClick={() => setPage(page - 1)}>← Previous</button>
          <span className="muted">Page {page} of {pages}</span>
          <button className="btn" disabled={page >= pages} onClick={() => setPage(page + 1)}>Next →</button>
        </div>
      </div>
    </div>
  );
}
