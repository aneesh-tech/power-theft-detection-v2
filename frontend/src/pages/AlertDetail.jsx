import React, { useEffect, useState } from "react";
import { Link, Navigate, useParams } from "react-router-dom";
import { api, fmt } from "../api.js";
import { Card, Loading, RiskBadge } from "../components/ui.jsx";
import Verdict from "../components/Verdict.jsx";

export default function AlertDetail() {
  const { id } = useParams();
  const [a, setA] = useState(null);
  const [err, setErr] = useState("");
  const load = () => api(`/api/alerts/${id}`).then(setA).catch((e) => setErr(e.message));
  useEffect(() => { load(); }, [id]);
  if (!a) return <Loading error={err} />;
  if (a.house_id) return <Navigate to={`/houses/${a.house_id}?alert=${a.id}`} replace />;
  return (
    <div className="page">
      <h1>{a.kind === "segment_leak" ? "Power going missing" : "Short-term leak"} on line {a.segment_id}</h1>
      <p className="lead">Zone {a.transformer_id} · since {fmt.date(a.opened_day)} · last seen {fmt.date(a.last_day)}</p>
      <div className="grid two">
        <Card title="What we see" right={<RiskBadge risk={a.risk} />}>
          <ul className="reasons">{a.reasons.map((r, i) => <li key={i}>{r.text}</li>)}</ul>
          <p className="muted">
            Houses on this line whose own meters look normal may still be involved: an illegal hook taken before the
            meter does not show on any house meter. Check the line and the houses at the top of its list.
          </p>
          <Link to={`/map`}>See it on the map →</Link>
        </Card>
        <Card title="Inspector verdict"><Verdict alert={a} onDone={load} /></Card>
      </div>
    </div>
  );
}
