import React, { useEffect, useState } from "react";
import { api } from "../api.js";
import { Card, Loading } from "../components/ui.jsx";

export default function Tips() {
  const [t, setT] = useState(null);
  useEffect(() => { api("/api/tips").then(setT); }, []);
  if (!t) return <Loading />;
  return (
    <div className="page">
      <h1>Public reports</h1>
      <p className="lead">Anonymous tips from households. Reporters' names are never stored.</p>
      <Card title={`${t.length} reports`}>
        <table className="list">
          <thead><tr><th>When</th><th>House (if given)</th><th>What they saw</th></tr></thead>
          <tbody>
            {t.map((x) => <tr key={x.id}><td>{x.ts.slice(0, 10)}</td><td>{x.house_id || "-"}</td><td>{x.description}</td></tr>)}
            {t.length === 0 && <tr><td colSpan={3} className="muted">No reports yet.</td></tr>}
          </tbody>
        </table>
      </Card>
    </div>
  );
}
