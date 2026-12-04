import React, { useContext, useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { LiveContext } from "../App.jsx";
import { api } from "../api.js";
import { UsageChart } from "../components/charts.jsx";
import { Card, Kpi, Loading } from "../components/ui.jsx";

export default function MyUsage() {
  const { tick } = useContext(LiveContext);
  const [u, setU] = useState(null);
  const [err, setErr] = useState("");
  useEffect(() => { api("/api/my/usage?days=60").then(setU).catch((e) => setErr(e.message)); }, [tick]);
  if (!u) return <Loading error={err} />;
  if (!u.series.length) return <div className="page"><p className="notice">No readings yet.</p></div>;
  const last7 = u.series.slice(-7).reduce((s, r) => s + r.kwh, 0);
  const nb7 = u.series.slice(-7).reduce((s, r) => s + (r.neighbours_avg || 0), 0);
  const thisMonth = u.monthly[u.monthly.length - 1];
  return (
    <div className="page">
      <h1>My electricity use</h1>
      <p className="lead">{u.comparison}</p>
      <div className="grid kpis">
        <Kpi label="Last 7 days" value={`${last7.toFixed(0)} units`} sub={nb7 ? `similar homes: ${nb7.toFixed(0)} units` : ""} />
        <Kpi label={`This month so far (${thisMonth?.month})`} value={`${(thisMonth?.units || 0).toFixed(0)} units`} />
        <Kpi label="Average per day" value={`${(last7 / 7).toFixed(1)} units`} help="1 unit = 1 kWh, e.g. a 1,000 W heater running for one hour." />
      </div>
      <div style={{ marginTop: 16 }}>
        <Card title="Daily use, last 60 days (units)" explain="Blue bars are your home. The orange line is the average of similar homes on your street.">
          <UsageChart series={u.series} bars ownName="Your home" />
        </Card>
      </div>
      <div className="grid two" style={{ marginTop: 16 }}>
        <Card title="Units per month">
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={u.monthly} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
              <CartesianGrid stroke="#e7e7e7" vertical={false} />
              <XAxis dataKey="month" tick={{ fontSize: 12, fill: "#666" }} tickLine={false} axisLine={{ stroke: "#e7e7e7" }} />
              <YAxis tick={{ fontSize: 12, fill: "#666" }} axisLine={false} tickLine={false} width={40} />
              <Tooltip formatter={(v) => [`${v.toFixed(0)} units`, "Used"]} cursor={{ fill: "rgba(0,0,0,0.04)" }} />
              <Bar dataKey="units" fill="#257de0" radius={[4, 4, 0, 0]} maxBarSize={28} />
            </BarChart>
          </ResponsiveContainer>
        </Card>
        <Card title="💡 Ways to save">
          <ul className="reasons">{u.tips.map((t, i) => <li key={i}>{t}</li>)}</ul>
        </Card>
      </div>
    </div>
  );
}
