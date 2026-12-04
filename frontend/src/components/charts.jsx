import React from "react";
import {
  Area, Bar, CartesianGrid, ComposedChart, Legend, Line, ReferenceArea, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { fmt } from "../api.js";

const AXIS = { fontSize: 12, fill: "#666666" };
const S1 = "#257de0";
const S2 = "#f47230";

function Tip({ active, payload, label, unit = "units" }) {
  if (!active || !payload?.length) return null;
  return (
    <div style={{ background: "#fff", border: "1px solid #e3e5e8", borderRadius: 8, padding: "8px 10px", fontSize: 13 }}>
      <div style={{ fontWeight: 600, marginBottom: 4 }}>{fmt.date(label)}</div>
      {payload
        .filter((p) => p.value != null && p.dataKey !== "band")
        .map((p) => (
          <div key={p.dataKey} style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <span className="swatch-line" style={{ background: p.color }} />
            <span style={{ color: "#666" }}>{p.name}:</span>
            <b>{typeof p.value === "number" ? `${p.value.toFixed(1)} ${unit}` : p.value}</b>
          </div>
        ))}
    </div>
  );
}

const grid = <CartesianGrid stroke="#e7e7e7" vertical={false} />;
const xaxis = <XAxis dataKey="day" tickFormatter={fmt.short} tick={AXIS} minTickGap={28} axisLine={{ stroke: "#e7e7e7" }} tickLine={false} />;
const legend = <Legend iconType="plainline" wrapperStyle={{ fontSize: 13 }} formatter={(v) => <span style={{ color: "#444" }}>{v}</span>} />;

export function SupplyChart({ trend }) {
  return (
    <ResponsiveContainer width="100%" height={260}>
      <ComposedChart data={trend} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
        {grid}
        {xaxis}
        <YAxis tick={AXIS} axisLine={false} tickLine={false} width={48} />
        <Tooltip content={<Tip />} cursor={{ stroke: "#999", strokeDasharray: "3 3" }} />
        {legend}
        <Line type="linear" dataKey="supplied" name="Energy sent into the area" stroke={S1} strokeWidth={2} dot={false} />
        <Line type="linear" dataKey="billed" name="Energy billed to homes" stroke={S2} strokeWidth={2} dot={false} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

export function LossBars({ trend }) {
  return (
    <ResponsiveContainer width="100%" height={220}>
      <ComposedChart data={trend} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
        {grid}
        {xaxis}
        <YAxis tick={AXIS} axisLine={false} tickLine={false} width={48} />
        <Tooltip content={<Tip />} cursor={{ fill: "rgba(0,0,0,0.04)" }} />
        <Bar dataKey="unexplained" name="Missing energy" fill={S1} radius={[4, 4, 0, 0]} maxBarSize={14} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

export function UsageChart({ series, bars = false, ownName = "Meter reading", height = 280 }) {
  const lo = series[0]?.expected_low;
  const hi = series[0]?.expected_high;
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={series} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
        {grid}
        {xaxis}
        <YAxis tick={AXIS} axisLine={false} tickLine={false} width={40} />
        {lo != null && <ReferenceArea y1={lo} y2={hi} fill="#d9dde3" fillOpacity={0.45} ifOverflow="extendDomain" />}
        <Tooltip content={<Tip />} cursor={{ stroke: "#999", strokeDasharray: "3 3" }} />
        {legend}
        {bars ? (
          <Bar dataKey="kwh" name={ownName} fill={S1} radius={[4, 4, 0, 0]} maxBarSize={12} />
        ) : (
          <Line type="linear" dataKey="kwh" name={ownName} stroke={S1} strokeWidth={2} dot={false} />
        )}
        <Line type="linear" dataKey="neighbours_avg" name="Neighbours' average" stroke={S2} strokeWidth={2} dot={false} />
        {lo != null && <Area dataKey="band" name="This home's normal range (grey band)" fill="#d9dde3" stroke="none" legendType="rect" />}
      </ComposedChart>
    </ResponsiveContainer>
  );
}

export function ScoreChart({ history, amber = 0.48, red = 0.6 }) {
  const data = history.map((h) => ({ day: h.day, score: h.fused }));
  return (
    <ResponsiveContainer width="100%" height={170}>
      <ComposedChart data={data} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
        {grid}
        {xaxis}
        <YAxis domain={[0, 1]} tickFormatter={(v) => `${v * 100}%`} tick={AXIS} axisLine={false} tickLine={false} width={44} />
        <ReferenceLine y={red} stroke="#dc3c3d" strokeDasharray="4 4" />
        <ReferenceLine y={amber} stroke="#fbb315" strokeDasharray="4 4" />
        <Tooltip formatter={(v) => `${Math.round(v * 100)}%`} labelFormatter={fmt.date} />
        <Line type="linear" dataKey="score" name="Theft risk score" stroke={S1} strokeWidth={2} dot={{ r: 3 }} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

// Thieves found so far, by inspection round (feedback study on real data)
export function FeedbackChart({ study }) {
  const order = [
    ["feedback", "With inspector feedback", S1, undefined],
    ["synth_static", "Same model, no feedback", S2, undefined],
    ["iforest_static", "Old project", "#8a8f98", "5 4"],
  ];
  const k = study.k;
  const data = study.strategies.feedback.per_round.map((_, i) => {
    const row = { round: i + 1 };
    for (const [name] of order) {
      row[name] = Math.round(study.strategies[name].per_round.slice(0, i + 1).reduce((s, r) => s + r.hit_rate * k, 0));
    }
    return row;
  });
  const RoundTip = ({ active, payload, label }) => {
    if (!active || !payload?.length) return null;
    return (
      <div style={{ background: "#fff", border: "1px solid #e3e5e8", borderRadius: 8, padding: "8px 10px", fontSize: 13 }}>
        <div style={{ fontWeight: 600, marginBottom: 4 }}>After round {label} ({(label * k).toLocaleString()} visits)</div>
        {payload.map((p) => (
          <div key={p.dataKey} style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <span className="swatch-line" style={{ background: p.color }} />
            <span style={{ color: "#666" }}>{p.name}:</span>
            <b>{p.value} thieves found</b>
          </div>
        ))}
      </div>
    );
  };
  return (
    <ResponsiveContainer width="100%" height={260}>
      <ComposedChart data={data} margin={{ top: 8, right: 16, left: 0, bottom: 16 }}>
        {grid}
        <XAxis dataKey="round" tick={AXIS} axisLine={{ stroke: "#e7e7e7" }} tickLine={false}
          label={{ value: `Inspection round (${k} visits each)`, position: "insideBottom", offset: -8, fontSize: 12, fill: "#666" }} />
        <YAxis tick={AXIS} axisLine={false} tickLine={false} width={48} />
        <Tooltip content={<RoundTip />} cursor={{ stroke: "#999", strokeDasharray: "3 3" }} />
        <Legend iconType="plainline" verticalAlign="top" wrapperStyle={{ fontSize: 13, paddingBottom: 6 }} formatter={(v) => <span style={{ color: "#444" }}>{v}</span>} />
        {order.map(([name, label, color, dash]) => (
          <Line key={name} type="linear" dataKey={name} name={label} stroke={color} strokeWidth={2} strokeDasharray={dash}
            dot={{ r: 4, strokeWidth: 2, stroke: "#fff", fill: color }} activeDot={{ r: 6 }} />
        ))}
      </ComposedChart>
    </ResponsiveContainer>
  );
}

// Honest homes wrongly flagged, by household size
export function SizeChart({ check }) {
  const data = Object.keys(check.with_size.by_size).map((b) => ({
    band: b,
    with_size: +(check.with_size.by_size[b].false_alarm_rate * 100).toFixed(1),
    size_neutral: +(check.size_neutral.by_size[b].false_alarm_rate * 100).toFixed(1),
  }));
  const SizeTip = ({ active, payload, label }) => {
    if (!active || !payload?.length) return null;
    return (
      <div style={{ background: "#fff", border: "1px solid #e3e5e8", borderRadius: 8, padding: "8px 10px", fontSize: 13 }}>
        <div style={{ fontWeight: 600, marginBottom: 4 }}>{label} households</div>
        {payload.map((p) => (
          <div key={p.dataKey} style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <span className="swatch-line" style={{ background: p.color }} />
            <span style={{ color: "#666" }}>{p.name}:</span>
            <b>{p.value}% of honest homes flagged</b>
          </div>
        ))}
      </div>
    );
  };
  return (
    <ResponsiveContainer width="100%" height={260}>
      <ComposedChart data={data} margin={{ top: 8, right: 16, left: 0, bottom: 0 }} barGap={2}>
        {grid}
        <XAxis dataKey="band" tick={AXIS} axisLine={{ stroke: "#e7e7e7" }} tickLine={false} interval={0} />
        <YAxis tick={AXIS} axisLine={false} tickLine={false} width={48} unit="%" />
        <Tooltip content={<SizeTip />} cursor={{ fill: "rgba(0,0,0,0.04)" }} />
        <Legend verticalAlign="top" wrapperStyle={{ fontSize: 13, paddingBottom: 6 }} formatter={(v) => <span style={{ color: "#444" }}>{v}</span>} />
        <Bar dataKey="with_size" name="Model that uses household size" fill={S2} radius={[4, 4, 0, 0]} maxBarSize={28} />
        <Bar dataKey="size_neutral" name="Size-neutral model (used here)" fill={S1} radius={[4, 4, 0, 0]} maxBarSize={28} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
