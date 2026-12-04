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
const legend = <Legend iconType="plainline" wrapperStyle={{ fontSize: 13, color: "#666" }} />;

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
        <ReferenceLine y={red} stroke="#dc3c3d" strokeDasharray="4 4" label={{ value: "likely theft", fill: "#666", fontSize: 11, position: "insideTopLeft" }} />
        <ReferenceLine y={amber} stroke="#fbb315" strokeDasharray="4 4" label={{ value: "watch", fill: "#666", fontSize: 11, position: "insideBottomLeft" }} />
        <Tooltip formatter={(v) => `${Math.round(v * 100)}%`} labelFormatter={fmt.date} />
        <Line type="linear" dataKey="score" name="Theft risk score" stroke={S1} strokeWidth={2} dot={{ r: 3 }} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
