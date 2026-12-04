import React, { useContext, useEffect, useState } from "react";
import { Circle, CircleMarker, MapContainer, Polyline, Popup, TileLayer, Tooltip } from "react-leaflet";
import { Link } from "react-router-dom";
import { LiveContext } from "../App.jsx";
import { api, fmt } from "../api.js";
import { Card, Help, Loading, RISK_HEX, RiskBadge } from "../components/ui.jsx";

// sequential blue ramp (light -> dark) for consumption
const BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
const LINE = { 0: "#0aac23", 1: "#fbb315", 2: "#dc3c3d" };
const LINE_WORD = { 0: "balanced", 1: "gap today", 2: "power going missing" };

function consumptionColor(v, max) {
  if (v == null) return "#bbb";
  const i = Math.min(BLUES.length - 1, Math.floor((v / Math.max(max, 1e-6)) * BLUES.length));
  return BLUES[i];
}

function Tree({ data }) {
  return (
    <div className="tree">
      <ul>
        {data.transformers.map((t) => (
          <li key={t.id}>
            🔌 <b>Transformer {t.id}</b>
            <ul>
              {data.segments.filter((s) => s.transformer_id === t.id).map((s) => (
                <li key={s.id}>
                  <span className="dot" style={{ background: LINE[s.state] }} /> Line {s.id}: {LINE_WORD[s.state]}
                  {s.loss_ratio != null && <span className="muted"> ({fmt.pct(s.loss_ratio)} unbilled)</span>}
                  <ul>
                    {data.houses.filter((h) => h.segment_id === s.id).map((h) => (
                      <li key={h.id} style={{ display: "inline-block", marginRight: 10 }}>
                        <Link to={`/houses/${h.id}`} title={`House ${h.id}`}>
                          <span className="dot" style={{ background: RISK_HEX[h.risk] }} /> {h.id.split("-").pop()}
                        </Link>
                      </li>
                    ))}
                  </ul>
                </li>
              ))}
            </ul>
          </li>
        ))}
      </ul>
    </div>
  );
}

export default function MapPage() {
  const { tick } = useContext(LiveContext);
  const [data, setData] = useState(null);
  const [layer, setLayer] = useState("risk");
  const [view, setView] = useState("map");
  const [err, setErr] = useState("");
  useEffect(() => {
    api("/api/map").then(setData).catch((e) => setErr(e.message));
  }, [tick]);
  if (!data) return <Loading error={err} />;
  const center = data.area.center || [12.9352, 77.695];
  const maxUse = Math.max(...data.houses.map((h) => h.avg_kwh_7d || 0));
  return (
    <div className="page">
      <h1>Area map</h1>
      <p className="lead">
        {data.area.area}. Data up to {fmt.date(data.day)}.{" "}
        <b>Transformer, line and house positions are simulated</b> on a real street map.
      </p>
      <div className="row" style={{ marginBottom: 10 }}>
        <div className="row" role="radiogroup" aria-label="map layer">
          {[["risk", "Theft risk"], ["use", "Consumption"], ["loss", "Missing energy heatmap"]].map(([k, l]) => (
            <button key={k} className={`btn ${layer === k ? "primary" : ""}`} onClick={() => setLayer(k)}>{l}</button>
          ))}
        </div>
        <div className="spacer" />
        <button className="btn" onClick={() => setView(view === "map" ? "tree" : "map")}>{view === "map" ? "🌳 Tree view" : "🗺 Map view"}</button>
      </div>
      {view === "tree" ? (
        <Card title="Network tree" explain="Transformer → lines → houses. Same colours as the map."><Tree data={data} /></Card>
      ) : (
        <div className="card" style={{ padding: 0 }}>
          <MapContainer center={center} zoom={16} className="map" scrollWheelZoom>
            <TileLayer attribution='&copy; OpenStreetMap contributors' url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
            {data.segments.map((s) => (
              <Polyline key={s.id} positions={s.path} pathOptions={{ color: LINE[s.state], weight: s.state === 2 ? 8 : 5, dashArray: s.state === 2 ? "10 6" : null }}>
                <Tooltip sticky>
                  Line {s.id}: {LINE_WORD[s.state]}
                  {s.loss_ratio != null && ` · ${fmt.pct(s.loss_ratio)} of energy unbilled`}
                </Tooltip>
              </Polyline>
            ))}
            {layer === "loss" &&
              data.segments.filter((s) => s.loss_ratio != null).map((s) => {
                const mid = s.path[Math.floor(s.path.length / 2)];
                const excess = Math.max(0, s.loss_ratio - 0.06);
                return excess > 0.01 ? (
                  <Circle key={"h" + s.id} center={mid} radius={40 + excess * 900} pathOptions={{ color: "#dc3c3d", fillColor: "#dc3c3d", fillOpacity: Math.min(0.55, 0.15 + excess * 2), weight: 0 }} />
                ) : null;
              })}
            {data.transformers.map((t) => (
              <CircleMarker key={t.id} center={[t.lat, t.lon]} radius={10} pathOptions={{ color: "#191919", fillColor: "#fff", fillOpacity: 1, weight: 3 }}>
                <Tooltip>Transformer {t.id}</Tooltip>
              </CircleMarker>
            ))}
            {layer !== "loss" &&
              data.houses.map((h) => (
                <CircleMarker
                  key={h.id}
                  center={[h.lat, h.lon]}
                  radius={h.risk === "High" ? 7 : 5}
                  pathOptions={{ color: "#fff", weight: 2, fillOpacity: 0.95, fillColor: layer === "risk" ? RISK_HEX[h.risk] : consumptionColor(h.avg_kwh_7d, maxUse) }}
                >
                  <Popup>
                    <b>House {h.id}</b>
                    <div style={{ margin: "6px 0" }}><RiskBadge risk={h.risk} /></div>
                    <div>Average use, last 7 days: {h.avg_kwh_7d != null ? `${h.avg_kwh_7d.toFixed(1)} units/day` : "-"}</div>
                    <Link to={`/houses/${h.id}`}>Open house details →</Link>
                  </Popup>
                </CircleMarker>
              ))}
          </MapContainer>
        </div>
      )}
      <div className="card" style={{ marginTop: 12 }}>
        <div className="legend">
          <b style={{ color: "#191919" }}>Legend</b>
          <span><span className="swatch-line" style={{ background: LINE[0], height: 4 }} /> line balanced</span>
          <span><span className="swatch-line" style={{ background: LINE[1], height: 4 }} /> gap today</span>
          <span><span className="swatch-line" style={{ background: LINE[2], height: 5 }} /> - - power going missing (5+ days)</span>
          {layer === "risk" && (
            <>
              <span><span className="dot" style={{ background: RISK_HEX.Low }} /> ✓ normal</span>
              <span><span className="dot" style={{ background: RISK_HEX.Medium }} /> ! watch (high score this week)</span>
              <span><span className="dot" style={{ background: RISK_HEX.High }} /> ⚠ likely theft: alert raised (bigger dot)</span>
            </>
          )}
          {layer === "use" && (
            <span>
              {BLUES.map((c) => <span key={c} className="dot" style={{ background: c, borderRadius: 2 }} />)} low → high use (last 7 days)
            </span>
          )}
          {layer === "loss" && <span><span className="dot" style={{ background: "#dc3c3d", opacity: 0.5, width: 16, height: 16 }} /> bigger, darker circle = more missing energy</span>}
          <span>⚪ transformer</span>
          <Help>Click a house dot for details. Hover a line to see how much of its energy was not billed today.</Help>
        </div>
      </div>
    </div>
  );
}
