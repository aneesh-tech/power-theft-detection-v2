import React from "react";

const ICON = { Low: "✓", Medium: "!", High: "⚠" };
const WORD = { Low: "Normal", Medium: "Watch", High: "Likely theft" };

export function RiskBadge({ risk = "Low", plain = false }) {
  return (
    <span className={`badge ${risk}`} title={`Theft risk: ${WORD[risk]}`}>
      <span aria-hidden>{ICON[risk]}</span> {plain ? risk : WORD[risk]}
    </span>
  );
}

export function Help({ children }) {
  return (
    <span className="help" tabIndex={0} aria-label="help">
      ?<span className="tip">{children}</span>
    </span>
  );
}

export function Kpi({ label, value, sub, help }) {
  return (
    <div className="card kpi">
      <div className="label">
        {label} {help && <Help>{help}</Help>}
      </div>
      <div className="value">{value}</div>
      {sub && <div className="sub">{sub}</div>}
    </div>
  );
}

export function Card({ title, explain, help, children, right }) {
  return (
    <div className="card">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2>
          {title} {help && <Help>{help}</Help>}
        </h2>
        {right}
      </div>
      {explain && <p className="explain">{explain}</p>}
      {children}
    </div>
  );
}

export function Loading({ error }) {
  return <div className="page">{error ? <p className="error">{error}</p> : <p className="muted">Loading...</p>}</div>;
}

export const RISK_COLOR = { Low: "var(--good)", Medium: "var(--warning)", High: "var(--critical)" };
export const RISK_HEX = { Low: "#0aac23", Medium: "#fbb315", High: "#dc3c3d" };
