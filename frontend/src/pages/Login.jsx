import React, { useState } from "react";
import { api } from "../api.js";

export default function Login({ onLogin }) {
  const [u, setU] = useState("");
  const [p, setP] = useState("");
  const [err, setErr] = useState("");
  const submit = (e) => {
    e.preventDefault();
    api("/api/auth/login", { method: "POST", body: { username: u, password: p } })
      .then(onLogin)
      .catch((x) => setErr(x.message));
  };
  return (
    <div className="card login">
      <h2 style={{ fontSize: 20 }}>⚡ Power Theft Detection</h2>
      <p className="muted">Log in as an admin, an inspector, or a household.</p>
      <form onSubmit={submit}>
        <label>Username<input value={u} onChange={(e) => setU(e.target.value)} autoFocus /></label>
        <label>Password<input type="password" value={p} onChange={(e) => setP(e.target.value)} /></label>
        {err && <p className="error">{err}</p>}
        <button className="btn primary" style={{ width: "100%" }}>Log in</button>
      </form>
      <p className="muted" style={{ marginTop: 14 }}>
        Demo: <code>admin / admin123</code>, <code>inspector1 / inspect123</code>, <code>c-TF1-S1-H01 / consumer123</code>
      </p>
    </div>
  );
}
