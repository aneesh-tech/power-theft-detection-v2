import React, { useState } from "react";
import { api } from "../api.js";
import { Card } from "../components/ui.jsx";

export default function ReportTheft() {
  const [desc, setDesc] = useState("");
  const [house, setHouse] = useState("");
  const [msg, setMsg] = useState("");
  const send = (e) => {
    e.preventDefault();
    api("/api/tips", { method: "POST", body: { description: desc, house_id: house || null } })
      .then((r) => { setMsg(r.message); setDesc(""); setHouse(""); })
      .catch((x) => setMsg(x.message));
  };
  return (
    <div className="page">
      <h1>Report suspected theft</h1>
      <p className="lead">Your report is anonymous: your name is not stored. It goes to the inspection team.</p>
      <Card title="What did you see?">
        <form onSubmit={send}>
          <textarea rows={4} style={{ width: "100%" }} required placeholder="e.g. A wire hooked onto the pole outside house 12, used at night" value={desc} onChange={(e) => setDesc(e.target.value)} />
          <p><input placeholder="House number, if known (optional)" value={house} onChange={(e) => setHouse(e.target.value)} /></p>
          <button className="btn primary">Send report</button>
          {msg && <p className="notice" style={{ marginTop: 10 }}>{msg}</p>}
        </form>
      </Card>
      <p className="muted" style={{ marginTop: 12 }}>⚠ Never touch wires or meters yourself. Live wires can kill.</p>
    </div>
  );
}
