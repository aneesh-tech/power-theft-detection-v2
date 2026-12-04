import React, { useState } from "react";
import { api } from "../api.js";

// Confirm / false alarm buttons. Each verdict becomes a training label (feedback loop).
export default function Verdict({ alert, onDone }) {
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const send = (verdict) => {
    setBusy(true);
    api(`/api/alerts/${alert.id}/feedback`, { method: "POST", body: { verdict, note } })
      .then(onDone)
      .catch((e) => alert && window.alert(e.message))
      .finally(() => setBusy(false));
  };
  if (alert.status !== "open")
    return (
      <p>
        Marked as <b>{alert.status === "confirmed" ? "✔ theft confirmed" : "✖ false alarm"}</b>
        {alert.feedback?.[0] && ` by ${alert.feedback[0].username}${alert.feedback[0].note ? `: "${alert.feedback[0].note}"` : ""}`}.
      </p>
    );
  return (
    <div>
      <p className="muted">After visiting, record what you found. This teaches the model and closes the alert.</p>
      <textarea rows={2} style={{ width: "100%" }} placeholder="Notes (optional), e.g. magnet found on meter" value={note} onChange={(e) => setNote(e.target.value)} />
      <div className="row" style={{ marginTop: 8 }}>
        <button className="btn good" disabled={busy} onClick={() => send("confirmed")}>✔ Theft confirmed</button>
        <button className="btn bad" disabled={busy} onClick={() => send("false_alarm")}>✖ False alarm</button>
      </div>
    </div>
  );
}
