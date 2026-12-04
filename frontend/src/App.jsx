import React, { useEffect, useState } from "react";
import { Navigate, NavLink, Route, Routes, useNavigate } from "react-router-dom";
import { api, fmt, getSession, setSession } from "./api.js";
import Login from "./pages/Login.jsx";
import Overview from "./pages/Overview.jsx";
import MapPage from "./pages/MapPage.jsx";
import Alerts from "./pages/Alerts.jsx";
import AlertDetail from "./pages/AlertDetail.jsx";
import House from "./pages/House.jsx";
import Performance from "./pages/Performance.jsx";
import Tips from "./pages/Tips.jsx";
import MyUsage from "./pages/MyUsage.jsx";
import MyBill from "./pages/MyBill.jsx";
import ReportTheft from "./pages/ReportTheft.jsx";

export const LiveContext = React.createContext({ tick: 0, status: null });

function useLive(session) {
  const [tick, setTick] = useState(0);
  const [status, setStatus] = useState(null);
  useEffect(() => {
    if (!session) return;
    const load = () => api("/api/sim/status").then(setStatus).catch(() => {});
    load();
    const proto = location.protocol === "https:" ? "wss" : "ws";
    let ws;
    try {
      ws = new WebSocket(`${proto}://${location.host}/ws`);
      ws.onmessage = () => {
        setTick((t) => t + 1);
        load();
      };
    } catch {}
    const iv = setInterval(load, 10000);
    return () => {
      clearInterval(iv);
      ws && ws.close();
    };
  }, [session]);
  return { tick, status, refresh: () => setTick((t) => t + 1) };
}

function SimControls({ status, onChange }) {
  const [speed, setSpeed] = useState(2);
  if (!status) return null;
  const call = (path, body) => api(path, { method: "POST", body }).then(onChange).catch((e) => alert(e.message));
  return (
    <div className="row" title="Replay of the simulated year">
      <span className="muted">
        Day {status.day_index + 1}/{status.total_days} · {fmt.date(status.day)}
      </span>
      {status.running ? (
        <button className="btn" onClick={() => call("/api/sim/stop")}>⏸ Pause</button>
      ) : (
        <button className="btn primary" onClick={() => call("/api/sim/start", { seconds_per_day: speed })}>▶ Play</button>
      )}
      <select value={speed} onChange={(e) => setSpeed(+e.target.value)} aria-label="replay speed">
        <option value={5}>1 day / 5 s</option>
        <option value={2}>1 day / 2 s</option>
        <option value={0.5}>1 day / 0.5 s</option>
        <option value={0.1}>fast</option>
      </select>
      <button className="btn" onClick={() => call("/api/sim/step?days=7")}>+1 week</button>
      <button className="btn" onClick={() => confirm("Restart the replay from day 1?") && call("/api/sim/reset")}>↺</button>
    </div>
  );
}

function Bell({ tick }) {
  const [data, setData] = useState({ unread: 0, items: [] });
  const [open, setOpen] = useState(false);
  const nav = useNavigate();
  useEffect(() => {
    api("/api/notifications").then(setData).catch(() => {});
  }, [tick]);
  const toggle = () => {
    setOpen(!open);
    if (!open && data.unread) api("/api/notifications/read", { method: "POST" }).then(() => setData({ ...data, unread: 0 }));
  };
  return (
    <div className="bell">
      <button className="btn" onClick={toggle} aria-label="notifications">
        🔔 {data.unread > 0 && <span className="count">{data.unread}</span>}
      </button>
      {open && (
        <div className="panel">
          {data.items.length === 0 && <div className="item muted">No notifications yet.</div>}
          {data.items.map((n) => (
            <div
              key={n.id}
              className={`item ${n.read ? "" : "unread"}`}
              onClick={() => {
                setOpen(false);
                nav(n.link);
              }}
              style={{ cursor: "pointer" }}
            >
              <b>
                {n.kind === "alert" ? "⚠ " : ""}
                {n.title}
              </b>
              {n.body}
              <div className="muted">{fmt.date(n.day)}{n.kind === "digest" ? " · daily digest" : ""}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function Tour({ role }) {
  const [show, setShow] = useState(!localStorage.getItem("ptd_tour_" + role));
  if (!show) return null;
  const close = () => {
    localStorage.setItem("ptd_tour_" + role, "1");
    setShow(false);
  };
  return (
    <div className="card tour">
      <h2>Welcome 👋</h2>
      {role === "consumer" ? (
        <ul className="reasons">
          <li><b>My usage</b> shows how much electricity your home uses, next to similar homes nearby.</li>
          <li><b>My bill</b> estimates this month's bill using the official BESCOM tariff, including Gruha Jyothi.</li>
          <li>Download a PDF of any month, and pay on BESCOM's own website.</li>
          <li>See something wrong, like a wire hooked onto a pole? Use <b>Report theft</b>. It is anonymous.</li>
        </ul>
      ) : (
        <ul className="reasons">
          <li><b>Overview</b>: how much energy went in, how much was billed, and how much went missing.</li>
          <li><b>Map</b>: lines turn red when power is going missing on them; houses are coloured by theft risk.</li>
          <li><b>Alerts</b>: the inspection list, most suspicious first, each with plain-language reasons.</li>
          <li>Colours mean the same everywhere: <span className="badge Low">✓ Normal</span> <span className="badge Medium">! Watch</span> <span className="badge High">⚠ Likely theft</span></li>
          <li>Press <b>▶ Play</b> to replay the simulated year. Look for the <b>?</b> icons for help.</li>
        </ul>
      )}
      <button className="btn primary" onClick={close}>Got it</button>
    </div>
  );
}

export default function App() {
  const [session, setS] = useState(getSession());
  const live = useLive(session);
  const nav = useNavigate();
  if (!session)
    return (
      <Routes>
        <Route path="*" element={<Login onLogin={(s) => { setSession(s); setS(s); nav(s.role === "consumer" ? "/my/usage" : "/"); }} />} />
      </Routes>
    );
  const staff = session.role !== "consumer";
  const logout = () => { setSession(null); setS(null); nav("/login"); };
  return (
    <LiveContext.Provider value={live}>
      <div className="topbar">
        <div className="brand">
          ⚡ Power Theft Detection
          <small>{live.status?.area?.area || ""} · {session.display_name}</small>
        </div>
        <nav className="nav">
          {staff ? (
            <>
              <NavLink to="/" end>Overview</NavLink>
              <NavLink to="/map">Map</NavLink>
              <NavLink to="/alerts">Alerts</NavLink>
              <NavLink to="/performance">Model performance</NavLink>
              <NavLink to="/tips">Public reports</NavLink>
            </>
          ) : (
            <>
              <NavLink to="/my/usage">My usage</NavLink>
              <NavLink to="/my/bill">My bill</NavLink>
              <NavLink to="/my/report">Report theft</NavLink>
            </>
          )}
        </nav>
        <div className="spacer" />
        {session.role === "admin" ? (
          <SimControls status={live.status} onChange={live.refresh} />
        ) : (
          live.status && <span className="muted">Data up to {fmt.date(live.status.day)}</span>
        )}
        <Bell tick={live.tick} />
        <button className="btn" onClick={logout}>Log out</button>
      </div>
      <Tour role={session.role} />
      <Routes>
        {staff ? (
          <>
            <Route path="/" element={<Overview />} />
            <Route path="/map" element={<MapPage />} />
            <Route path="/alerts" element={<Alerts />} />
            <Route path="/alerts/:id" element={<AlertDetail />} />
            <Route path="/houses/:id" element={<House />} />
            <Route path="/performance" element={<Performance />} />
            <Route path="/tips" element={<Tips />} />
            <Route path="*" element={<Navigate to="/" />} />
          </>
        ) : (
          <>
            <Route path="/my/usage" element={<MyUsage />} />
            <Route path="/my/bill" element={<MyBill />} />
            <Route path="/my/report" element={<ReportTheft />} />
            <Route path="*" element={<Navigate to="/my/usage" />} />
          </>
        )}
      </Routes>
    </LiveContext.Provider>
  );
}
