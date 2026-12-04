// Small fetch wrapper: adds the login token, turns errors into messages.
const KEY = "ptd_session";

export function getSession() {
  try {
    return JSON.parse(localStorage.getItem(KEY));
  } catch {
    return null;
  }
}
export function setSession(s) {
  if (s) localStorage.setItem(KEY, JSON.stringify(s));
  else localStorage.removeItem(KEY);
}

export async function api(path, { method = "GET", body } = {}) {
  const s = getSession();
  const res = await fetch(path, {
    method,
    headers: {
      "Content-Type": "application/json",
      ...(s ? { Authorization: `Bearer ${s.token}` } : {}),
    },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (res.status === 401) {
    setSession(null);
    window.location.href = "/login";
    throw new Error("Please log in again");
  }
  if (!res.ok) {
    let msg = res.statusText;
    try {
      msg = (await res.json()).detail || msg;
    } catch {}
    throw new Error(msg);
  }
  return res.json();
}

// Download a PDF with the token (a plain link cannot send the header).
export async function downloadPdf(path, filename) {
  const s = getSession();
  const res = await fetch(path, { headers: { Authorization: `Bearer ${s.token}` } });
  if (!res.ok) throw new Error("Could not create the report");
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export const fmt = {
  units: (v) => (v == null ? "-" : `${Math.round(v).toLocaleString("en-IN")} units`),
  rupees: (v) => (v == null ? "-" : `₹${Math.round(v).toLocaleString("en-IN")}`),
  pct: (v) => (v == null ? "-" : `${Math.round(v * 100)}%`),
  date: (d) =>
    d ? new Date(d + "T00:00:00").toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" }) : "-",
  short: (d) => (d ? new Date(d + "T00:00:00").toLocaleDateString("en-IN", { day: "numeric", month: "short" }) : ""),
};
