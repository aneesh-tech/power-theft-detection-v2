"""PDF reports (fpdf2 + matplotlib charts), plain language throughout.

* area_report      admin: supplied vs billed, loss in rupees, open alerts, lines leaking
* house_report     admin / inspector: usage vs expected and neighbours, reasons, history
* consumer_report  consumer: monthly usage and bill estimate with Gruha Jyothi status
"""
from __future__ import annotations

import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from fpdf import FPDF  # noqa: E402

GREEN, AMBER, RED, BLUE, GREY = "#2e7d32", "#ef8f00", "#c62828", "#1f6fb2", "#9e9e9e"
RISK_COLOR = {"Low": GREEN, "Medium": AMBER, "High": RED}


def _ascii(s: str) -> str:
    return (str(s).replace("₹", "Rs ").replace("–", "-").replace("—", "-")
            .replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"'))


class Report(FPDF):
    def __init__(self, title: str, subtitle: str):
        super().__init__()
        self.title_text, self.subtitle = title, subtitle
        self.set_auto_page_break(True, 15)
        self.add_page()

    def header(self):
        self.set_font("Helvetica", "B", 15)
        self.cell(0, 8, _ascii(self.title_text), new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 9)
        self.set_text_color(90)
        self.cell(0, 5, _ascii(self.subtitle), new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)
        self.ln(3)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120)
        self.cell(0, 5, _ascii(f"Power Theft Detection v2 | generated {datetime.now():%d %b %Y %H:%M} | "
                               f"simulated area, estimates only | page {self.page_no()}"), align="C")

    def h2(self, text: str):
        self.ln(2)
        self.set_font("Helvetica", "B", 12)
        self.cell(0, 7, _ascii(text), new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 10)

    def para(self, text: str):
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 5, _ascii(text), new_x="LMARGIN", new_y="NEXT")

    def kpis(self, items: list[tuple[str, str]]):
        w = (self.w - self.l_margin - self.r_margin) / len(items)
        y = self.get_y()
        for i, (label, value) in enumerate(items):
            x = self.l_margin + i * w
            self.set_xy(x, y)
            self.set_fill_color(244, 246, 248)
            self.rect(x + 1, y, w - 2, 18, style="F")
            self.set_xy(x + 3, y + 2)
            self.set_font("Helvetica", "", 8)
            self.cell(w - 6, 4, _ascii(label))
            self.set_xy(x + 3, y + 7)
            self.set_font("Helvetica", "B", 13)
            self.cell(w - 6, 8, _ascii(value))
        self.set_y(y + 21)

    def table(self, header: list[str], rows: list[list], widths: list[float], colors: list | None = None):
        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(230, 233, 237)
        for h, w in zip(header, widths):
            self.cell(w, 6, _ascii(h), border=0, fill=True)
        self.ln()
        self.set_font("Helvetica", "", 9)
        for i, r in enumerate(rows):
            for j, (v, w) in enumerate(zip(r, widths)):
                if colors and colors[i] and j == 0:
                    self.set_text_color(*_rgb(colors[i]))
                self.cell(w, 6, _ascii(str(v))[: int(w / 1.7)])
                self.set_text_color(0)
            self.ln()

    def chart(self, fig, h: float = 60):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        self.image(buf, w=self.w - self.l_margin - self.r_margin, h=h)
        self.ln(2)


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i: i + 2], 16) for i in (0, 2, 4))


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def _dates(series):
    import pandas as pd
    return pd.to_datetime([r["day"] for r in series])


# ----------------------------------------------------------------- area
def area_report(ov: dict, alerts: list[dict], area_name: str) -> bytes:
    pdf = Report("Area summary report", f"{area_name} | data up to {ov['day']} | last {ov['period_days']} days")
    pdf.kpis([("Energy supplied", f"{ov['supplied_kwh']:,.0f} units"), ("Energy billed", f"{ov['billed_kwh']:,.0f} units"),
              ("Unexplained loss", f"{ov['unexplained_kwh']:,.0f} units"), ("Estimated revenue lost", f"Rs {ov['unexplained_rupees']:,.0f}")])
    pdf.para(f"{ov['loss_share']:.1%} of the energy sent into the area was not billed. Part of this is normal line loss; "
             f"the 'unexplained' part is the energy above each line's normal loss, which is where theft shows up.")
    fig, ax = plt.subplots(figsize=(8, 2.6))
    t = ov["trend"]
    d = _dates(t)
    ax.plot(d, [x["supplied"] for x in t], color=BLUE, label="supplied")
    ax.plot(d, [x["billed"] for x in t], color=GREEN, label="billed")
    ax.fill_between(d, [x["billed"] + x["technical_loss"] for x in t], [x["supplied"] for x in t], color=RED, alpha=0.25,
                    label="unexplained loss")
    ax.set_ylabel("units per day", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    _clean(ax)
    pdf.chart(fig, 55)
    pdf.h2("Lines with power going missing now")
    pdf.para(", ".join(ov["lines_leaking_now"]) or "None. All lines are balanced today.")
    pdf.h2(f"Open alerts ({len(alerts)})")
    if alerts:
        pdf.table(["Risk", "Type", "Where", "Since", "Main reason"],
                  [[a["risk"], a["kind"].replace("_", " "), a["house_id"] or a["segment_id"], a["opened_day"],
                    (a["reasons"][0]["text"] if a["reasons"] else "")] for a in alerts[:30]],
                  [16, 26, 28, 22, 98], [RISK_COLOR.get(a["risk"]) for a in alerts[:30]])
    pdf.ln(2)
    pdf.para("Alerts are a list for inspection, not proof of theft. No consumer is penalised from this report.")
    return bytes(pdf.output())


# ---------------------------------------------------------------- house
def house_report(h: dict) -> bytes:
    pdf = Report(f"House investigation report: {h['id']}",
                 f"Line {h['segment_id']} | transformer {h['transformer_id']} | sanctioned load {h['sanctioned_kw']:g} kW")
    risk = h.get("risk", "Low")
    pdf.kpis([("Theft risk", risk), ("Score", f"{h.get('score', 0):.0%}"),
              ("Looks like", (h.get("theft_group") or "-")), ("Alerts", str(len(h.get("alerts", []))))])
    pdf.h2("Why this house was flagged")
    for r in h.get("reasons", []) or [{"text": "No strong theft signals in the latest weekly check."}]:
        pdf.para(f"- {r['text']}")
    s = h["series"]
    if s:
        fig, ax = plt.subplots(figsize=(8, 2.8))
        d = _dates(s)
        if s[0]["expected_low"] is not None:
            ax.fill_between(d, s[0]["expected_low"], s[0]["expected_high"], color=GREY, alpha=0.2, label="this home's normal range")
        ax.plot(d, [r["kwh"] for r in s], color=BLUE, label="meter reading")
        ax.plot(d, [r["neighbours_avg"] for r in s], color=AMBER, lw=1, label="neighbours' average")
        ax.set_ylabel("units per day", fontsize=8)
        ax.legend(frameon=False, fontsize=7)
        _clean(ax)
        pdf.chart(fig, 60)
    hist = h.get("score_history", [])
    if hist:
        fig, ax = plt.subplots(figsize=(8, 1.8))
        ax.plot(_dates(hist), [r["fused"] for r in hist], color=RED)
        ax.set_ylim(0, 1)
        ax.set_ylabel("risk score", fontsize=8)
        _clean(ax)
        pdf.chart(fig, 40)
    pdf.h2("Alert history")
    if h.get("alerts"):
        pdf.table(["Opened", "Type", "Risk", "Status"],
                  [[a["opened_day"], a["kind"].replace("_", " "), a["risk"], a["status"].replace("_", " ")] for a in h["alerts"]],
                  [35, 45, 30, 60])
    else:
        pdf.para("No alerts.")
    pdf.h2("Inspector verdict")
    pdf.para("[ ] Theft confirmed     [ ] False alarm     Notes: ____________________________________________")
    return bytes(pdf.output())


# -------------------------------------------------------------- consumer
def consumer_report(house_id: str, month: str, usage: dict, bill) -> bytes:
    pdf = Report(f"Monthly usage and bill estimate: {month}", f"House {house_id} | BESCOM domestic tariff (estimate)")
    pdf.kpis([("Units used", f"{bill.units:.0f}"), ("Estimated bill", f"Rs {bill.gross:,.0f}"),
              ("You pay (estimate)", f"Rs {bill.payable:,.0f}"),
              ("Free limit", "not enrolled" if bill.status == "not_enrolled" else f"{bill.gruha_jyothi_entitlement:.0f} units")])
    for n in bill.notes:
        pdf.para(n)
    s = usage["series"]
    if s:
        fig, ax = plt.subplots(figsize=(8, 2.6))
        d = _dates(s)
        ax.bar(d, [r["kwh"] for r in s], color=BLUE, width=0.8, label="your daily use")
        ax.plot(d, [r["neighbours_avg"] for r in s], color=AMBER, lw=1.2, label="similar homes nearby")
        ax.set_ylabel("units per day", fontsize=8)
        ax.legend(frameon=False, fontsize=7)
        fig.autofmt_xdate()
        _clean(ax)
        pdf.chart(fig, 55)
    pdf.h2("Bill breakdown")
    pdf.table(["Item", "Amount (Rs)"], [[k, f"{v:,.2f}"] for k, v in bill.lines()], [120, 50])
    pdf.h2("Tips to save")
    for t in usage.get("tips", []):
        pdf.para(f"- {t}")
    pdf.ln(2)
    pdf.para("This is an estimate from the published KERC tariff. Your official bill comes from BESCOM; pay it on BESCOM's site.")
    return bytes(pdf.output())
