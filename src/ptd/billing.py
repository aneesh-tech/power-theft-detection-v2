"""Bill estimate for BESCOM domestic consumers from the official tariff.

The tariff lives in config/tariff_*.json so it can be updated when KERC
revises it, without code changes. The result is an ESTIMATE: the official
bill is issued by BESCOM.

Gruha Jyothi (Karnataka free electricity scheme, since August 2023):
* each household's entitlement = its baseline monthly average + 10%,
  capped at 200 units (new connections: 53 units)
* if the month's units are within the entitlement, the State pays the bill
* if units exceed the entitlement but stay within 200, the consumer pays for
  the extra units only (energy and per-unit charges on the excess)
* above 200 units the household pays the full bill
The exact settlement rules are set by the Government; this is our reading of
the published scheme and is labelled as an estimate.
"""
from __future__ import annotations

import calendar
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARIFF = ROOT / "config/tariff_bescom_lt1_2026_27.json"


def load_tariff(path: str | Path = DEFAULT_TARIFF) -> dict:
    return json.loads(Path(path).read_text())


def energy_charge(units: float, slabs: list[dict]) -> float:
    total, prev = 0.0, 0.0
    for s in slabs:
        upto = s["upto"] if s["upto"] is not None else float("inf")
        block = max(0.0, min(units, upto) - prev)
        total += block * s["rate"]
        prev = upto
        if units <= upto:
            break
    return total


@dataclass
class Bill:
    month: str
    units: float
    sanctioned_kw: float
    fixed: float
    energy: float
    pg_surcharge: float
    true_up: float
    tax: float
    gross: float
    gruha_jyothi_entitlement: float
    gruha_jyothi_subsidy: float
    payable: float
    status: str
    notes: list

    def lines(self) -> list[tuple[str, float]]:
        return [
            (f"Fixed charge ({self.sanctioned_kw:g} kW)", self.fixed),
            (f"Energy charge ({self.units:.0f} units)", self.energy),
            ("Pension & gratuity surcharge", self.pg_surcharge),
            ("True-up charge (approx.)", self.true_up),
            ("Electricity tax (approx.)", self.tax),
            ("Total before scheme", self.gross),
            ("Gruha Jyothi (paid by Government)", -self.gruha_jyothi_subsidy),
            ("You pay (estimate)", self.payable),
        ]


def _in_range(month: str, start: str | None, end: str | None) -> bool:
    if not start:
        return True
    first = date.fromisoformat(month + "-01")
    return date.fromisoformat(start) <= first <= date.fromisoformat(end)


def compute_bill(units: float, sanctioned_kw: float, month: str, entitlement: float | None,
                 tariff: dict | None = None, days_in_period: int | None = None) -> Bill:
    t = tariff or load_tariff()
    y, m = map(int, month.split("-"))
    full_days = calendar.monthrange(y, m)[1]
    frac = (days_in_period or full_days) / full_days
    fixed = t["fixed_charge_per_kw"] * sanctioned_kw * frac
    energy = energy_charge(units, t["energy_slabs"])
    pg = units * t["pg_surcharge_per_unit"]
    tu = units * t["true_up_per_unit"] if _in_range(month, t.get("true_up_from"), t.get("true_up_to")) else 0.0
    taxable = (fixed if "fixed" in t["electricity_tax_on"] else 0) + (energy if "energy" in t["electricity_tax_on"] else 0)
    tax = taxable * t["electricity_tax_rate"]
    gross = fixed + energy + pg + tu + tax
    gj = t["gruha_jyothi"]
    ent = min(gj["cap_units"], entitlement) if entitlement is not None else 0.0
    notes = []
    if entitlement is None:
        subsidy, status = 0.0, "not_enrolled"
    elif units <= ent:
        subsidy, status = gross, "fully_covered"
        notes.append(f"Within your Gruha Jyothi limit of {ent:.0f} units: the Government pays this bill.")
    elif units <= gj["cap_units"]:
        extra = units - ent
        per_unit = (energy + pg + tu) / max(units, 1e-9) + t["electricity_tax_rate"] * energy / max(units, 1e-9)
        payable_extra = extra * per_unit
        subsidy, status = max(0.0, gross - payable_extra), "partly_covered"
        notes.append(f"{extra:.0f} units above your Gruha Jyothi limit of {ent:.0f}: you pay for those units.")
    else:
        subsidy, status = 0.0, "above_cap"
        notes.append(f"Above {gj['cap_units']} units this month, so the full bill is payable.")
    return Bill(month, units, sanctioned_kw, fixed, energy, pg, tu, tax, gross, ent, subsidy, gross - subsidy, status, notes)


SAVING_TIPS = {
    "high_base": "Your use stays high even on quiet days. Check appliances left on standby, an old fridge, or a water heater left on.",
    "rising": "Your use has been rising for weeks. A geyser timer and LED bulbs are the cheapest fixes.",
    "near_limit": "You are close to your free Gruha Jyothi limit. Shifting heavy loads (iron, pump, washing) to fewer days helps you stay within it.",
    "weekend": "Weekends use much more than weekdays. Running the washing machine with full loads saves the most.",
    "default": "Set the AC to 24-26 C and switch off the water heater after use; these are the biggest savings in most homes.",
}
