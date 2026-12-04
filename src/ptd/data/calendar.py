"""Public holiday calendars used as model inputs (festival flag).

SGCC is a Chinese dataset, so its context features use Chinese statutory
holidays. Karnataka festivals are listed for the simulator and the demo area.
Dates are the official day-off periods (inclusive).
"""
from __future__ import annotations

import pandas as pd

CN_HOLIDAYS = [
    ("2014-01-01", "2014-01-01", "New Year"),
    ("2014-01-31", "2014-02-06", "Spring Festival"),
    ("2014-04-05", "2014-04-07", "Qingming"),
    ("2014-05-01", "2014-05-03", "Labour Day"),
    ("2014-05-31", "2014-06-02", "Dragon Boat"),
    ("2014-09-06", "2014-09-08", "Mid-Autumn"),
    ("2014-10-01", "2014-10-07", "National Day"),
    ("2015-01-01", "2015-01-03", "New Year"),
    ("2015-02-18", "2015-02-24", "Spring Festival"),
    ("2015-04-04", "2015-04-06", "Qingming"),
    ("2015-05-01", "2015-05-03", "Labour Day"),
    ("2015-06-20", "2015-06-22", "Dragon Boat"),
    ("2015-09-26", "2015-09-27", "Mid-Autumn"),
    ("2015-10-01", "2015-10-07", "National Day"),
    ("2016-01-01", "2016-01-03", "New Year"),
    ("2016-02-07", "2016-02-13", "Spring Festival"),
    ("2016-04-02", "2016-04-04", "Qingming"),
    ("2016-04-30", "2016-05-02", "Labour Day"),
    ("2016-06-09", "2016-06-11", "Dragon Boat"),
    ("2016-09-15", "2016-09-17", "Mid-Autumn"),
    ("2016-10-01", "2016-10-07", "National Day"),
]


# Karnataka festivals used by the simulated Bengaluru area (source:
# officeholidays.com Karnataka 2026 list; verify against the official
# Karnataka government notification before a public demo).
KA_FESTIVALS = [
    ("2025-12-25", "2025-12-25", "Christmas"),
    ("2026-01-14", "2026-01-14", "Sankranti"),
    ("2026-03-19", "2026-03-19", "Ugadi"),
    ("2026-09-14", "2026-09-14", "Ganesh Chaturthi"),
    ("2026-10-20", "2026-10-20", "Ayudha Puja / Vijayadashami"),
    ("2026-11-01", "2026-11-01", "Kannada Rajyotsava"),
    ("2026-11-08", "2026-11-09", "Deepavali"),
]


def holiday_frame(periods=CN_HOLIDAYS) -> pd.DataFrame:
    rows = []
    for start, end, name in periods:
        for d in pd.date_range(start, end):
            rows.append((d, name))
    return pd.DataFrame(rows, columns=["date", "holiday"]).drop_duplicates("date")


def calendar_features(dates: pd.DatetimeIndex, periods=CN_HOLIDAYS) -> pd.DataFrame:
    """Per-day features: is_holiday, days_to_nearest_holiday, day_of_week."""
    hol = holiday_frame(periods)
    is_hol = dates.isin(hol["date"])
    hol_days = hol["date"].to_numpy()
    nearest = [int(abs((hol_days - d).astype("timedelta64[D]").astype(int)).min()) for d in dates.to_numpy()]
    return pd.DataFrame(
        {"is_holiday": is_hol.astype(int), "days_to_holiday": nearest, "day_of_week": dates.dayofweek},
        index=dates,
    )
