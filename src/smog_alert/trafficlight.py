"""The anti-smog "traffic light" of Regione Lombardia, rebuilt from open data.

Rule (DGR XII/2634 of 2024, in force from 1 October 2024; DGR 5613 of 2026):
- Season: 1 October to 31 March.
- PM10 value used: the daily mean, per province, of the province's stations, excluding
  industrial stations and those in mountain (zone C) and valley-floor (zone D) areas.
- Level 1 starts after 2 consecutive days above 50 ug/m3, checked on Mondays and Thursdays
  (control days) over the two previous days. Measures start the next day.
- Level 2 after 7 consecutive days above the limit.
- Measures stop after 2 consecutive days below the limit.

Our approximation: the open registry does not say which stations are industrial or in zones C
and D, so we leave out Sondrio province (all valley floor or mountain) and stations above 600 m.
Checked against the Region's announcements of December 2026 and January 2026.
The Region may also weigh the weather forecast, so real decisions can differ.
"""

from __future__ import annotations

import pandas as pd

from .baselines import winter_season
from .sources import DAILY_LIMIT

PROVINCES = ["BG", "BS", "CO", "CR", "LC", "LO", "MB", "MI", "MN", "PV", "VA"]
NAMES = {
    "BG": "Bergamo",
    "BS": "Brescia",
    "CO": "Como",
    "CR": "Cremona",
    "LC": "Lecco",
    "LO": "Lodi",
    "MB": "Monza e Brianza",
    "MI": "Milano",
    "MN": "Mantova",
    "PV": "Pavia",
    "VA": "Varese",
}
CONTROL_DAYS = (0, 3)  # Monday, Thursday
MAX_ALTITUDE = 600


def included(stations: pd.DataFrame) -> pd.DataFrame:
    return stations[stations["provincia"].isin(PROVINCES) & (stations["quota"] < MAX_ALTITUDE)]


def provincial_means(values: pd.DataFrame, stations: pd.DataFrame, col: str = "value") -> pd.DataFrame:
    """values: one row per sensor and date. Returns one row per date, one column per province."""
    st = included(stations)[["sensor", "provincia"]]
    d = values.merge(st, on="sensor")
    out = d.groupby(["date", "provincia"])[col].mean().unstack()
    return out.reindex(columns=PROVINCES)


def simulate(v: pd.Series) -> pd.Series:
    """Level in force each day (0, 1 or 2) for one province, from its daily provincial means.

    Each morning the Region knows the values up to yesterday; a decision applies from the next day.
    """
    v = v.sort_index().asfreq("D")
    above = v > DAILY_LIMIT
    below = v <= DAILY_LIMIT  # missing days count as neither
    in_season = winter_season(v.index.to_series()).notna()
    state = pd.Series(0, index=v.index, dtype=int)
    level = 0
    for i, day in enumerate(v.index):
        state.iloc[i] = level if in_season.iloc[i] else 0
        if not in_season.iloc[i] or i < 2:
            level = 0
            continue
        two_above = above.iloc[i - 2] and above.iloc[i - 1]
        two_below = below.iloc[i - 2] and below.iloc[i - 1]
        if level and two_below:
            level = 0
        elif day.day_of_week in CONTROL_DAYS:
            if level == 0 and two_above:
                level = 1
            elif level == 1 and i >= 7 and above.iloc[i - 7 : i].all():
                level = 2
    return state


def next_control(issue_day: pd.Timestamp) -> pd.Timestamp:
    """First control day (Monday or Thursday) on or after the issue day."""
    d = pd.Timestamp(issue_day).normalize()
    while d.day_of_week not in CONTROL_DAYS:
        d += pd.Timedelta(days=1)
    return d


def trigger_probability(known: dict, p_above: dict, days: list[pd.Timestamp]) -> float:
    """Probability that both days are above the limit.

    known: observed provincial means (date -> value); p_above: forecast probability for days
    not observed yet. Two forecast days are strongly linked (smog lasts), so we use the smaller
    of the two probabilities rather than their product.
    """
    probs = []
    for d in days:
        if d in known and pd.notna(known[d]):
            probs.append(1.0 if known[d] > DAILY_LIMIT else 0.0)
        else:
            probs.append(p_above.get(d, float("nan")))
    return float(min(probs))
