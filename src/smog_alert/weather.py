"""Weather from Open-Meteo (CC BY 4.0), kept light to respect the free limit (10,000 calls/day).

- 14 weather points: active stations grouped into 0.5 degree cells, one point per cell
  (the mean position of its stations).
- Winter seasons only (25 September to 5 April), when PM10 exceedances happen.
- history: reanalysis (what the weather was), 2018 onwards, for training.
- forecasts: real forecasts issued 1, 2 and 3 days before (Previous Runs API), January 2024
  onwards, for an honest test.

Each point and season is saved to its own file, so a stopped download resumes where it left off.
"""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd
import requests

from . import paths

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "shortwave_radiation",
    "cloud_cover",
]
LEADS = (1, 2, 3)
FORECASTS_START = date(2024, 1, 1)
CELL_DEG = 0.5
MAX_CALLS_PER_MIN = 400  # free limit is 600 per minute; stay well under it
HEADERS = {"User-Agent": "smog-alert-lombardia (portfolio project; github.com/AliHaider5577)"}


def weather_points(stations: pd.DataFrame, cell_deg: float = CELL_DEG) -> pd.DataFrame:
    """Group active stations into cells; return one point per cell and each sensor's point."""
    st = stations[stations["active"]].dropna(subset=["lat", "lng"]).copy()
    st["point"] = (
        np.round(st["lat"] / cell_deg).astype(int).astype(str)
        + "_"
        + np.round(st["lng"] / cell_deg).astype(int).astype(str)
    )
    pts = st.groupby("point").agg(lat=("lat", "mean"), lng=("lng", "mean"), n_stations=("sensor", "size"))
    return pts.round(4).reset_index(), st[["sensor", "point"]]


def seasons(first_year: int, today: date) -> list[tuple[str, date, date]]:
    """Winter windows (label, start, end), clipped to yesterday."""
    out = []
    for y in range(first_year, today.year + 1):
        start, end = date(y, 9, 25), min(date(y + 1, 4, 5), date.fromordinal(today.toordinal() - 1))
        if start < end:
            out.append((f"{y}-{(y + 1) % 100:02d}", start, end))
    return out


def _get_json(url: str, params: dict, tries: int = 5) -> dict:
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=180)
        except requests.RequestException as e:  # timeouts, dropped connections
            print(f"    network problem ({type(e).__name__}), retrying in {10 * 2**attempt} s")
            time.sleep(10 * 2**attempt)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 400:
            raise ValueError(f"Open-Meteo refused the request: {r.text[:300]}")
        time.sleep(60 if r.status_code == 429 else 10 * 2**attempt)
    raise RuntimeError(f"giving up on {url} after {tries} tries")


def month_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Split [start, end] into calendar-month pieces, so each request stays small."""
    out, cur = [], start
    while cur <= end:
        nxt = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
        out.append((cur, min(end, date.fromordinal(nxt.toordinal() - 1))))
        cur = nxt
    return out


def _frame(js: dict) -> pd.DataFrame:
    df = pd.DataFrame(js["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df


def history_params(lat: float, lng: float, start: date, end: date) -> dict:
    return {
        "latitude": lat,
        "longitude": lng,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(VARIABLES),
        "timezone": "Europe/Rome",
    }


def forecast_params(lat: float, lng: float, start: date, end: date) -> dict:
    hourly = [f"{v}_previous_day{k}" for k in LEADS for v in VARIABLES]
    return {**history_params(lat, lng, start, end), "hourly": ",".join(hourly)}


def call_weight(params: dict) -> float:
    """Open-Meteo counts a request as several calls: per 7 days of data and per 10 variables."""
    days = (date.fromisoformat(params["end_date"]) - date.fromisoformat(params["start_date"])).days + 1
    n_vars = len(params["hourly"].split(","))
    return max(1.0, days / 7) * max(1.0, n_vars / 10)


def _download(kind: str, url: str, make_params, first_year: int, earliest: date | None = None) -> None:
    st = pd.read_parquet(paths.CLEAN / "stations.parquet")
    pts, sensor_point = weather_points(st)
    out_dir = paths.RAW / "weather" / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    pts.to_csv(paths.RAW / "weather" / "points.csv", index=False)
    sensor_point.to_csv(paths.RAW / "weather" / "sensor_points.csv", index=False)
    todo = [(p, s) for p in pts.itertuples() for s in seasons(first_year, date.today())]
    print(f"{kind}: {len(pts)} points x {len(todo) // len(pts)} winters")
    for p, (label, start, end) in todo:
        f = out_dir / f"{p.point}_{label}.parquet"
        if f.exists() and label < seasons(first_year, date.today())[-1][0]:
            continue  # finished winters are not downloaded again
        if earliest and end < earliest:
            continue
        parts = []
        for a, b in month_chunks(max(start, earliest or start), end):
            params = make_params(p.lat, p.lng, a, b)
            parts.append(_frame(_get_json(url, params)))
            time.sleep(60 * call_weight(params) / MAX_CALLS_PER_MIN)
        df = pd.concat(parts, ignore_index=True)
        df.insert(0, "point", p.point)
        df.to_parquet(f, index=False)
        print(f"  {p.point} {label}: {len(df)} hours")


def history() -> None:
    _download("history", ARCHIVE_URL, history_params, first_year=2017)


def forecasts() -> None:
    # The forecast archive starts in January 2024.
    _download("forecasts", PREVIOUS_RUNS_URL, forecast_params, first_year=2023, earliest=FORECASTS_START)
