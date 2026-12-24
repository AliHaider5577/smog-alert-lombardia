"""Build the modelling table.

Timing (no peeking at the future): the forecast is issued on the morning of day t + 1.
ARPA publishes daily PM10 the morning after, so we know PM10 up to day t.
We forecast the target day d = t + h, for h = 1, 2, 3.

Weather for the target day comes from one of two sources:
- "history": what the weather really was (reanalysis). Used for training, because past
  forecasts are not archived before 2024. In a test it gives an optimistic upper bound.
- "forecast": the real forecast issued on day t for day d (Open-Meteo previous_day{h}).
  This is what the model would really have had. Used for the honest test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import paths
from .baselines import to_grid, winter_season
from .sources import DAILY_LIMIT
from .weather import VARIABLES

TRAIN_END = "2023-06-30"  # last day of the training data (winters 2017-18 to 2022-23)

# Province codes used as a feature. Fixed here so a day with fewer stations gets the same codes
# as training (training saw all 12 provinces with an active station, in this order).
PROVINCE_CODES = ["BG", "BS", "CO", "CR", "LC", "LO", "MB", "MI", "MN", "PV", "SO", "VA"]

DAILY = [
    "t_mean",
    "t_min",
    "t_max",
    "t_range",
    "rh_mean",
    "precip",
    "wind_mean",
    "wind_max",
    "u_mean",
    "v_mean",
    "pressure",
    "radiation",
    "cloud",
]


def daily_weather(hourly: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    """Hourly Open-Meteo table (one point column, one time column) -> one row per point and day."""
    h = hourly.rename(columns={f"{v}{suffix}": v for v in VARIABLES})[["point", "time", *VARIABLES]].copy()
    h["date"] = pd.to_datetime(h["time"]).dt.normalize()
    rad = np.deg2rad(h["wind_direction_10m"])
    h["u"] = -h["wind_speed_10m"] * np.sin(rad)
    h["v"] = -h["wind_speed_10m"] * np.cos(rad)
    g = h.groupby(["point", "date"])
    d = pd.DataFrame(
        {
            "t_mean": g["temperature_2m"].mean(),
            "t_min": g["temperature_2m"].min(),
            "t_max": g["temperature_2m"].max(),
            "rh_mean": g["relative_humidity_2m"].mean(),
            "precip": g["precipitation"].sum(min_count=1),
            "wind_mean": g["wind_speed_10m"].mean(),
            "wind_max": g["wind_speed_10m"].max(),
            "u_mean": g["u"].mean(),
            "v_mean": g["v"].mean(),
            "pressure": g["surface_pressure"].mean(),
            "radiation": g["shortwave_radiation"].sum(min_count=1),
            "cloud": g["cloud_cover"].mean(),
            "hours": g["temperature_2m"].count(),
        }
    )
    d["t_range"] = d["t_max"] - d["t_min"]
    d = d[d["hours"] >= 20].drop(columns="hours")  # a day needs most of its hours
    return d[DAILY].reset_index()


def load_weather() -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    wdir = paths.RAW / "weather"
    hist = pd.concat(pd.read_parquet(f) for f in sorted((wdir / "history").glob("*.parquet")))
    fc = pd.concat(pd.read_parquet(f) for f in sorted((wdir / "forecasts").glob("*.parquet")))
    return daily_weather(hist), {h: daily_weather(fc, f"_previous_day{h}") for h in (1, 2, 3)}


def station_means(pm: pd.DataFrame, train_end: str) -> pd.Series:
    """Each sensor's average winter PM10 in the training years only (no test data leaks in)."""
    p = pm[pm["date"] <= train_end]
    p = p[winter_season(p["date"]).notna().values]
    return p.groupby("sensor")["value"].mean().rename("station_mean")


def build(
    pm: pd.DataFrame,
    stations: pd.DataFrame,
    sensor_points: pd.DataFrame,
    w_hist: pd.DataFrame,
    w_target: pd.DataFrame,
    h: int,
    train_end: str,
    means: pd.Series | None = None,
    live: bool = False,
) -> pd.DataFrame:
    """One row per sensor and issue day t, target day t + h (winter target days only).

    w_hist gives the weather observed on day t; w_target the weather for day t + h
    (history for training, real forecasts for the honest test).
    means: each station's training-winter average, if pm does not hold the training years.
    live: keep rows whose target day is not measured yet (the daily forecast).
    """
    grid = to_grid(pm)
    region = grid.mean(axis=1)
    region_above = (grid > DAILY_LIMIT).where(grid.notna()).mean(axis=1)

    lags = {
        "pm_t": grid,
        "pm_t1": grid.shift(1),
        "pm_t2": grid.shift(2),
        "pm_mean7": grid.rolling(7, min_periods=4).mean(),
        "y": grid.shift(-h),
    }
    parts = []
    for name, g in lags.items():
        s = g.stack(future_stack=True)
        s.index.names = ["t", "sensor"]
        parts.append(s.rename(name))
    df = pd.concat(parts, axis=1).reset_index()
    df["date"] = df["t"] + pd.Timedelta(days=h)
    keep = winter_season(df["date"]).notna().values & df["pm_t"].notna()
    if not live:
        keep &= df["y"].notna()
    df = df[keep]

    df["region_t"] = df["t"].map(region)
    df["region_above_t"] = df["t"].map(region_above)
    df = df.merge(sensor_points, on="sensor", how="inner")
    st = stations.set_index("sensor")[["lat", "lng", "quota", "provincia"]]
    df = df.join(st, on="sensor").join(
        means if means is not None else station_means(pm, train_end), on="sensor"
    )

    today = w_hist.rename(columns={c: f"{c}_t" for c in DAILY}).rename(columns={"date": "t"})
    target = w_target.rename(columns={c: f"{c}_d" for c in DAILY})
    df = df.merge(today, on=["point", "t"], how="left").merge(target, on=["point", "date"], how="left")
    for c in ("t_mean", "pressure", "wind_mean", "rh_mean"):
        df[f"{c}_change"] = df[f"{c}_d"] - df[f"{c}_t"]

    doy = df["date"].dt.day_of_year
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    df["dow"] = df["date"].dt.day_of_week
    md = df["date"].dt.month * 100 + df["date"].dt.day
    df["holidays"] = ((md >= 1224) | (md <= 106)).astype(int)
    df["province"] = pd.Categorical(df["provincia"], categories=PROVINCE_CODES).codes
    df["season"] = winter_season(df["date"]).values
    df["h"] = h
    return df.drop(columns=["provincia"]).reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    skip = {"t", "sensor", "date", "y", "point", "season", "h"}
    return [c for c in df.columns if c not in skip]
