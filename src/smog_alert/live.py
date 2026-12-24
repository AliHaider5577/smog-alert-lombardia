"""The daily forecast.

Each morning (GitHub Actions, or `smog-data forecast` on your computer):
1. download the last weeks of PM10 for every sensor (one small request to the open data portal),
2. download the weather forecast for the 14 weather points (one request to Open-Meteo),
3. forecast PM10 for the next three days, per station and per province,
4. work out today's anti-smog level per province and the chance that the next check starts measures,
5. write the results to live/ (read by the dashboard) and add them to live/history/.

The trained models travel in live/model/, made once with `smog-data bundle` from the full data.
"""

from __future__ import annotations

import io
import json
import platform
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from . import calibrate, clean, download, features, model, paths, sources, weather
from . import trafficlight as tl

LIVE = paths.ROOT / "live"
BUNDLE = LIVE / "model"
HISTORY = LIVE / "history"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PM_DAYS = 35  # enough for lags, the 7-day mean and the traffic-light history
HORIZONS = (1, 2, 3)
NOTE = "Not an official forecast. The official anti-smog decisions are published by Regione Lombardia."


# ---------------------------------------------------------------- bundle (run once, locally)


def bundle() -> None:
    """Pack what the daily job needs: models, calibration, station list and station averages."""
    st = pd.read_parquet(paths.CLEAN / "stations.parquet")
    pm = pd.read_parquet(paths.CLEAN / "pm10_daily.parquet")
    wdir = paths.RAW / "weather"
    BUNDLE.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"models": model.load(), "calibration": calibrate.load()}, BUNDLE / "model.joblib", compress=3
    )
    st.to_csv(BUNDLE / "stations.csv", index=False)
    pd.read_csv(wdir / "sensor_points.csv", dtype=str).to_csv(BUNDLE / "sensor_points.csv", index=False)
    pd.read_csv(wdir / "points.csv").to_csv(BUNDLE / "points.csv", index=False)
    features.station_means(pm, features.TRAIN_END).to_csv(BUNDLE / "station_means.csv")

    # The models must be loaded with the same library versions they were saved with.
    import pyarrow
    import sklearn

    pins = {"scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    pins["pyarrow"] = pyarrow.__version__
    (BUNDLE / "requirements.txt").write_text("".join(f"{k}=={v}\n" for k, v in pins.items()))
    (BUNDLE / ".python-version").write_text(".".join(platform.python_version_tuple()[:2]) + "\n")
    size = (BUNDLE / "model.joblib").stat().st_size / 1e6
    print(f"bundle written to {BUNDLE} (model {size:.1f} MB); versions: {pins}")


def load_bundle() -> dict:
    b = joblib.load(BUNDLE / "model.joblib")
    st = pd.read_csv(BUNDLE / "stations.csv", dtype={"sensor": str, "idstazione": str})
    means = pd.read_csv(BUNDLE / "station_means.csv", dtype={"sensor": str}).set_index("sensor")
    return {
        **b,
        "stations": st,
        "sensor_points": pd.read_csv(BUNDLE / "sensor_points.csv", dtype=str),
        "points": pd.read_csv(BUNDLE / "points.csv", dtype={"point": str}),
        "means": means["station_mean"],
    }


# ---------------------------------------------------------------- downloads


def fetch_pm10(sensor_ids: list[str], start: date) -> pd.DataFrame:
    """Recent daily PM10 from the open data portal. Both the validated archive and the
    current-year table are asked, so the window can cross New Year."""
    where = f"{sources.sensor_filter(sensor_ids)} AND data >= '{start.isoformat()}T00:00:00'"
    frames = []
    for name in ("2018-2025", "current"):
        text = download._get(
            sources.resource_url(sources.MEASUREMENTS[name]), sources.page_params(where, 50_000, 0)
        )
        frames.append(pd.read_csv(io.StringIO(text), dtype=str))
    frames = [f for f in frames if len(f)]
    if not frames:
        raise RuntimeError("the open data portal returned no PM10 rows")
    return clean.measurements(frames)


def weather_params(points: pd.DataFrame, start: date, end: date) -> dict:
    return {
        "latitude": ",".join(points["lat"].astype(str)),
        "longitude": ",".join(points["lng"].astype(str)),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(weather.VARIABLES),
        "timezone": "Europe/Rome",
    }


def fetch_weather(points: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Hourly weather (recent past and forecast) for every weather point, in one request."""
    js = weather._get_json(FORECAST_URL, weather_params(points, start, end))
    js = js if isinstance(js, list) else [js]
    if len(js) != len(points):
        raise RuntimeError(f"Open-Meteo answered for {len(js)} points, expected {len(points)}")
    parts = []
    for point, one in zip(points["point"], js, strict=True):
        f = pd.DataFrame(one["hourly"])
        f["point"] = point
        parts.append(f)
    out = pd.concat(parts, ignore_index=True)
    out["time"] = pd.to_datetime(out["time"])
    return out


# ---------------------------------------------------------------- forecast


def last_complete_day(pm: pd.DataFrame, before: pd.Timestamp, share: float = 0.75) -> pd.Timestamp:
    """Latest day before `before` with most sensors reported (the newest day can still be filling up)."""
    counts = pm[pm["date"] < before].groupby("date").size().asfreq("D", fill_value=0)
    for d in counts.index[::-1]:
        prev = counts.loc[d - pd.Timedelta(days=7) : d - pd.Timedelta(days=1)]
        if len(prev) and counts[d] >= share * prev.median():
            return d
    raise RuntimeError("no day with enough PM10 measurements")


def _level(obs: pd.Series, day: pd.Timestamp) -> int:
    s = obs.reindex(pd.date_range(obs.index.min(), day, freq="D"))
    return int(tl.simulate(s).loc[day])


def next_check(t: pd.Timestamp, issue: pd.Timestamp) -> pd.Timestamp:
    """First Monday or Thursday from the issue day whose two checked days are not all measured yet."""
    c = tl.next_control(issue)
    while c - pd.Timedelta(days=1) <= t:
        c = tl.next_control(c + pd.Timedelta(days=1))
    return c


def forecast(pm: pd.DataFrame, hourly: pd.DataFrame, b: dict, issue: pd.Timestamp) -> dict:
    """All results for one issue day. pm: recent daily PM10; hourly: weather for the points."""
    st, sp, cal = b["stations"], b["sensor_points"], b["calibration"]
    t = last_complete_day(pm, issue)
    pm = pm[pm["date"] <= t]
    w = features.daily_weather(hourly)

    station_rows, prov_rows = [], []
    for h in HORIZONS:
        d = features.build(pm, st, sp, w, w, h, features.TRAIN_END, means=b["means"], live=True)
        d = d[d["t"] == t]
        if d.empty:  # target day outside the October-March season
            continue
        d = d.join(model.predict(b["models"][h], d))
        d = calibrate.apply_station(cal["station"][h], d)
        station_rows.append(d[["sensor", "date", "pm_t", "pred_cal", "p_cal"]].assign(h=h))
        pr = tl.provincial_means(d[["sensor", "date", "pred_cal"]], st, col="pred_cal").stack().dropna()
        pr = pr.rename("pm10").reset_index().rename(columns={"provincia": "province"})
        pr["p_above"] = cal["province"][h].predict(pr["pm10"])
        prov_rows.append(pr.assign(h=h))

    observed = tl.provincial_means(pm, st)
    prov = pd.concat(prov_rows, ignore_index=True) if prov_rows else pd.DataFrame()
    stations = pd.concat(station_rows, ignore_index=True) if station_rows else pd.DataFrame()
    in_season = not prov.empty

    tomorrow = issue + pd.Timedelta(days=1)
    c = next_check(t, issue)
    check_days = [c - pd.Timedelta(days=2), c - pd.Timedelta(days=1)]
    provinces = []
    for code in tl.PROVINCES:
        obs = observed[code].dropna()
        f = prov[prov["province"] == code].sort_values("h") if in_season else prov
        p_day = {r.date: r.p_above for r in f.itertuples()}
        probs = []
        for day in check_days:
            if day <= t:
                v = obs.get(day, np.nan)
                probs.append(np.nan if pd.isna(v) else float(v > sources.DAILY_LIMIT))
            else:
                probs.append(p_day.get(day, np.nan))
        if cal.get("trigger_method") == "product":
            p_check = float(np.prod(probs))
        else:
            p_check = float(min(probs))
        provinces.append(
            {
                "code": code,
                "name": tl.NAMES[code],
                "observed": {str(k.date()): round(float(v), 1) for k, v in obs.tail(7).items()},
                "level_today": _level(obs, issue) if len(obs) else None,
                "level_tomorrow": _level(obs, tomorrow)
                if len(obs) and t >= issue - pd.Timedelta(days=1)
                else None,
                "forecast": [
                    {
                        "date": str(r.date.date()),
                        "h": int(r.h),
                        "pm10": round(float(r.pm10), 1),
                        "p_above": round(float(r.p_above), 3),
                    }
                    for r in f.itertuples()
                ],
                "next_check": {
                    "date": str(c.date()),
                    "days": [str(x.date()) for x in check_days],
                    "p": None if np.isnan(p_check) else round(p_check, 3),
                },
            }
        )

    if not stations.empty:
        info = st.set_index("sensor")[["station", "town", "provincia", "lat", "lng"]]
        stations = stations.join(info, on="sensor").rename(
            columns={"pred_cal": "pm10", "p_cal": "p_above", "pm_t": "pm10_last"}
        )
        stations[["pm10", "pm10_last"]] = stations[["pm10", "pm10_last"]].round(1)
        stations["p_above"] = stations["p_above"].round(3)

    return {
        "summary": {
            "issued": str(issue.date()),
            "data_until": str(t.date()),
            "generated_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M"),
            "in_season": in_season,
            "limit": sources.DAILY_LIMIT,
            "provinces": provinces,
            "note": NOTE,
            "attribution": sources.ATTRIBUTION,
        },
        "stations": stations,
        "observed": observed,
    }


# ---------------------------------------------------------------- outputs


def _upsert(path, new: pd.DataFrame, keys: list[str]) -> None:
    if path.exists():
        old = pd.read_csv(path, dtype=str)
        new = pd.concat([old, new.astype(str)], ignore_index=True)
    new.astype(str).drop_duplicates(keys, keep="last").sort_values(keys).to_csv(path, index=False)


def write(result: dict, out=LIVE) -> None:
    hist = out / "history"
    hist.mkdir(parents=True, exist_ok=True)
    s = result["summary"]
    (out / "latest.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
    if len(result["stations"]):
        result["stations"].to_csv(out / "stations_latest.csv", index=False)

    rows = [
        {"issued": s["issued"], "data_until": s["data_until"], "province": p["code"], **f}
        for p in s["provinces"]
        for f in p["forecast"]
    ]
    if rows:
        _upsert(hist / "forecasts.csv", pd.DataFrame(rows), ["issued", "province", "h"])
    checks = [
        {
            "issued": s["issued"],
            "province": p["code"],
            "check_date": p["next_check"]["date"],
            "level_today": p["level_today"],
            "p": p["next_check"]["p"],
        }
        for p in s["provinces"]
    ]
    _upsert(hist / "checks.csv", pd.DataFrame(checks), ["issued", "province"])
    obs = result["observed"].stack().round(1).rename("pm10").reset_index()
    obs.columns = ["date", "province", "pm10"]
    obs["date"] = obs["date"].dt.date
    _upsert(hist / "observed.csv", obs, ["date", "province"])


def run(today: date | None = None) -> dict:
    today = today or datetime.now(ZoneInfo("Europe/Rome")).date()
    b = load_bundle()
    pm = fetch_pm10(sorted(b["stations"]["sensor"], key=int), today - timedelta(days=PM_DAYS))
    t = last_complete_day(pm, pd.Timestamp(today))
    hourly = fetch_weather(b["points"], t.date(), (t + pd.Timedelta(days=max(HORIZONS))).date())
    result = forecast(pm, hourly, b, pd.Timestamp(today))
    write(result)
    s = result["summary"]
    print(f"forecast issued {s['issued']} with PM10 up to {s['data_until']}; in season: {s['in_season']}")
    for p in s["provinces"]:
        fc = ", ".join(f"{f['date'][5:]}: {f['pm10']:.0f} ({f['p_above']:.0%})" for f in p["forecast"])
        print(f"  {p['name']:<16} level {p['level_today']}  {fc}  next check {p['next_check']}")
    return result
