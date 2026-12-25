"""Benchmark: the official European air-quality forecast (CAMS), from the Atmosphere Data Store.

Data: CAMS European air quality forecasts, ensemble median, 0.1 degree grid, run every day at
00 UTC for 4 days ahead. Licence: CC BY 4.0 (since 2 July 2025). Three-year rolling archive.
Credit: "Generated using Copernicus Atmosphere Monitoring Service information [year]".

Setup (once): make a free account at ads.atmosphere.copernicus.eu, accept the dataset licence on
its page, and put your API key in the .env file of this project (never in code or on GitHub):

    ADS_API_KEY=your-key

Then:
    smog-data cams-test   # one day, to check that the key and the file format work
    smog-data cams        # the test winters, one month per request
    smog-data cams-clean  # daily PM10 forecast at each station -> data/clean/cams_daily.parquet

Only a small box around Lombardy is downloaded, and only PM10 at the surface.
"""

from __future__ import annotations

import os
import re
import tempfile
import time
import zipfile
from datetime import date

import pandas as pd

from . import paths

DATASET = "cams-europe-air-quality-forecasts"
ADS_URL = "https://ads.atmosphere.copernicus.eu/api"
AREA = [46.7, 8.4, 44.6, 11.5]  # north, west, south, east: Lombardy plus a margin
LEAD_HOURS = range(0, 72)  # lead days 0, 1 and 2 (our horizons 1, 2 and 3)
WINTERS = [  # validation months, then the two test winters
    (date(2024, 1, 1), date(2024, 3, 31)),
    (date(2024, 10, 1), date(2025, 3, 31)),
    (date(2025, 10, 1), date(2026, 3, 31)),
]
CREDIT = "Generated using Copernicus Atmosphere Monitoring Service information (CC BY 4.0)"
CAMS_DIR = paths.RAW / "cams"


def api_key() -> str:
    key = os.environ.get("ADS_API_KEY")
    env = paths.ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("ADS_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    if not key:
        raise SystemExit("No ADS_API_KEY found. Put it in the .env file of the project (see cams.py).")
    return key


def request(start: date, end: date) -> dict:
    return {
        "variable": ["particulate_matter_10um"],
        "model": ["ensemble"],
        "level": ["0"],
        "type": ["forecast"],
        "time": ["00:00"],
        "date": [f"{start.isoformat()}/{end.isoformat()}"],
        "leadtime_hour": [str(h) for h in LEAD_HOURS],
        "data_format": "netcdf_zip",
        "area": AREA,
    }


def months(start: date, end: date) -> list[tuple[date, date]]:
    out = []
    for p in pd.period_range(start, end, freq="M"):
        a = max(start, p.start_time.date())
        b = min(end, p.end_time.date())
        out.append((a, b))
    return out


def _client():
    import cdsapi

    return cdsapi.Client(url=ADS_URL, key=api_key(), quiet=True)


def test() -> None:
    """Download one day and print what is inside, so the reader can be checked."""
    CAMS_DIR.mkdir(parents=True, exist_ok=True)
    target = CAMS_DIR / "test_2025-01-15_16.zip"
    _client().retrieve(DATASET, request(date(2025, 1, 15), date(2025, 1, 16)), str(target))
    print(f"downloaded {target} ({target.stat().st_size / 1e3:.0f} kB)")
    describe(target)


def describe(path) -> None:
    import zipfile

    import xarray as xr

    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            print("file in zip:", name)
            z.extract(name, CAMS_DIR / "test2")
            ds = xr.open_dataset(CAMS_DIR / "test2" / name, decode_times=False)
            print(ds)
            for c in ds.coords:
                print(c, ds[c].values[:3], "...", ds[c].values[-3:], ds[c].attrs)


def download() -> None:
    """All test winters, one month per request. Skips months already downloaded."""
    CAMS_DIR.mkdir(parents=True, exist_ok=True)
    client = _client()
    for start, end in WINTERS:
        for a, b in months(start, end):
            target = CAMS_DIR / f"pm10_{a:%Y-%m-%d}_{b:%Y-%m-%d}.zip"
            if target.exists():
                print(f"  {target.name} already there")
                continue
            print(f"  asking for {a} to {b} (the data store queues requests; this can take minutes)")
            tmp = target.with_suffix(".part")
            try:
                client.retrieve(DATASET, request(a, b), str(tmp))
            except Exception as e:  # e.g. a month that has left the 3-year archive
                print(f"  could not get {a} to {b}: {str(e)[:200]}")
                continue
            tmp.rename(target)
            print(f"  saved {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
            time.sleep(5)


# ---------------------------------------------------------------- reading the files


def run_date(ds, name: str) -> pd.Timestamp:
    """Day of the 00 UTC run, from the file's FORECAST note ("Europe, 20250115+[0H_71H]") or name."""
    m = re.search(r"(\d{8})\+", str(ds.attrs.get("FORECAST", ""))) or re.search(r"(\d{4}-\d{2}-\d{2})", name)
    if not m:
        raise ValueError(f"cannot tell the run date of {name}")
    return pd.Timestamp(m.group(1))


def nearest_cells(lat, lng, stations: pd.DataFrame) -> pd.DataFrame:
    st = stations.dropna(subset=["lat", "lng"])
    return pd.DataFrame(
        {
            "sensor": st["sensor"].values,
            "i": [int(abs(lat - y).argmin()) for y in st["lat"]],
            "j": [int(abs(lng - x).argmin()) for x in st["lng"]],
        }
    )


def daily_from_file(path, stations: pd.DataFrame, name: str = "") -> pd.DataFrame:
    """One forecast file -> one row per sensor and local (Italian) day: lead day 0, 1, 2."""
    import xarray as xr

    with xr.open_dataset(path, decode_times=False) as ds:
        run = run_date(ds, name or str(path))
        lead = ds["time"].values.astype(int)
        arr = ds["pm10_conc"].values[:, 0]  # (lead hour, lat, lon)
        cells = nearest_cells(ds["latitude"].values, ds["longitude"].values, stations)
    valid = (run.tz_localize("UTC") + pd.to_timedelta(lead, unit="h")).tz_convert("Europe/Rome")
    local_day = valid.tz_localize(None).normalize()
    frames = []
    for c in cells.itertuples():
        frames.append(pd.DataFrame({"sensor": c.sensor, "date": local_day, "v": arr[:, c.i, c.j]}))
    h = pd.concat(frames, ignore_index=True)
    g = h.groupby(["sensor", "date"])["v"].agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= 20]
    g["run"] = run
    g["lead_day"] = (g["date"] - run).dt.days
    g = g[g["lead_day"].between(0, 2)]
    return g.rename(columns={"mean": "cams"})[["sensor", "run", "date", "lead_day", "cams"]]


def read_zip(path, stations: pd.DataFrame) -> pd.DataFrame:
    out = []
    with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory() as tmp:
        for name in z.namelist():
            if name.endswith(".nc"):
                out.append(daily_from_file(z.extract(name, tmp), stations, name))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def clean() -> pd.DataFrame:
    stations = pd.read_parquet(paths.CLEAN / "stations.parquet")
    stations = stations[stations["active"]]
    files = sorted(CAMS_DIR.glob("pm10_*.zip"))
    if not files:
        raise SystemExit("no CAMS files yet: run smog-data cams first")
    df = pd.concat([read_zip(f, stations) for f in files], ignore_index=True)
    df = df.drop_duplicates(["sensor", "run", "date"]).sort_values(["run", "sensor", "date"])
    out = paths.CLEAN / "cams_daily.parquet"
    df.to_parquet(out, index=False)
    print(f"{len(df):,} rows, runs {df['run'].min().date()} to {df['run'].max().date()} -> {out}")
    return df
