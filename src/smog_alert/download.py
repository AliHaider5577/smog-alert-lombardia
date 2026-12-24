"""Polite downloader for ARPA Lombardia PM10 data. Run it on your own computer:

    smog-data registry      # sensor list
    smog-data pm10          # all PM10 measurements, 2010 to today

Files go to data/raw/. Downloads pause between pages and retry gently on errors.
"""

from __future__ import annotations

import io
import time

import pandas as pd
import requests

from . import paths, sources

PAGE = 50_000
PAUSE_S = 1.0
HEADERS = {"User-Agent": "smog-alert-lombardia (portfolio project; github.com/AliHaider5577)"}


def _get(url: str, params: dict | None = None, tries: int = 4) -> str:
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=120)
            if r.status_code == 200:
                return r.text
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
        except requests.RequestException:
            if attempt == tries - 1:
                raise
        time.sleep(5 * 2**attempt)
    raise RuntimeError(f"giving up on {url}")


def registry() -> pd.DataFrame:
    text = _get(sources.resource_url(sources.REGISTRY), {"$limit": "5000"})
    df = pd.read_csv(io.StringIO(text), dtype=str)
    df = df.drop(columns=[c for c in df.columns if c.startswith(":@") or c == "location"], errors="ignore")
    out = paths.RAW / "registry.csv"
    df.to_csv(out, index=False)
    print(f"registry: {len(df)} sensors -> {out}")
    return df


def pm10_sensor_ids(reg: pd.DataFrame) -> list[str]:
    return sorted(reg.loc[reg["nometiposensore"] == sources.PM10_TYPE, "idsensore"].unique(), key=int)


def measurements(dataset_id: str, sensor_ids: list[str]) -> pd.DataFrame:
    where = sources.sensor_filter(sensor_ids)
    frames, offset = [], 0
    while True:
        text = _get(sources.resource_url(dataset_id), sources.page_params(where, PAGE, offset))
        page = pd.read_csv(io.StringIO(text), dtype=str)
        frames.append(page)
        print(f"  {dataset_id}: {offset + len(page):,} rows")
        if len(page) < PAGE:
            break
        offset += PAGE
        time.sleep(PAUSE_S)
    return pd.concat(frames, ignore_index=True)


def pm10() -> None:
    reg_file = paths.RAW / "registry.csv"
    reg = pd.read_csv(reg_file, dtype=str) if reg_file.exists() else registry()
    ids = pm10_sensor_ids(reg)
    print(f"{len(ids)} PM10 sensors (active and closed)")
    for name, dataset_id in sources.MEASUREMENTS.items():
        df = measurements(dataset_id, ids)
        out = paths.RAW / f"pm10_{name}.parquet"
        df.to_parquet(out, index=False)
        print(f"{name}: {len(df):,} rows -> {out}")
