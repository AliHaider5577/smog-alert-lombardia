"""Turn the raw ARPA downloads into two clean tables:

- stations: one row per PM10 sensor (registry fields, numeric coordinates)
- pm10: one row per sensor and day (date, value), invalid values removed, no duplicates
"""

from __future__ import annotations

import pandas as pd

from . import paths, sources

# Later datasets win when the same sensor and day appear twice (they hold the newest values).
RAW_FILES = ["pm10_2010-2017.parquet", "pm10_2018-2025.parquet", "pm10_current.parquet"]


def stations(reg: pd.DataFrame) -> pd.DataFrame:
    st = reg.loc[reg["nometiposensore"] == sources.PM10_TYPE].copy()
    st = st.rename(columns={"idsensore": "sensor", "nomestazione": "station", "comune": "town"})
    for c in ("lat", "lng", "quota"):
        st[c] = pd.to_numeric(st[c], errors="coerce")
    st["active"] = st["storico"].eq("N")
    st["datastart"] = pd.to_datetime(st["datastart"], errors="coerce").dt.date
    st["datastop"] = pd.to_datetime(st["datastop"], errors="coerce").dt.date
    cols = [
        "sensor",
        "idstazione",
        "station",
        "town",
        "provincia",
        "lat",
        "lng",
        "quota",
        "active",
        "datastart",
        "datastop",
    ]
    return st[cols].sort_values("sensor", key=lambda s: s.astype(int)).reset_index(drop=True)


def measurements(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate raw frames (oldest first), drop invalid rows, keep the latest copy of duplicates."""
    parts = []
    for order, f in enumerate(frames):
        f = f[["idsensore", "data", "valore", "stato"]].copy()
        f["_order"] = order
        parts.append(f)
    d = pd.concat(parts, ignore_index=True)
    d["value"] = pd.to_numeric(d["valore"], errors="coerce")
    d["date"] = pd.to_datetime(d["data"], errors="coerce").dt.normalize()
    ok = d["value"].ge(0) & d["value"].ne(sources.INVALID_VALUE) & d["stato"].eq("VA") & d["date"].notna()
    d = d.loc[ok]
    d = d.sort_values(["idsensore", "date", "_order"]).drop_duplicates(["idsensore", "date"], keep="last")
    out = d.rename(columns={"idsensore": "sensor"})[["sensor", "date", "value"]]
    return out.reset_index(drop=True)


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    reg = pd.read_csv(paths.RAW / "registry.csv", dtype=str)
    st = stations(reg)
    pm = measurements([pd.read_parquet(paths.RAW / f) for f in RAW_FILES])
    pm = pm[pm["sensor"].isin(st["sensor"])]
    st.to_parquet(paths.CLEAN / "stations.parquet", index=False)
    pm.to_parquet(paths.CLEAN / "pm10_daily.parquet", index=False)
    return st, pm
