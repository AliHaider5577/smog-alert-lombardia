"""Simple forecasts every model must beat, and the metrics we judge them with.

A forecast made on day t (using data up to and including t) for day t + h.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .sources import DAILY_LIMIT


def winter_season(dates: pd.Series) -> pd.Series:
    """Season label: October 2024 to March 2025 -> '2024-25'. Other months -> None."""
    d = pd.to_datetime(dates)
    start = np.where(d.dt.month >= 10, d.dt.year, d.dt.year - 1)
    label = pd.Series([f"{y}-{(y + 1) % 100:02d}" for y in start], index=d.index)
    return label.where(d.dt.month.isin([10, 11, 12, 1, 2, 3]))


def to_grid(pm: pd.DataFrame) -> pd.DataFrame:
    """Daily table: one row per date, one column per sensor (NaN where missing)."""
    g = pm.pivot(index="date", columns="sensor", values="value")
    return g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="D"))


def persistence(grid: pd.DataFrame, h: int) -> pd.DataFrame:
    """Forecast for day t+h = value on day t."""
    return grid.shift(h)


def climatology(grid: pd.DataFrame, train_end: str) -> pd.DataFrame:
    """Forecast = mean for the same sensor and week of year, from data up to train_end only."""
    train = grid.loc[:train_end]
    week = train.index.isocalendar().week.clip(upper=52)
    clim = train.groupby(week.values).mean()
    w = grid.index.isocalendar().week.clip(upper=52).values
    return pd.DataFrame(clim.reindex(w).values, index=grid.index, columns=grid.columns)


def climatology_prob(grid: pd.DataFrame, train_end: str, limit: float = DAILY_LIMIT) -> pd.DataFrame:
    """Probability of exceedance = share of past days above the limit, same sensor and week."""
    train = grid.loc[:train_end]
    week = train.index.isocalendar().week.clip(upper=52)
    exc = (train > limit).where(train.notna())
    p = exc.groupby(week.values).mean()
    w = grid.index.isocalendar().week.clip(upper=52).values
    return pd.DataFrame(p.reindex(w).values, index=grid.index, columns=grid.columns)


def long(df: pd.DataFrame, name: str) -> pd.Series:
    s = df.stack(future_stack=True)
    s.index.names = ["date", "sensor"]
    return s.rename(name)


def scores(y: pd.Series, f: pd.Series, limit: float = DAILY_LIMIT) -> dict:
    """MAE/RMSE on values, and precision/recall/F1 for 'above the limit'."""
    m = y.notna() & f.notna()
    y, f = y[m], f[m]
    err = f - y
    hit = (y > limit) & (f > limit)
    pred, actual = (f > limit).sum(), (y > limit).sum()
    precision = hit.sum() / pred if pred else np.nan
    recall = hit.sum() / actual if actual else np.nan
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else np.nan
    return {
        "n": int(m.sum()),
        "MAE": float(err.abs().mean()),
        "RMSE": float(np.sqrt((err**2).mean())),
        "precision": float(precision),
        "recall": float(recall),
        "F1": float(f1),
    }


def brier(y: pd.Series, p: pd.Series, limit: float = DAILY_LIMIT) -> float:
    m = y.notna() & p.notna()
    return float((((y[m] > limit).astype(float) - p[m]) ** 2).mean())
