"""Gradient-boosted trees: one regressor (PM10 value) and one classifier (above the limit) per horizon."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import paths
from .baselines import scores
from .sources import DAILY_LIMIT

PARAMS = {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 31, "random_state": 0}


def fit(train: pd.DataFrame, cols: list[str]) -> dict:
    reg = HistGradientBoostingRegressor(**PARAMS).fit(train[cols], train["y"])
    clf = HistGradientBoostingClassifier(**PARAMS).fit(train[cols], train["y"] > DAILY_LIMIT)
    return {"reg": reg, "clf": clf, "cols": cols}


def predict(m: dict, df: pd.DataFrame) -> pd.DataFrame:
    x = df[m["cols"]]
    return pd.DataFrame(
        {"pred": m["reg"].predict(x), "p_above": m["clf"].predict_proba(x)[:, 1]},
        index=df.index,
    )


def evaluate(df: pd.DataFrame, value: pd.Series, prob: pd.Series | None) -> dict:
    s = scores(df["y"], value)
    if prob is not None:
        s["Brier"] = float((((df["y"] > DAILY_LIMIT).astype(float) - prob) ** 2).mean())
    return s


def reliability(y: pd.Series, p: pd.Series, bins: int = 10) -> pd.DataFrame:
    """Share of days really above the limit, for each band of predicted probability."""
    band = pd.cut(p, np.linspace(0, 1, bins + 1), include_lowest=True)
    out = pd.DataFrame({"band": band, "p": p, "hit": (y > DAILY_LIMIT).astype(float)})
    g = out.groupby("band", observed=True)
    return g.agg(predicted=("p", "mean"), observed=("hit", "mean"), n=("hit", "size"))


def save(models: dict[int, dict]) -> None:
    joblib.dump(models, paths.MODELS / "pm10_models.joblib")


def load() -> dict[int, dict]:
    return joblib.load(paths.MODELS / "pm10_models.joblib")
