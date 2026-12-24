"""Fix the model's drift with the validation winter (January to March 2024, real weather forecasts).

- Bias: the model predicts too high because the air keeps getting cleaner; subtract the mean error.
- Station probabilities: isotonic regression maps the classifier's score to an honest probability.
- Province probabilities: isotonic regression maps the forecast provincial mean to the probability
  that the measured provincial mean goes above the limit.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from . import paths, trafficlight
from .sources import DAILY_LIMIT

VALIDATION = ("2024-01-01", "2024-03-31")


def _iso(x: pd.Series, above: pd.Series) -> IsotonicRegression:
    return IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(x, above)


def in_validation(dates: pd.Series) -> pd.Series:
    return (dates >= VALIDATION[0]) & (dates <= VALIDATION[1])


def fit_station(df: pd.DataFrame) -> dict:
    """df: model table with columns y, pred, p_above (validation rows only)."""
    return {"bias": float((df["pred"] - df["y"]).mean()), "iso": _iso(df["p_above"], df["y"] > DAILY_LIMIT)}


def apply_station(cal: dict, df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["pred_cal"] = (df["pred"] - cal["bias"]).clip(lower=0)
    out["p_cal"] = cal["iso"].predict(df["p_above"])
    return out


def provincial_table(df: pd.DataFrame, stations: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """Forecast provincial mean (from calibrated station forecasts) next to the measured one."""
    pred = trafficlight.provincial_means(df[["sensor", "date", "pred_cal"]], stations, col="pred_cal")
    pred = pred.stack().dropna().rename("pred").reset_index()
    pred.columns = ["date", "province", "pred"]
    obs = observed.stack().dropna().rename("obs").reset_index()
    obs.columns = ["date", "province", "obs"]
    return pred.merge(obs, on=["date", "province"], how="left")


def fit_province(table: pd.DataFrame) -> IsotonicRegression:
    v = table[in_validation(table["date"]) & table["obs"].notna()]
    return _iso(v["pred"], v["obs"] > DAILY_LIMIT)


def trigger_forecasts(
    observed: pd.DataFrame,
    p_province: dict[int, pd.Series],
    start: str,
    end: str,
    method: str = "min",
) -> pd.DataFrame:
    """For each issue morning and province: probability that the next control day triggers level 1.

    observed: measured provincial means (date x province). p_province[h]: probability above the
    limit, indexed by (date, province), for forecasts h days after the last measured day.
    Only cases where at least one of the two checked days is still unknown are kept.
    """
    rows = []
    for t in pd.date_range(start, end):  # t = last day with measured PM10
        issue = t + pd.Timedelta(days=1)
        if issue.month not in (10, 11, 12, 1, 2, 3):
            continue
        c = trafficlight.next_control(issue)
        days = [c - pd.Timedelta(days=2), c - pd.Timedelta(days=1)]
        if days[1] <= t:
            continue
        for prov in observed.columns:
            ob = observed[prov]
            known = {d: ob.get(d) for d in days if d <= t}
            p_day = {d: float(p_province[(d - t).days].get((d, prov), np.nan)) for d in days if d > t}
            seen = {d: 1.0 if v > DAILY_LIMIT else 0.0 for d, v in known.items()}
            probs = [seen.get(d, p_day.get(d)) for d in days]
            p = float(np.prod(probs)) if method == "product" else float(min(probs))
            today = ob.get(t)
            pers = [seen.get(d, float(today > DAILY_LIMIT)) for d in days]
            actual = [ob.get(d) for d in days]
            rows.append(
                {
                    "t": t,
                    "control_day": c,
                    "province": prov,
                    "p": p,
                    "p_persistence": float(min(pers)) if pd.notna(today) else np.nan,
                    "triggered": all(pd.notna(a) and a > DAILY_LIMIT for a in actual),
                    "complete": all(pd.notna(a) for a in actual),
                }
            )
    return pd.DataFrame(rows)


def save(cal: dict) -> None:
    joblib.dump(cal, paths.MODELS / "calibration.joblib")


def load() -> dict:
    return joblib.load(paths.MODELS / "calibration.joblib")
