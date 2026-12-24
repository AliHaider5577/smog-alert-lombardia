import numpy as np
import pandas as pd

from smog_alert import features, model


def hourly(point, start, days, temp=5.0, suffix=""):
    t = pd.date_range(start, periods=24 * days, freq="h")
    d = {"point": point, "time": t}
    for v in features.VARIABLES:
        d[f"{v}{suffix}"] = 1.0
    d[f"temperature_2m{suffix}"] = temp + np.tile(np.arange(24) / 23, days)  # range of 1 degree a day
    d[f"wind_direction_10m{suffix}"] = 180.0  # wind from the south blows north: v > 0
    return pd.DataFrame(d)


def test_daily_weather_aggregates_and_renames_forecast_columns():
    d = features.daily_weather(hourly("p", "2025-01-01", 2, suffix="_previous_day2"), "_previous_day2")
    assert len(d) == 2 and set(features.DAILY) <= set(d.columns)
    row = d.iloc[0]
    assert abs(row["t_range"] - 1.0) < 1e-9 and row["precip"] == 24.0 and row["v_mean"] > 0.99


def test_daily_weather_drops_incomplete_days():
    h = hourly("p", "2025-01-01", 1).iloc[:10]
    assert features.daily_weather(h).empty


def small_world():
    dates = pd.date_range("2024-12-01", "2025-01-31")
    pm = pd.DataFrame({"sensor": "1", "date": dates, "value": np.arange(len(dates), dtype=float)})
    st = pd.DataFrame({"sensor": ["1"], "lat": [45.5], "lng": [9.2], "quota": [120.0], "provincia": ["MI"]})
    sp = pd.DataFrame({"sensor": ["1"], "point": ["p"]})
    hist = features.daily_weather(hourly("p", "2024-12-01", len(dates), temp=0.0))
    fc = features.daily_weather(hourly("p", "2024-12-01", len(dates), temp=10.0))
    return pm, st, sp, hist, fc


def test_build_targets_the_future_and_uses_target_day_weather():
    pm, st, sp, hist, fc = small_world()
    df = features.build(pm, st, sp, hist, fc, h=2, train_end="2024-12-31")
    row = df[df["t"] == pd.Timestamp("2025-01-10")].iloc[0]
    day = (pd.Timestamp("2025-01-10") - pd.Timestamp("2024-12-01")).days
    assert row["pm_t"] == day and row["y"] == day + 2  # target is 2 days later
    assert row["pm_t1"] == day - 1
    assert row["t_mean_t"] < 1 and row["t_mean_d"] > 10  # today from history, target day from forecast
    assert row["date"] == pd.Timestamp("2025-01-12")


def test_station_mean_uses_training_years_only():
    pm, st, sp, hist, fc = small_world()
    df = features.build(pm, st, sp, hist, fc, h=1, train_end="2024-12-31")
    december_mean = pm[pm["date"] <= "2024-12-31"]["value"].mean()
    assert (df["station_mean"] == december_mean).all()


def test_feature_columns_never_include_the_target():
    pm, st, sp, hist, fc = small_world()
    df = features.build(pm, st, sp, hist, fc, h=1, train_end="2024-12-31")
    cols = features.feature_columns(df)
    assert "y" not in cols and "date" not in cols and "pm_t" in cols


def test_reliability_bins_probabilities():
    y = pd.Series([60, 10, 70, 20.0])
    p = pd.Series([0.9, 0.1, 0.8, 0.2])
    r = model.reliability(y, p, bins=2)
    assert r["observed"].tolist() == [0.0, 1.0] and r["n"].tolist() == [2, 2]
