import numpy as np
import pandas as pd

from smog_alert import calibrate


def test_station_calibration_removes_bias_and_maps_probabilities():
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 100, 500)
    df = pd.DataFrame({"y": y, "pred": y + 5, "p_above": np.clip((y - 20) / 60, 0, 1)})
    cal = calibrate.fit_station(df)
    assert abs(cal["bias"] - 5) < 1e-9
    out = calibrate.apply_station(cal, df)
    assert np.allclose(out["pred_cal"], df["y"].clip(lower=0))
    assert out["p_cal"].between(0, 1).all()
    assert out.loc[df["y"] > 90, "p_cal"].mean() > 0.9


def test_trigger_forecasts_use_known_days_and_forecasts():
    days = pd.date_range("2025-01-06", "2025-01-12")  # Monday .. Sunday
    observed = pd.DataFrame({"MI": [40, 70, 80, 60, 30, 30, 30]}, index=days, dtype=float)
    # Issue on Tuesday 7th (last measured day: Monday 6th). Next control: Thursday 9th,
    # which checks Tuesday 7th (h=1) and Wednesday 8th (h=2).
    p = {
        1: pd.Series({(pd.Timestamp("2025-01-07"), "MI"): 0.9}),
        2: pd.Series({(pd.Timestamp("2025-01-08"), "MI"): 0.6}),
        3: pd.Series(dtype=float),
    }
    r = calibrate.trigger_forecasts(observed, p, "2025-01-06", "2025-01-06")
    row = r.iloc[0]
    assert row["control_day"] == pd.Timestamp("2025-01-09")
    assert row["p"] == 0.6 and row["triggered"] and row["p_persistence"] == 0.0
    r2 = calibrate.trigger_forecasts(observed, p, "2025-01-06", "2025-01-06", method="product")
    assert abs(r2.iloc[0]["p"] - 0.54) < 1e-9


def test_trigger_forecasts_skip_checks_already_decided():
    days = pd.date_range("2025-01-06", "2025-01-12")
    observed = pd.DataFrame({"MI": [40] * 7}, index=days, dtype=float)
    p = {h: pd.Series(dtype=float) for h in (1, 2, 3)}
    # Last measured day Wednesday 8th: Thursday's check uses Tue and Wed, both known -> skipped
    assert calibrate.trigger_forecasts(observed, p, "2025-01-08", "2025-01-08").empty
