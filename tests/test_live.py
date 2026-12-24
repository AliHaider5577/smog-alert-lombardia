import json

import numpy as np
import pandas as pd

from smog_alert import live


def _pm(days, counts):
    rows = []
    for d, n in zip(days, counts, strict=True):
        rows += [{"sensor": str(i), "date": d, "value": 30.0} for i in range(n)]
    return pd.DataFrame(rows)


def test_last_complete_day_skips_a_day_still_filling_up():
    days = pd.date_range("2025-01-01", "2025-01-10")
    pm = _pm(days, [60] * 9 + [20])
    assert live.last_complete_day(pm, pd.Timestamp("2025-01-11")) == pd.Timestamp("2025-01-09")
    pm = _pm(days, [60] * 9 + [55])
    assert live.last_complete_day(pm, pd.Timestamp("2025-01-11")) == pd.Timestamp("2025-01-10")


def test_next_check_is_the_first_one_not_decided_yet():
    # Tuesday 14 Jan 2025, data up to Monday: Thursday's check looks at Tue and Wed
    assert live.next_check(pd.Timestamp("2025-01-13"), pd.Timestamp("2025-01-14")) == pd.Timestamp(
        "2025-01-16"
    )
    # Thursday, data up to Wednesday: today's check is already decided, so the next is Monday
    assert live.next_check(pd.Timestamp("2025-01-15"), pd.Timestamp("2025-01-16")) == pd.Timestamp(
        "2025-01-20"
    )
    # Monday, data up to Sunday: today's check is decided, the next is Thursday
    assert live.next_check(pd.Timestamp("2025-01-19"), pd.Timestamp("2025-01-20")) == pd.Timestamp(
        "2025-01-23"
    )


def test_weather_params_ask_all_points_in_one_request():
    pts = pd.DataFrame({"point": ["a", "b"], "lat": [45.1, 45.6], "lng": [9.2, 10.1]})
    p = live.weather_params(pts, pd.Timestamp("2025-01-10").date(), pd.Timestamp("2025-01-13").date())
    assert p["latitude"] == "45.1,45.6" and p["longitude"] == "9.2,10.1"
    assert p["timezone"] == "Europe/Rome" and p["end_date"] == "2025-01-13"


def test_write_keeps_one_row_per_issue_day(tmp_path):
    def result(issued, value):
        prov = {
            "code": "MI",
            "name": "Milano",
            "observed": {},
            "level_today": 0,
            "level_tomorrow": 0,
            "forecast": [{"date": "2025-01-15", "h": 1, "pm10": value, "p_above": 0.5}],
            "next_check": {"date": "2025-01-16", "days": [], "p": 0.4},
        }
        obs = pd.DataFrame({"MI": [40.0]}, index=pd.DatetimeIndex(["2025-01-13"], name="date"))
        return {
            "summary": {"issued": issued, "data_until": "2025-01-13", "provinces": [prov]},
            "stations": pd.DataFrame(),
            "observed": obs,
        }

    live.write(result("2025-01-14", 55.0), tmp_path)
    live.write(result("2025-01-14", 57.0), tmp_path)  # a second run on the same day replaces the first
    live.write(result("2025-01-15", 60.0), tmp_path)
    f = pd.read_csv(tmp_path / "history" / "forecasts.csv")
    assert list(f["pm10"]) == [57.0, 60.0]
    assert len(pd.read_csv(tmp_path / "history" / "observed.csv")) == 1
    assert json.loads((tmp_path / "latest.json").read_text())["issued"] == "2025-01-15"
    assert not np.isnan(pd.read_csv(tmp_path / "history" / "checks.csv")["p"]).any()
