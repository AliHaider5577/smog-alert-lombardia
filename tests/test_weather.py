from datetime import date

import pandas as pd

from smog_alert import weather


def test_points_group_nearby_active_stations():
    st = pd.DataFrame(
        {
            "sensor": ["1", "2", "3", "4"],
            "lat": [45.46, 45.48, 45.70, 45.46],
            "lng": [9.19, 9.21, 10.20, 9.19],
            "active": [True, True, True, False],
        }
    )
    pts, sp = weather.weather_points(st)
    assert len(pts) == 2 and set(sp["sensor"]) == {"1", "2", "3"}
    milan = pts.loc[pts["n_stations"] == 2].iloc[0]
    assert abs(milan["lat"] - 45.47) < 1e-6


def test_seasons_are_winter_windows_clipped_to_yesterday():
    s = weather.seasons(2024, date(2025, 1, 10))
    assert s == [("2024-25", date(2024, 9, 25), date(2025, 1, 9))]
    s = weather.seasons(2023, date(2026, 12, 24))
    assert [x[0] for x in s] == ["2023-24", "2024-25", "2025-26", "2026-27"]
    assert s[1][2] == date(2025, 4, 5)


def test_forecast_params_ask_for_each_lead_day():
    p = weather.forecast_params(45.5, 9.2, date(2024, 1, 1), date(2024, 1, 31))
    names = p["hourly"].split(",")
    assert len(names) == len(weather.VARIABLES) * 3
    assert "temperature_2m_previous_day1" in names and "cloud_cover_previous_day3" in names
    assert p["timezone"] == "Europe/Rome"


def test_call_weight_follows_open_meteo_rules():
    p = weather.history_params(45.5, 9.2, date(2024, 1, 1), date(2024, 1, 28))
    assert weather.call_weight(p) == 4.0  # 28 days, 8 variables
    f = weather.forecast_params(45.5, 9.2, date(2024, 1, 1), date(2024, 1, 7))
    assert weather.call_weight(f) == 2.4  # 7 days, 24 variables


def test_month_chunks_cover_the_range_without_gaps():
    c = weather.month_chunks(date(2024, 12, 20), date(2025, 2, 3))
    assert c == [
        (date(2024, 12, 20), date(2024, 12, 31)),
        (date(2025, 1, 1), date(2025, 1, 31)),
        (date(2025, 2, 1), date(2025, 2, 3)),
    ]
