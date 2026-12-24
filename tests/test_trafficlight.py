import math

import pandas as pd

from smog_alert import trafficlight as tl


def series(values, start="2025-01-06"):  # 2025-01-06 is a Monday
    return pd.Series(values, index=pd.date_range(start, periods=len(values)), dtype=float)


def test_level_one_starts_after_a_thursday_check_of_two_bad_days():
    # Mon..Sun: Tue and Wed above the limit -> Thursday check -> active from Friday
    v = series([30, 60, 70, 40, 40, 40, 40])
    s = tl.simulate(v)
    assert s.loc["2025-01-09"] == 0  # Thursday: decided today
    assert s.loc["2025-01-10"] == 1  # Friday: measures in force


def test_two_bad_days_between_checks_do_not_trigger():
    # Thu and Fri above, but the Monday check looks at Sat and Sun (clean)
    v = series([30, 30, 30, 60, 60, 20, 20, 30, 30])
    assert tl.simulate(v).max() == 0


def test_measures_stop_after_two_clean_days():
    v = series([30, 60, 70, 40, 30, 30, 30, 30])
    s = tl.simulate(v)
    assert s.loc["2025-01-10"] == 1
    assert s.loc["2025-01-11"] == 1  # Thu 40 and Fri 30 are known on Saturday morning
    assert s.loc["2025-01-12"] == 0


def test_level_two_after_seven_bad_days():
    v = series([60] * 12)
    s = tl.simulate(v)
    assert s.loc["2025-01-09"] == 0  # first possible check is Thursday
    assert s.loc["2025-01-10"] == 1
    assert s.loc["2025-01-13"] == 1  # Monday check: 7 bad days in a row
    assert s.loc["2025-01-14"] == 2


def test_rule_is_off_outside_the_winter_season():
    v = series([80] * 10, start="2025-05-05")
    assert tl.simulate(v).max() == 0


def test_next_control_day():
    assert tl.next_control(pd.Timestamp("2025-01-07")) == pd.Timestamp("2025-01-09")  # Tue -> Thu
    assert tl.next_control(pd.Timestamp("2025-01-10")) == pd.Timestamp("2025-01-13")  # Fri -> Mon
    assert tl.next_control(pd.Timestamp("2025-01-13")) == pd.Timestamp("2025-01-13")


def test_trigger_probability_mixes_known_and_forecast_days():
    a, b = pd.Timestamp("2025-01-11"), pd.Timestamp("2025-01-12")
    assert tl.trigger_probability({a: 70}, {b: 0.6}, [a, b]) == 0.6
    assert tl.trigger_probability({a: 30}, {b: 0.9}, [a, b]) == 0.0
    assert tl.trigger_probability({}, {a: 0.8, b: 0.5}, [a, b]) == 0.5
    assert math.isnan(tl.trigger_probability({}, {}, [a, b]))


def test_provincial_means_skip_mountain_stations_and_sondrio():
    st = pd.DataFrame(
        {
            "sensor": ["1", "2", "3", "4"],
            "provincia": ["MI", "MI", "LC", "SO"],
            "quota": [120, 130, 1194, 300],
        }
    )
    vals = pd.DataFrame(
        {"sensor": ["1", "2", "3", "4"], "date": pd.Timestamp("2025-01-06"), "value": [40, 60, 10, 90]}
    )
    m = tl.provincial_means(vals, st)
    assert m.loc["2025-01-06", "MI"] == 50 and pd.isna(m.loc["2025-01-06", "LC"])
    assert "SO" not in m.columns
