from datetime import date

from smog_alert import cams


def test_months_split_a_winter_into_calendar_months():
    m = cams.months(date(2024, 10, 15), date(2025, 1, 10))
    assert m[0] == (date(2024, 10, 15), date(2024, 10, 31))
    assert m[-1] == (date(2025, 1, 1), date(2025, 1, 10))
    assert len(m) == 4


def test_request_asks_only_surface_pm10_over_lombardy():
    r = cams.request(date(2025, 1, 1), date(2025, 1, 31))
    assert r["variable"] == ["particulate_matter_10um"] and r["level"] == ["0"]
    assert r["date"] == ["2025-01-01/2025-01-31"]
    assert len(r["leadtime_hour"]) == 72 and r["area"][0] > r["area"][2]
