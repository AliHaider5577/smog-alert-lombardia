import numpy as np
import pandas as pd

from smog_alert import baselines, clean


def raw(rows):
    return pd.DataFrame(rows, columns=["idsensore", "data", "valore", "stato", "idoperatore"])


def test_measurements_drops_invalid_and_keeps_latest_duplicate():
    old = raw(
        [
            ["6956", "2025-12-31T00:00:00.000", "40", "VA", "1"],
            ["6956", "2026-01-01T00:00:00.000", "55", "VA", "1"],
            ["6956", "2025-12-30T00:00:00.000", "-9999", None, "1"],
        ]
    )
    new = raw(
        [
            ["6956", "2026-01-01T00:00:00.000", "57", "VA", "1"],
            ["6956", "2026-01-02T00:00:00.000", "12", "NA", "1"],
        ]
    )
    out = clean.measurements([old, new])
    assert list(out["date"].dt.strftime("%Y-%m-%d")) == ["2025-12-31", "2026-01-01"]
    assert list(out["value"]) == [40.0, 57.0]


def test_stations_keeps_only_reference_pm10():
    reg = pd.DataFrame(
        {
            "idsensore": ["6956", "5725"],
            "nometiposensore": ["PM10 (SM2005)", "Biossido di Azoto"],
            "idstazione": ["528", "1"],
            "nomestazione": ["Milano Verziere", "x"],
            "comune": ["Milano", "x"],
            "provincia": ["MI", "MI"],
            "lat": ["45.46", "45"],
            "lng": ["9.19", "9"],
            "quota": ["116", "1"],
            "storico": ["N", "N"],
            "datastart": ["2001-11-01T00:00:00.000", None],
            "datastop": [None, None],
        }
    )
    st = clean.stations(reg)
    assert st["sensor"].tolist() == ["6956"] and st["active"].all() and st["lat"].iloc[0] == 45.46


def test_winter_season_labels():
    s = baselines.winter_season(pd.Series(pd.to_datetime(["2024-10-01", "2025-03-31", "2025-06-01"])))
    assert s.iloc[0] == "2024-25" and s.iloc[1] == "2024-25" and pd.isna(s.iloc[2])


def test_persistence_shifts_forward():
    grid = pd.DataFrame({"a": [10.0, 60.0, 30.0]}, index=pd.date_range("2025-01-01", periods=3))
    f = baselines.persistence(grid, 1)
    assert np.isnan(f.iloc[0, 0]) and f.iloc[1, 0] == 10 and f.iloc[2, 0] == 60


def test_climatology_uses_training_period_only():
    idx = pd.date_range("2020-01-06", periods=8, freq="7D")  # all Mondays, weeks 2..9
    grid = pd.DataFrame({"a": [1.0] * 4 + [999.0] * 4}, index=idx)
    clim = baselines.climatology(grid, train_end=str(idx[3].date()))
    assert clim.iloc[:4, 0].tolist() == [1.0] * 4  # learned from training rows
    assert clim.iloc[4:, 0].isna().all()  # weeks never seen in training stay unknown


def test_scores_counts_exceedance_hits():
    y = pd.Series([60.0, 40.0, 70.0, 20.0])
    f = pd.Series([55.0, 52.0, 30.0, 25.0])
    s = baselines.scores(y, f)
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and s["n"] == 4
