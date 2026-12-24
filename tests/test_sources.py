import pandas as pd
import pytest

from smog_alert import download, sources


def test_sensor_filter_quotes_ids():
    assert sources.sensor_filter(["6956", "17290"]) == "idsensore in('6956','17290')"


@pytest.mark.parametrize("bad", ["6956'); drop", "abc", ""])
def test_sensor_filter_rejects_bad_ids(bad):
    with pytest.raises(ValueError):
        sources.sensor_filter([bad])


def test_sensor_filter_rejects_empty():
    with pytest.raises(ValueError):
        sources.sensor_filter([])


def test_page_params_are_stably_ordered():
    p = sources.page_params("x", 10, 20)
    assert p["$order"] == "data,idsensore"
    assert (p["$limit"], p["$offset"]) == ("10", "20")


def test_pm10_sensor_ids_keeps_only_reference_pm10():
    reg = pd.DataFrame(
        {
            "idsensore": ["6956", "17290", "5725", "12609"],
            "nometiposensore": ["PM10 (SM2005)", "PM10 (SM2005)", "Biossido di Azoto", "Cadmio"],
        }
    )
    assert download.pm10_sensor_ids(reg) == ["6956", "17290"]


def test_urls_point_to_the_open_portal():
    assert sources.resource_url("ib47-atvt") == "https://www.dati.lombardia.it/resource/ib47-atvt.csv"
