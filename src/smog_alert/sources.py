"""Where the open data lives. All ARPA Lombardia datasets are CC0 1.0 (public domain)."""

PORTAL = "https://www.dati.lombardia.it"

# Socrata dataset ids on dati.lombardia.it
REGISTRY = "ib47-atvt"  # Stazioni qualita' dell'aria (sensor registry)
MEASUREMENTS = {
    "2010-2017": "nr8w-tj77",  # Dati sensori aria 2010-2017
    "2018-2025": "g2hp-ar79",  # Dati sensori aria dal 2018 (validated)
    "current": "nicp-bhqi",  # Dati sensori aria, current year (provisional)
}

PM10_TYPE = "PM10 (SM2005)"  # reference-method PM10 sensors
INVALID_VALUE = -9999
DAILY_LIMIT = 50.0  # ug/m3, PM10 daily limit value

ATTRIBUTION = {
    "arpa": "ARPA Lombardia, via Regione Lombardia open data (CC0 1.0)",
    "open_meteo": "Weather data by Open-Meteo.com (CC BY 4.0)",
}


def resource_url(dataset_id: str, fmt: str = "csv") -> str:
    return f"{PORTAL}/resource/{dataset_id}.{fmt}"


def sensor_filter(sensor_ids: list[str]) -> str:
    """SoQL $where clause selecting the given sensors."""
    if not sensor_ids:
        raise ValueError("no sensors given")
    for s in sensor_ids:
        if not str(s).isdigit():
            raise ValueError(f"bad sensor id: {s!r}")
    ids = ",".join(f"'{s}'" for s in sensor_ids)
    return f"idsensore in({ids})"


def page_params(where: str, limit: int, offset: int) -> dict[str, str]:
    """Query parameters for one page, in a stable order so paging never skips rows."""
    return {
        "$where": where,
        "$order": "data,idsensore",
        "$limit": str(limit),
        "$offset": str(offset),
    }
