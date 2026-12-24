# Smog Alert Lombardia

Open-data forecasts of PM10 air pollution for Lombardy, 1 to 3 days ahead, with the
probability of going over the 50 µg/m³ daily limit and of the province's anti-smog
measures being switched on.

**Status:** step 3 of 6 (forecast model and traffic light done). See [docs/01_data_and_gap_report.md](docs/01_data_and_gap_report.md).

## Data (all open)

- Air quality: ARPA Lombardia via Regione Lombardia open data, CC0 1.0 (public domain).
- Weather: Open-Meteo.com, CC BY 4.0.

## Get the data

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
smog-data registry
smog-data pm10
pytest
```

## Licence

Code: MIT. Data keeps its own licence (see above).
