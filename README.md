# Smog Alert Lombardia

Open-data forecasts of PM10 air pollution for Lombardy, 1 to 3 days ahead, with the
probability of going over the 50 µg/m³ daily limit and of the province's anti-smog
measures being switched on.

**Status:** step 4 of 6 (daily forecast and dashboard). See [docs/01_data_and_gap_report.md](docs/01_data_and_gap_report.md).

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

## Daily forecast and dashboard

- `smog-data bundle` packs the trained models into `live/model/` (run once, after notebook 03).
- `smog-data forecast` downloads the latest PM10 and the weather forecast, then writes
  `live/latest.json`, `live/stations_latest.csv` and a growing log in `live/history/`.
- GitHub Actions runs the forecast every morning (`.github/workflows/daily.yml`) and commits the results.
- The Streamlit app (`app/streamlit_app.py`) only reads those files:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

Weather comes from Open-Meteo's free API, which is for non-commercial use.
This is a portfolio project, not an official forecast: the official anti-smog decisions are
published by Regione Lombardia.

## Licence

Code: MIT. Data keeps its own licence (see above).
