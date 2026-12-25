# Smog Alert Lombardia

Open-data forecasts of PM10 air pollution for Lombardy, 1 to 3 days ahead, with the
probability of going over the 50 µg/m³ daily limit and of the province's anti-smog
measures being switched on.

**Status:** step 5 of 6 (live forecast, compared with the official European forecast).

**Live app:** https://smog-alert-lombardia.streamlit.app

See [docs/01_data_and_gap_report.md](docs/01_data_and_gap_report.md).

## Data (all open)

- Air quality: ARPA Lombardia via Regione Lombardia open data, CC0 1.0 (public domain).
- Weather: Open-Meteo.com, CC BY 4.0.
- Benchmark only: CAMS European air quality forecasts, Copernicus Atmosphere Data Store, CC BY 4.0.
  Contains modified Copernicus Atmosphere Monitoring Service information [2026]. Neither the
  European Commission nor ECMWF is responsible for any use that may be made of the Copernicus
  information or data it contains.

## Get the data

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
smog-data registry
smog-data pm10
pytest
```

## Results (test winters 2024-25 and 2025-26)

Mean absolute error of the provincial average PM10, in µg/m³, using only the weather forecasts
that were really available at the time:

| Days ahead | Tomorrow = today | CAMS (official EU forecast) | Our model | Blend |
|---|---|---|---|---|
| 1 | 8.9 | 10.5 | 6.0 | 5.7 |
| 2 | 12.7 | 11.0 | 8.1 | 7.2 |
| 3 | 14.5 | 11.2 | 9.6 | 8.2 |

The anti-smog rule rebuilt from open data matches the Region's announcements we checked. For the
next Monday or Thursday check, the model's Brier score is 0.042 against 0.130 for "tomorrow = today".
Details in the notebooks: 01 data and baselines, 02 weather and first model, 03 calibration and
traffic light, 04 comparison with CAMS.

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
