# Smog Alert Lombardia

**PM10 air-pollution forecast for Lombardy, 1 to 3 days ahead, with the chance that each province's anti-smog measures switch on. Built only from open data, tested on unseen winters, updated every morning.**

[![Live app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://smog-alert-lombardia.streamlit.app)
[![CI](https://github.com/AliHaider5577/smog-alert-lombardia/actions/workflows/ci.yml/badge.svg)](https://github.com/AliHaider5577/smog-alert-lombardia/actions/workflows/ci.yml)
[![Daily forecast](https://github.com/AliHaider5577/smog-alert-lombardia/actions/workflows/daily.yml/badge.svg)](https://github.com/AliHaider5577/smog-alert-lombardia/actions/workflows/daily.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Full write-up:** [learnaiwithali.com/projects/smog-alert-lombardia](https://learnaiwithali.com/projects/smog-alert-lombardia/)

![Provinces tab of the live app](docs/images/app_provinces.jpg)

## Why

Lombardy has some of the worst winter air in Europe. When a province's average PM10 stays above
the EU limit of 50 µg/m³ for two days, Regione Lombardia switches on traffic and heating limits
(the *semaforo antismog*). Official forecasts exist, but none of them is open, checked against
the past, and turned into the question people ask: **will the measures start?**

## Results

Test winters 2024-25 and 2025-26, never seen in training. The model only uses the weather
forecasts that were really available on the morning it would have run.

Mean absolute error of the provincial average PM10 (µg/m³, lower is better):

| Days ahead | Tomorrow = today | CAMS (official EU forecast) | This model | Blend of the two |
|---|---|---|---|---|
| 1 | 8.9 | 10.5 | **6.0** | **5.7** |
| 2 | 12.7 | 11.0 | **8.1** | **7.2** |
| 3 | 14.5 | 11.2 | **9.6** | **8.2** |

- **42%, 29% and 19% lower error than CAMS** (Copernicus) at station level, at 1, 2 and 3 days ahead.
- **Honest probabilities:** after isotonic recalibration, a forecast of 85% above the limit comes true about 81% of the time.
- **Next anti-smog check:** Brier score 0.042 against 0.130 for "tomorrow = today", over 2,849 forecasts.
- **The regional rule, rebuilt from open data,** matches the Region's announcements checked in January and December 2026.

### When the level jumps

The same one-day test, split by how much the provincial average really changed from the day before
(4,004 province-days):

| Real change in one day | Cases | Tomorrow = today | CAMS | This model | Blend |
|---|---|---|---|---|---|
| Under 5 µg/m³ | 1,489 | **2.3** | 10.2 | 4.0 | 4.2 |
| 5 to 10 | 1,143 | 7.2 | 10.7 | 4.8 | **4.7** |
| 10 to 20 | 1,026 | 13.8 | 10.4 | 7.5 | **6.7** |
| 20 or more | 346 | 28.7 | **11.2** | 14.0 | 12.3 |

On jumps of 20 or more, the model gets the direction right 97% of the time but underestimates the
size, and CAMS is better. Sudden rises are the hardest (112 cases): 19.6 for this model, 15.4 for
CAMS. "Tomorrow = today" wins on calm days and loses on big jumps by definition, so CAMS is the
fairer comparison here.

When CAMS itself *predicts* a jump of 20 or more, though (951 cases), its error is 19.6 against 7.5 for
this model and 7.0 for the blend, because only 22% of those jumps really happen. So its win on real
jumps cannot be used in advance.

## How it works

```mermaid
flowchart LR
  subgraph once["Built once (notebooks 01 to 03)"]
    A[ARPA PM10 + Open-Meteo weather] --> B[Clean and join] --> C[45 features] --> D[Gradient boosting<br/>1, 2, 3 days ahead] --> E[Bias fix + isotonic<br/>calibration]
  end
  subgraph daily["Every morning (GitHub Actions)"]
    F[Last 35 days of PM10<br/>+ weather forecast] --> G[Forecast] --> H[Provinces +<br/>traffic light] --> I[live/ JSON and CSV]
  end
  E -- model bundle --> G
  I --> J[Streamlit app]
```

1. **Data:** daily PM10 from 95 ARPA Lombardia sensors (2010 to today) and hourly weather at 14 points that cover all stations.
2. **Features (45):** recent PM10 at the station and across the region, the station's place and usual level, weather today and on the target day, weather change, calendar.
3. **Models:** scikit-learn HistGradientBoosting, a regressor for the value and a classifier for the chance above 50, one pair per horizon.
4. **Honest testing:** time-based splits (train 2017-18 to 2022-23, validate January to March 2024, test the next two winters) and real archived weather forecasts.
5. **Calibration:** the air keeps getting cleaner, so the raw model ran about 3 µg/m³ high and was overconfident. A bias fix and isotonic regression, fitted on the validation months, correct both.
6. **Traffic light:** the regional rule (DGR XII/2634 of 2024: two days above 50 checked on Mondays and Thursdays, level 2 after seven days, stop after two clean days) turns forecasts into the chance that the next check starts measures.
7. **Production:** GitHub Actions runs `smog-data forecast` every morning and commits the results; the Streamlit app only reads those files.

![Map tab of the live app](docs/images/app_map.jpg)

## Notebooks

| Notebook | What it answers |
|---|---|
| [01 Data and baselines](notebooks/01_data_and_baselines.ipynb) | How clean is the open data, and how good are simple forecasts? |
| [02 Weather and first model](notebooks/02_weather_and_first_model.ipynb) | How much do weather forecasts help, and which features matter? |
| [03 Calibration and traffic light](notebooks/03_calibration_and_traffic_light.ipynb) | Can the probabilities be trusted, and can we forecast the anti-smog check? |
| [04 Comparison with CAMS](notebooks/04_cams_benchmark.ipynb) | Is the model better than the official European forecast? |

The data sources, licences and a review of existing forecasts are in
[docs/01_data_and_gap_report.md](docs/01_data_and_gap_report.md).

## Run it yourself

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest

# open data (polite downloads, a few minutes)
smog-data registry
smog-data pm10
smog-data clean
smog-data weather-history
smog-data weather-forecasts

# then run notebooks 01 to 03, and:
smog-data bundle      # pack the trained models into live/model/
smog-data forecast    # today's forecast -> live/

# the app
pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py
```

The CAMS comparison needs a free Atmosphere Data Store account: put `ADS_API_KEY=...` in a local
`.env` file, then `pip install -e ".[cams]"`, `smog-data cams` and `smog-data cams-clean`.

## Project structure

```
src/smog_alert/
  sources.py, download.py, clean.py   open data portal, polite downloads, cleaning
  weather.py, features.py             Open-Meteo weather, the 45 features
  model.py, calibrate.py              gradient boosting, bias fix, isotonic recalibration
  trafficlight.py                     the regional anti-smog rule
  live.py                             model bundle and the daily forecast
  cams.py                             CAMS download and reader (benchmark)
app/streamlit_app.py                  dashboard (reads live/ only)
live/                                 daily results and their history, written by GitHub Actions
notebooks/                            analysis, generated by tools/build_notebooks.py
tests/                                42 pytest tests
```

## Data and licences

| Source | Used for | Licence |
|---|---|---|
| ARPA Lombardia, via [dati.lombardia.it](https://www.dati.lombardia.it) | PM10 measurements and station list | CC0 1.0 |
| [Open-Meteo](https://open-meteo.com) | Past weather, archived and live weather forecasts | CC BY 4.0 |
| [CAMS European air quality forecasts](https://ads.atmosphere.copernicus.eu/datasets/cams-europe-air-quality-forecasts), Copernicus Atmosphere Data Store | Benchmark only | CC BY 4.0 |

Contains modified Copernicus Atmosphere Monitoring Service information [2026]. Neither the
European Commission nor ECMWF is responsible for any use that may be made of the Copernicus
information or data it contains. Raw data is never committed to this repository. Open-Meteo's
free API is for non-commercial use.

## Limits

- Not an official forecast. The anti-smog decisions are published by Regione Lombardia, which can also weigh other information.
- The provincial average is a close stand-in for the official one: the open station list does not mark industrial stations.
- Only three months of archived weather forecasts were available for calibration; probabilities at the very top are still a little high.
- Sudden jumps are hard: when the level changes by 20 µg/m³ or more in a day, CAMS is more accurate one day ahead (see Results).
- The model has no atmospheric chemistry. CAMS keeps more skill further ahead, which is why the blend helps.

## Author

Ali Haider, [learnaiwithali.com](https://learnaiwithali.com) · [GitHub](https://github.com/AliHaider5577)

Code under the [MIT licence](LICENSE). Data keeps its own licence (see above).
