# Step 1: data check and gap report

Smog Alert Lombardia forecasts daily PM10 at ARPA Lombardia stations 1 to 3 days ahead,
gives the probability of going over the 50 µg/m³ daily limit, and estimates whether a
province's anti-smog measures will be switched on at the next official check.

Checked on 24 December 2026. Every input is open data with a licence that allows reuse
and republishing.

## 1. Data sources and licences

| Source | What it gives | Period | Licence |
| --- | --- | --- | --- |
| ARPA Lombardia, `Dati sensori aria 2010-2017` (`nr8w-tj77`) | Pollutant measurements by sensor | 2010 to 2017 | CC0 1.0 (public domain) |
| ARPA Lombardia, `Dati sensori aria dal 2018` (`g2hp-ar79`) | Same, validated | 2018-01-01 to 2026-01-01, ~21.5 M rows | CC0 1.0 |
| ARPA Lombardia, `Dati sensori aria` (`nicp-bhqi`) | Same, current year, provisional | 2026-01-01 to today, ~2.7 M rows | CC0 1.0 |
| ARPA Lombardia, `Stazioni qualità dell'aria` (`ib47-atvt`) | Sensor registry: station, pollutant, province, town, coordinates, start/stop | all | CC0 1.0 |
| Open-Meteo Historical Weather API | Weather reanalysis (ERA5, IFS analysis) | 1940 to today | CC BY 4.0 |
| Open-Meteo Previous Runs API | Real weather forecasts at a fixed lead time (1 to 7 days) | most models from Jan 2024 | CC BY 4.0 |
| Open-Meteo Air Quality API (CAMS European forecast) | PM10 forecast at ~11 km, 4 days ahead, used as a benchmark | from Oct 2023 | Copernicus/CAMS, attribution required (to confirm in step 2) |

All ARPA datasets are on the Regione Lombardia open data portal (dati.lombardia.it, a
Socrata portal). They can be filtered and downloaded through its API
(`https://www.dati.lombardia.it/resource/<id>.csv`), so we download only the PM10 sensors,
not the 21 M rows.

### Measurement table (all three yearly datasets share it)

| Column | Meaning |
| --- | --- |
| `idsensore` | Sensor id (one pollutant at one station) |
| `data` | Date and time. PM10 and PM2.5 are daily averages; other pollutants are hourly |
| `valore` | Value; `-9999` = invalid; a missing row = no data |
| `stato` | `VA` valid, `NA` not valid. Current-year data can change until validation ends on 30 March of the next year |
| `idoperatore` | `1` = mean value |

### Registry (`ib47-atvt`)

Fields: `idsensore, nometiposensore, unitamisura, idstazione, nomestazione, quota, provincia,
comune, storico, datastart, datastop, utm_nord, utm_est, lat, lng`.
`storico = S` marks a sensor that no longer works.

- PM10 reference-method sensors (`PM10 (SM2005)`): **67 active**, 28 closed.
- **Holes in the open archive** (found in notebook 01 and checked with counts on the portal):
  five sensors with full 2024 data have only one row in 2025 (Milano v.Marche, Bergamo
  v.Garibaldi, Brescia v.Tartaglia, San Rocco al Porto, Mezzana Bigli), and a few sensors have
  no data from 2018 to 2025 (for example Monza Parco). Models train only where history exists.
- PM2.5: 39 active, 7 closed. NO2: 86 active. These are possible extra features.

Example: sensor 6956 is PM10 at "Milano Verziere" (MI), working since 2001-11-01.

## 2. The rule we model: the anti-smog "traffic light"

From 1 October to 31 March, Regione Lombardia switches on temporary measures (traffic and
heating limits) by province:

- **Level 1 (orange):** after **2 consecutive days** above 50 µg/m³ of PM10 at the reference
  station, checked on **Monday and Thursday** (control days) over the 2 previous days.
  Measures start the next day (Tuesday or Friday).
- **Level 2 (red):** after **7 consecutive days** above the limit.
- The trigger used to be 4 consecutive days (DGR XI/3606 of 2020). It is 2 days in current
  ordinances, so the rule history must be checked before simulating past seasons.
- Official status per province: infoaria.regione.lombardia.it.

To find in step 2: the reference station(s) used for each province, and the date the trigger
changed from 4 to 2 days.

## 3. What already exists (gap analysis)

| Who | What | What is missing for a citizen or a city |
| --- | --- | --- |
| ARPA Lombardia | Official daily bulletin and pollutant maps with forecasts up to 3 days, based on chemical transport models | No open archive of past forecasts, no published accuracy, no probability of triggering the measures |
| CAMS (Copernicus) | European PM10 forecast, ~11 km grid | Not station-level; known to struggle with Po Valley winter peaks |
| Research (e.g. Cecchetti et al., neural networks for PM10 in Milan; data-fusion papers on Lombardy; spatio-temporal PM2.5 models) | Methods and case studies | Mostly one-off studies; no open, updated tool |
| ARPALData (R package) and small GitHub projects (e.g. Milan trends and 2020 lockdown analysis) | Data download and descriptive analysis | No forecasting of exceedances or of the traffic light |

**Our angle:**

1. Forecast every PM10 station 1 to 3 days ahead with honest probability of exceedance.
2. Turn station forecasts into the **official traffic-light rule**: "chance that Milan's
   level-1 measures start on Tuesday".
3. Compare openly with simple baselines and with the CAMS forecast, using **real weather
   forecasts** for the test period, not the weather that actually happened.
4. A public dashboard that updates every day, all on open data.

## 4. Key design decisions

- **No cheating with weather.** Training (2018 to 2023) uses weather reanalysis, because past
  forecasts are not archived before 2024. The test (2024 onwards) uses real forecasts from
  the Previous Runs API at the right lead time. We report both, so the cost of forecast
  error is visible.
- **Time split by winter season**, since exceedances happen almost only from October to March.
- **Baselines first:** persistence (tomorrow = today), climatology (same station, same week),
  and CAMS. The model must beat them.
- **Rare events:** report precision, recall and Brier score for exceedance, plus calibration
  (does "70%" really happen 70% of the time?).
- **Polite downloads:** the user runs the download script on his own computer; it filters
  to PM10 sensors and pauses between pages.

## 5. Sources

- [Dati sensori aria, current year](https://www.dati.lombardia.it/Ambiente/Dati-sensori-aria/nicp-bhqi)
- [Dati sensori aria dal 2018](https://www.dati.lombardia.it/d/g2hp-ar79)
- [Dati sensori aria 2010-2017](https://www.dati.lombardia.it/Ambiente/Dati-sensori-aria-2010-2017/nr8w-tj77)
- [Stazioni qualità dell'aria](https://www.dati.lombardia.it/d/ib47-atvt)
- [Open-Meteo Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api),
  [Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api),
  [Air Quality API](https://open-meteo.com/en/docs/air-quality-api),
  [terms](https://open-meteo.com/en/terms)
- [Regione Lombardia FAQ on temporary measures (July 2025)](https://www.regione.lombardia.it/content/dam/rl/canali-tematici-servizi/06-ambiente-e-territorio/20-qualita-dell-aria/red-misure-permanenti-per-migliorare-qualita-aria/allegati/1_FAQ+aggiornamento+28+luglio+2025.pdf)
- [DGR XI/3606 of 28/09/2020 (old 4-day rule)](https://www.assolombarda.it/servizi/mobilita-e-trasporti/documenti/regione-lombardia-limitazioni-circolazione-veicoli-piu-inquinanti)
- [Cecchetti et al., neural networks for PM10 in Milan](https://people.idsia.ch/~giorgio/pdf/ceccarti.pdf)
- [Data fusion to improve air quality forecasts in Lombardy (Atmosphere, 2020)](https://doi.org/10.3390/atmos11030244)
- [ARPALData R package](https://cran.r-project.org/web/packages/ARPALData/refman/ARPALData.html)
- [Milan air quality trends (GitHub)](https://github.com/xunzag/AQI-proj)
