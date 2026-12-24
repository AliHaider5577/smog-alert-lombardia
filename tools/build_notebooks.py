"""Build notebooks from the cell lists below.

    python tools/build_notebooks.py 01     # builds notebooks/01_*.ipynb only

Always pass the notebook number: building overwrites that notebook and its saved outputs.
"""

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


NB01 = [
    md("""
# 01: PM10 data and the baselines to beat

**Question:** how polluted is Lombardy's air, when, and how good are the simplest forecasts?

Data: ARPA Lombardia daily PM10 at reference stations, 2010 to today
(Regione Lombardia open data, CC0 1.0, public domain).

Plan:
1. Clean the raw downloads (invalid values, duplicates).
2. Look at the data: trend over years, season, missing days, how much today tells about tomorrow.
3. Score two baselines on the test winters. Every later model must beat them.
"""),
    code("""
import matplotlib.pyplot as plt
import pandas as pd

from smog_alert import baselines, clean
from smog_alert.sources import DAILY_LIMIT

pd.set_option("display.width", 140)
st, pm = clean.build()
print(f"{len(st)} PM10 sensors ({st.active.sum()} active), {len(pm):,} valid daily values")
print("from", pm.date.min().date(), "to", pm.date.max().date())
"""),
    md("## 1. Stations\nActive reference PM10 sensors by province."),
    code("""
active = st[st.active]
active.groupby("provincia").size().sort_values(ascending=False).to_frame("active sensors").T
"""),
    md(
        "## 2. Is the air getting better?\nYearly mean PM10 and share of days above the 50 µg/m³ limit (all sensors)."
    ),
    code("""
pm["year"] = pm.date.dt.year
yearly = pm.groupby("year").agg(mean=("value", "mean"), above=("value", lambda s: (s > DAILY_LIMIT).mean()))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
yearly["mean"].plot(ax=ax[0], marker="o", title="Mean PM10 (µg/m³)")
(100 * yearly["above"]).plot(ax=ax[1], marker="o", color="tab:red", title="Days above 50 µg/m³ (%)")
for a in ax:
    a.grid(alpha=0.3)
    a.set_xlabel("")
plt.tight_layout()
yearly.round(3).T
"""),
    md("## 3. When does it happen?\nShare of days above the limit by month: the problem is a winter one."),
    code("""
pm["month"] = pm.date.dt.month
monthly = pm[pm.year >= 2018].groupby("month")["value"].apply(lambda s: 100 * (s > DAILY_LIMIT).mean())
title = "Days above 50 µg/m³ by month, 2018 to today (%)"
ax = monthly.plot.bar(color="tab:red", figsize=(8, 3), title=title)
ax.set_xlabel("month")
ax.grid(axis="y", alpha=0.3)
monthly.round(1).to_frame("% above").T
"""),
    md("""
## 4. Missing data
Number of sensors with at least 200 valid days, per year. A drop means data is missing in the
open archive itself (we checked the counts directly on the portal), not in our download.
"""),
    code("""
per_year = pm.pivot_table(index="sensor", columns="year", values="value", aggfunc="size").fillna(0)
(per_year >= 200).sum().to_frame("sensors with 200+ days").T
"""),
    code("""
gaps = per_year.loc[(per_year.loc[:, 2024] >= 200) & (per_year.loc[:, 2025] < 200), [2023, 2024, 2025, 2026]]
gaps.index = gaps.index.map(st.set_index("sensor").station)
print("sensors with data in 2024 but (almost) none in 2025:")
gaps.astype(int)
"""),
    md(
        "## 5. How much does today tell about tomorrow?\nCorrelation between PM10 on day t and day t + h, winter days."
    ),
    code("""
grid = baselines.to_grid(pm)  # one row per day, one column per sensor
w = grid.loc["2018-10-01":]
w = w[baselines.winter_season(w.index.to_series()).notna().values]
acf = {h: baselines.long(w, "y").corr(baselines.long(w.shift(h), "x")) for h in range(1, 8)}
pd.Series(acf, name="correlation").round(3).to_frame().T
"""),
    md("""
## 6. Baselines on the test winters

Split by winter season (October to March), so the test is in the future of the training data:

| Part | Winters |
| --- | --- |
| Train | 2018-19 to 2022-23 |
| Validation | 2023-24 |
| Test | 2024-25 and 2025-26 |

Baselines, for horizons of 1, 2 and 3 days:
- **Persistence:** the value of day t + h equals the value of day t.
- **Climatology:** the average for the same sensor and week of the year, from the training years only.
"""),
    code("""
TRAIN_END = "2023-06-30"
TEST = ["2024-25", "2025-26"]
season = baselines.winter_season(grid.index.to_series())
y = baselines.long(grid, "y")
in_test = season.isin(TEST)
test_dates = set(grid.index[in_test.values])
keep = y.index.get_level_values("date").isin(test_dates)

clim = baselines.long(baselines.climatology(grid, TRAIN_END), "f")
rows = []
for h in (1, 2, 3):
    pers = baselines.long(baselines.persistence(grid, h), "f")
    rows.append({"baseline": "persistence", "h": h, **baselines.scores(y[keep], pers[keep])})
    rows.append({"baseline": "climatology", "h": h, **baselines.scores(y[keep], clim[keep])})
res = pd.DataFrame(rows).set_index(["baseline", "h"])
res.round(3)
"""),
    md(
        "**Probability of exceedance.** Brier score (lower is better) for the climatology probability, and for a 'yes/no' persistence forecast."
    ),
    code("""
p_clim = baselines.long(baselines.climatology_prob(grid, TRAIN_END), "p")
rows = []
for h in (1, 2, 3):
    p_pers = baselines.long((baselines.persistence(grid, h) > DAILY_LIMIT).astype(float)
                            .where(baselines.persistence(grid, h).notna()), "p")
    rows.append({"h": h, "climatology": baselines.brier(y[keep], p_clim[keep]),
                 "persistence (0/1)": baselines.brier(y[keep], p_pers[keep])})
base_rate = (y[keep].dropna() > DAILY_LIMIT).mean()
print(f"test winter days above the limit: {base_rate:.1%}")
pd.DataFrame(rows).set_index("h").round(4)
"""),
    md("""
## What we learned

1. **The air is cleaner, but winter is still a problem.** Mean PM10 fell from about 39 µg/m³
   (2011) to about 26 (2023 to 2026), and days above the limit from about 25% to 7 to 11%.
   Almost all of them fall from October to March: about a third of January days go over 50.
2. **The open archive has holes.** Most sensors are complete, but a few have no 2025 data at
   all in the archive (for example Milano v.Marche), and some have no data from 2018 to 2025.
   We keep this visible and train only where history exists.
3. **Today says a lot about tomorrow, and little about the day after.** The correlation drops
   from 0.74 at one day to 0.40 at three days. Weather forecasts must fill that gap.
4. **Persistence is the baseline to beat.** On the 2024-25 and 2025-26 winters it predicts
   tomorrow with an MAE of about 9.6 µg/m³ and finds about 59% of the days above the limit
   (F1 0.59). It gets worse fast: F1 0.43 at two days and 0.36 at three.
5. **Climatology alone is weak** (MAE about 16, F1 0.26) but gives a fair probability baseline
   (Brier 0.161). Persistence used as a yes/no probability is better at one day (0.135) and
   worse at two and three days.

Next: notebook 02 adds weather (Open-Meteo) and trains the first model.
"""),
]

NB02 = [
    md("""
# 02: Weather features and the first model

**Question:** with weather forecasts, can a model beat "tomorrow = today"?

Timing, so the model never sees the future: the forecast is issued on the morning of day
t + 1, when ARPA has published PM10 up to day t. We forecast day t + h, for h = 1, 2, 3.

Weather for the target day comes from two sources:
- **history:** the weather that really happened (reanalysis). Used for training, because
  past forecasts are only archived from January 2024. In a test it is an optimistic upper bound.
- **forecast:** the real forecast issued on day t for the target day (Open-Meteo Previous Runs).
  This is what the model would really have had: the honest test.

Weather data by Open-Meteo.com (CC BY 4.0). PM10: ARPA Lombardia (CC0 1.0).
"""),
    code("""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from smog_alert import baselines, features, model, paths
from smog_alert.sources import DAILY_LIMIT

pd.set_option("display.width", 140)
st = pd.read_parquet(paths.CLEAN / "stations.parquet")
pm = pd.read_parquet(paths.CLEAN / "pm10_daily.parquet")
sp = pd.read_csv(paths.RAW / "weather" / "sensor_points.csv", dtype=str)
w_hist, w_fc = features.load_weather()
print(f"weather: {len(w_hist):,} point-days of history, {len(w_fc[1]):,} of forecasts per lead")
"""),
    md("""
## 1. How wrong are the weather forecasts?
Mean absolute error of the forecast daily values against what really happened, winters 2024 to today.
"""),
    code("""
rows = []
for h in (1, 2, 3):
    m = w_fc[h].merge(w_hist, on=["point", "date"], suffixes=("_fc", ""))
    rows.append({"lead (days)": h, **{c: (m[f"{c}_fc"] - m[c]).abs().mean() for c in
                 ["t_mean", "t_range", "wind_mean", "precip", "pressure", "rh_mean"]}})
pd.DataFrame(rows).set_index("lead (days)").round(2)
"""),
    md("""
## 2. Build the tables and train

Same split as notebook 01: train on the winters 2017-18 to 2022-23, test on 2024-25 and 2025-26.
One regressor (the PM10 value) and one classifier (above 50 µg/m³ or not) per horizon,
both gradient-boosted trees (scikit-learn HistGradientBoosting).

Features: PM10 today and the two days before, 7-day mean, the regional average and share of
stations above the limit today, the station's own winter average from training years, its
position and altitude, today's weather, the target day's weather and the change between them,
day of year, day of week, holidays.
"""),
    code("""
TRAIN_END = "2023-06-30"
TRAIN = ["2017-18", "2018-19", "2019-20", "2020-21", "2021-22", "2022-23"]
TEST = ["2024-25", "2025-26"]

models, tables = {}, {}
for h in (1, 2, 3):
    d_hist = features.build(pm, st, sp, w_hist, w_hist, h, TRAIN_END)
    d_fc = features.build(pm, st, sp, w_hist, w_fc[h], h, TRAIN_END)
    cols = features.feature_columns(d_hist)
    train = d_hist[d_hist.season.isin(TRAIN)]
    models[h] = model.fit(train, cols)
    tables[h] = {"history": d_hist[d_hist.season.isin(TEST)], "forecast": d_fc[d_fc.season.isin(TEST)]}
    print(f"h={h}: {len(train):,} training rows, {len(tables[h]['forecast']):,} test rows, {len(cols)} features")
"""),
    md("## 3. Results on the test winters"),
    code("""
clim_p = baselines.long(baselines.climatology_prob(baselines.to_grid(pm), TRAIN_END), "p")
rows = []
for h in (1, 2, 3):
    te = tables[h]["forecast"]
    pers_p = (te.pm_t > DAILY_LIMIT).astype(float)
    cp = clim_p.reindex(pd.MultiIndex.from_frame(te[["date", "sensor"]])).values
    rows.append({"h": h, "method": "persistence", **model.evaluate(te, te.pm_t, pers_p)})
    rows.append({"h": h, "method": "climatology", **model.evaluate(te, te.station_mean, pd.Series(cp, index=te.index))})
    for source in ("history", "forecast"):
        t = tables[h][source]
        p = model.predict(models[h], t)
        rows.append({"h": h, "method": f"model, {source} weather", **model.evaluate(t, p.pred, p.p_above)})
results = pd.DataFrame(rows).set_index(["h", "method"]).drop(columns="n")
results.round(3)
"""),
    code("""
honest = results.xs("model, forecast weather", level="method")
pers = results.xs("persistence", level="method")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
pd.DataFrame({"persistence": pers.MAE, "model (real forecasts)": honest.MAE}).plot.bar(ax=ax[0], rot=0)
ax[0].set_title("Mean error (µg/m³), lower is better")
pd.DataFrame({"persistence": pers.F1, "model (real forecasts)": honest.F1}).plot.bar(ax=ax[1], rot=0)
ax[1].set_title("F1 for days above 50 µg/m³, higher is better")
for a in ax:
    a.set_xlabel("days ahead")
    a.grid(axis="y", alpha=0.3)
plt.tight_layout()
"""),
    md("""
## 4. Are the probabilities honest?
When the model says "70% chance above the limit", does it happen about 70% of the time?
Tomorrow's forecast (h = 1), real weather forecasts, test winters.
"""),
    code("""
te = tables[1]["forecast"]
p = model.predict(models[1], te)
rel = model.reliability(te.y, p.p_above)
ax = rel.plot(x="predicted", y="observed", marker="o", figsize=(4.5, 4), legend=False,
              title="Reliability, h = 1")
ax.plot([0, 1], [0, 1], "--", color="grey")
ax.set_xlabel("predicted probability")
ax.set_ylabel("share really above the limit")
rel.round(3)
"""),
    md(
        "## 5. What drives the forecast?\nPermutation importance (drop in R² when a feature is shuffled), on a sample of test rows."
    ),
    code("""
imp = {}
for h in (1, 3):
    t = tables[h]["forecast"].sample(4000, random_state=0)
    r = permutation_importance(models[h]["reg"], t[models[h]["cols"]], t.y, n_repeats=3, random_state=0)
    imp[f"h={h}"] = pd.Series(r.importances_mean, index=models[h]["cols"])
imp = pd.DataFrame(imp).sort_values("h=3", ascending=False)
imp.head(12).round(3)
"""),
    md(
        "## 6. One station, one winter\nMilano Verziere, winter 2025-26: what happened and what the model said the day before."
    ),
    code("""
sensor = st.loc[st.station == "Milano Verziere", "sensor"].iloc[0]
te = tables[1]["forecast"]
one = te[(te.sensor == sensor) & (te.season == "2025-26")].copy()
one["pred"] = model.predict(models[1], one)["pred"]
ax = one.set_index("date")[["y", "pred"]].rename(columns={"y": "measured", "pred": "forecast (1 day ahead)"}).plot(
    figsize=(10, 3.3), title="Milano Verziere, PM10 (µg/m³)")
ax.axhline(DAILY_LIMIT, color="tab:red", lw=1, ls="--")
ax.grid(alpha=0.3)
"""),
    code("""
model.save(models)
print("saved", paths.MODELS / "pm10_models.joblib")
"""),
    md("""
## What we learned

1. **Weather forecasts are good but not perfect.** One day ahead, the daily mean temperature is
   off by about 0.9 °C and the wind by about 1.7 km/h; errors grow a little with the lead time.
2. **The model clearly beats persistence, with real forecasts.** Tomorrow: mean error 7.5 vs
   9.6 µg/m³, F1 0.68 vs 0.59. In three days: 11.4 vs 14.7, F1 0.53 vs 0.36. The gain grows with
   the horizon, because that is where weather matters most.
3. **Using real forecasts costs little.** Compared with "perfect" weather, the honest model
   loses only 0.3 to 0.6 µg/m³ of error and up to 0.03 of F1.
4. **Tomorrow depends on today; three days out depends on the weather.** At h = 1 today's PM10
   dominates. At h = 3 rain, pressure (stable high-pressure days trap smog), the last week's
   level and humidity changes matter most.
5. **The probabilities are too confident.** When the model says 75%, it happens about 58% of the
   time. The model also predicts about 3 µg/m³ too high on the test winters. Likely reason: the
   air keeps getting cleaner, so a model trained on 2017 to 2023 expects too much smog.
   Notebook 03 fixes this by recalibrating on the 2023-24 winter, then turns station forecasts
   into the anti-smog traffic light for each province.
"""),
]

NOTEBOOKS = {
    "01": ("01_data_and_baselines.ipynb", NB01),
    "02": ("02_weather_and_first_model.ipynb", NB02),
}


def build(key):
    name, cells = NOTEBOOKS[key]
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NB.mkdir(exist_ok=True)
    nbf.write(nb, NB / name)
    print("wrote", NB / name)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Pass a notebook number, e.g. python tools/build_notebooks.py 01")
    for k in sys.argv[1:]:
        build(k)
