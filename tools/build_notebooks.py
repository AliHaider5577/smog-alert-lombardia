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

NB03 = [
    md("""
# 03: Honest probabilities and the anti-smog traffic light

**Questions:**
1. Notebook 02's probabilities were too confident. Can we fix them?
2. Can we forecast whether a province's anti-smog measures will start at the next check?

The rule (Regione Lombardia, DGR XII/2634 of 2024, in force from 1 October 2024): from October
to March, level-1 measures start after **2 consecutive days above 50 µg/m³** of the provincial
average PM10, checked on **Mondays and Thursdays** over the two previous days. Level 2 after 7
days. Measures stop after 2 clean days. The provincial average leaves out industrial, mountain
and valley-floor stations; the open registry does not mark them, so we leave out Sondrio
province and stations above 600 m.

Splits: train 2017-18 to 2022-23 (notebook 02), **validation January to March 2024** (the first
months with archived real weather forecasts, used to calibrate and choose), **test 2024-25 and
2025-26**.
"""),
    code("""
import matplotlib.pyplot as plt
import pandas as pd

from smog_alert import baselines, calibrate, features, model, paths
from smog_alert import trafficlight as tl
from smog_alert.sources import DAILY_LIMIT

pd.set_option("display.width", 140)
st = pd.read_parquet(paths.CLEAN / "stations.parquet")
pm = pd.read_parquet(paths.CLEAN / "pm10_daily.parquet")
sp = pd.read_csv(paths.RAW / "weather" / "sensor_points.csv", dtype=str)
w_hist, w_fc = features.load_weather()
models = model.load()
TEST = ["2024-25", "2025-26"]

tables = {}
for h in (1, 2, 3):
    d = features.build(pm, st, sp, w_hist, w_fc[h], h, "2023-06-30")
    tables[h] = d.join(model.predict(models[h], d))
print({h: len(t) for h, t in tables.items()}, "rows (real weather forecasts as input)")
"""),
    md(
        "## 1. Calibrate on the validation months\nSubtract the mean error, and map scores to honest probabilities (isotonic regression)."
    ),
    code("""
cal = {"station": {}, "province": {}}
rows = []
for h in (1, 2, 3):
    d = tables[h]
    val = d[calibrate.in_validation(d.date)]
    cal["station"][h] = calibrate.fit_station(val)
    tables[h] = d = calibrate.apply_station(cal["station"][h], d)
    te = d[d.season.isin(TEST)]
    rows.append({"h": h, "bias removed": cal["station"][h]["bias"], "validation rows": len(val),
                 "MAE before": model.evaluate(te, te.pred, te.p_above)["MAE"],
                 "MAE after": model.evaluate(te, te.pred_cal, te.p_cal)["MAE"],
                 "Brier before": model.evaluate(te, te.pred, te.p_above)["Brier"],
                 "Brier after": model.evaluate(te, te.pred_cal, te.p_cal)["Brier"],
                 "F1 after": model.evaluate(te, te.pred_cal, te.p_cal)["F1"]})
pd.DataFrame(rows).set_index("h").round(3)
"""),
    code("""
te = tables[1][tables[1].season.isin(TEST)]
fig, ax = plt.subplots(figsize=(4.5, 4))
for col, label in (("p_above", "before"), ("p_cal", "after")):
    r = model.reliability(te.y, te[col])
    ax.plot(r.predicted, r.observed, marker="o", label=label)
ax.plot([0, 1], [0, 1], "--", color="grey")
ax.set(xlabel="predicted probability", ylabel="share really above the limit", title="Reliability, h = 1, test winters")
ax.legend()
model.reliability(te.y, te.p_cal).round(3)
"""),
    md("""
## 2. From stations to provinces

The provincial value is the average of the province's stations, so the forecast is the average
of the station forecasts. A second isotonic map, fitted on the validation months, turns it into
the probability that the measured provincial average goes above 50.

First a check that the rule works on open data: measured provincial averages on days when the
Region announced level-1 measures. On 17 December 2026 (a Thursday check of 15 and 16
December) the Region activated measures for Friday 18 December in Milano, Bergamo, Brescia,
Lodi, Mantova, Monza e Brianza, Pavia and Varese (Cremona was already at level 2).
"""),
    code("""
observed = tl.provincial_means(pm, st)
observed.loc["2026-12-15":"2026-12-16"].round(0).rename(columns=tl.NAMES)
"""),
    code("""
prov_tables, p_province = {}, {}
rows = []
for h in (1, 2, 3):
    t = calibrate.provincial_table(tables[h], st, observed)
    cal["province"][h] = iso = calibrate.fit_province(t)
    t["p"] = iso.predict(t.pred)
    t["season"] = baselines.winter_season(t.date).values
    prov_tables[h] = t
    p_province[h] = t.set_index(["date", "province"])["p"]
    te = t[t.season.isin(TEST) & t.obs.notna()]
    pers = observed.shift(h).stack().rename("pers")
    te = te.join(pers, on=["date", "province"])
    s_model = baselines.scores(te.obs, te.pred)
    s_pers = baselines.scores(te.obs, te.pers)
    rows.append({"h": h, "rows": len(te), "MAE persistence": s_pers["MAE"], "MAE model": s_model["MAE"],
                 "F1 persistence": s_pers["F1"], "F1 model": s_model["F1"],
                 "Brier model": ((te.obs > DAILY_LIMIT) - te.p).pow(2).mean()})
pd.DataFrame(rows).set_index("h").round(3)
"""),
    md(
        "## 3. How often were measures in force?\nThe rule simulated on measured provincial averages: days at level 1 or 2 per winter."
    ),
    code("""
states = pd.DataFrame({p: tl.simulate(observed[p].loc["2024-09-01":]) for p in tl.PROVINCES})
states["season"] = baselines.winter_season(states.index.to_series()).values
days_on = states[states.season.notna()].groupby("season")[tl.PROVINCES].agg(lambda s: (s > 0).sum())
ax = days_on.rename(columns=tl.NAMES).T.plot.barh(figsize=(8, 4.5), title="Days with anti-smog measures (simulated)")
ax.set_xlabel("days")
ax.grid(axis="x", alpha=0.3)
days_on.rename(columns=tl.NAMES).T
"""),
    md("""
## 4. Forecasting the next check

Every morning, for each province: the probability that the next Monday or Thursday check will
find two days above the limit. Days already measured count as certain; for days still ahead we
use the province forecast. Two forecast days are linked (smog lasts several days), so we
compare two ways to combine them, the smaller probability or the product, and **pick the one
that does better on the validation months**. Cases where both checked days are already
measured are left out: they are known, not forecast.
"""),
    code("""
def brier(r, col):
    r = r[r.complete & r[col].notna()]
    return ((r.triggered - r[col]) ** 2).mean()

choice = {m: brier(calibrate.trigger_forecasts(observed, p_province, *calibrate.VALIDATION, method=m), "p")
          for m in ("min", "product")}
cal["trigger_method"] = method = min(choice, key=choice.get)
print("validation Brier:", {k: round(v, 4) for k, v in choice.items()}, "-> using", method)
"""),
    code("""
trig = calibrate.trigger_forecasts(observed, p_province, "2024-09-30", "2026-03-30", method=method)
trig = trig[trig.complete & trig.p.notna() & trig.p_persistence.notna()]
trig = trig[baselines.winter_season(trig.control_day).isin(TEST).values]
rows = []
for col, name in (("p_persistence", "persistence"), ("p", "model")):
    hit = (trig[col] >= 0.5) & trig.triggered
    rows.append({"method": name, "Brier": brier(trig, col), "precision": hit.sum() / (trig[col] >= 0.5).sum(),
                 "recall": hit.sum() / trig.triggered.sum()})
print(f"{len(trig):,} forecasts of the next check; {trig.triggered.mean():.1%} of checks triggered level 1")
pd.DataFrame(rows).set_index("method").round(3)
"""),
    code("""
r = model.reliability(trig.triggered.astype(float) * 100, trig.p, bins=5)
ax = r.plot(x="predicted", y="observed", marker="o", legend=False, figsize=(4.5, 4), title="Reliability, next check")
ax.plot([0, 1], [0, 1], "--", color="grey")
ax.set(xlabel="predicted probability", ylabel="share of checks that triggered")
r.round(3)
"""),
    code("""
calibrate.save(cal)
print("saved", paths.MODELS / "calibration.joblib")
"""),
    md("""
## What we learned

- **The bias fix works.** Taking off the mean error from January to March 2024 (2.6 to 4.0 µg/m³)
  cuts station MAE on the test winters from 7.49 to 6.93 (h = 1), 9.94 to 8.85 (h = 2) and 11.36
  to 10.17 (h = 3). Brier improves at every horizon. F1 drops a little at h = 1 (0.684 to 0.668).
- **Probabilities are now honest at station level.** After isotonic recalibration a forecast of
  0.85 comes true about 81% of the time, and 0.69 about 64% (before: 0.75 came true about 58%).
- **Provinces are easier than stations.** Averaging cancels part of each station's error. The
  provincial MAE is 6.0 / 8.1 / 9.5 at h = 1 / 2 / 3, against 8.9 / 12.6 / 14.4 for persistence.
  F1 for days above 50 is 0.70 / 0.61 / 0.53 against 0.60 / 0.44 / 0.35.
- **The rule works on open data.** On 15 and 16 December 2026 the measured provincial means were
  above 50 on both days in exactly the provinces where the Region started measures on 18 December.
  Como (56, then 48) and Lecco (42) stayed below.
- **Some provinces live with measures much more.** Monza e Brianza had measures on 42 and 44 days
  in the last two winters; Lecco and Varese on almost none.
- **Forecasting the next check beats persistence clearly.** Over 2,849 forecasts on the test
  winters (8.4% triggered), Brier is 0.042 against 0.130. When the model says 50% or more, it is
  right 67% of the time (persistence 37%), and it catches 54% of the activations (persistence 80%,
  because it says "yes" far more often). Product and minimum were tied on validation.
- **Limits.** Only one validation winter (three months) is available with real weather
  forecasts. At the top end the trigger probabilities are still a bit high (0.71 predicted, 0.60
  observed). The open registry does not mark industrial stations, so our provincial average is a
  close proxy, not the official number.

**Next:** a daily pipeline and a Streamlit dashboard that shows tomorrow's map and the chance of
measures at the next check, plus a comparison with the CAMS air-quality forecast.
"""),
]

NB04 = [
    md("""
# 04: How do we compare with the official European forecast?

**Question:** is our model better than CAMS, the Copernicus air-quality forecast for Europe, for
Lombardy's PM10, 1 to 3 days ahead? And does combining the two help?

**CAMS:** the ensemble median of eleven European air-quality models, 0.1° grid (about 10 km),
run every day at 00 UTC. We take the grid cell nearest to each station and average the hours of
each Italian calendar day. Lead day 0 (the run's own day) is our h = 1, lead day 1 is h = 2,
lead day 2 is h = 3: both forecasts are made on the same morning.

**Fair test:** same stations, same days, same scores. Our model uses only the weather forecasts
that were really available. Any correction (CAMS bias, blend weight) is fitted on the validation
months (January to March 2024) and scored on the test winters 2024-25 and 2025-26.

*Contains modified Copernicus Atmosphere Monitoring Service information [2026]. Neither the
European Commission nor ECMWF is responsible for any use that may be made of the Copernicus
information or data it contains. Licence: CC BY 4.0.*
"""),
    code("""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from smog_alert import baselines, calibrate, features, model, paths
from smog_alert import trafficlight as tl
from smog_alert.sources import DAILY_LIMIT

st = pd.read_parquet(paths.CLEAN / "stations.parquet")
pm = pd.read_parquet(paths.CLEAN / "pm10_daily.parquet")
sp = pd.read_csv(paths.RAW / "weather" / "sensor_points.csv", dtype=str)
cams = pd.read_parquet(paths.CLEAN / "cams_daily.parquet")
w_hist, w_fc = features.load_weather()
models, cal = model.load(), calibrate.load()
TEST = ["2024-25", "2025-26"]
grid = baselines.to_grid(pm)
print(f"CAMS: {len(cams):,} station-days, runs {cams.run.min().date()} to {cams.run.max().date()}")
"""),
    code("""
tables = {}
for h in (1, 2, 3):
    d = features.build(pm, st, sp, w_hist, w_fc[h], h, features.TRAIN_END)
    d = calibrate.apply_station(cal["station"][h], d.join(model.predict(models[h], d)))
    c = cams[cams.lead_day == h - 1].assign(t=lambda x: x.run - pd.Timedelta(days=1))
    d = d.merge(c[["sensor", "t", "date", "cams"]], on=["sensor", "t", "date"], how="inner")
    d["persistence"] = d["pm_t"]
    val = d[calibrate.in_validation(d.date)]
    d["cams_corrected"] = (d.cams - (val.cams - val.y).mean()).clip(lower=0)
    val = d[calibrate.in_validation(d.date)]
    weights = np.linspace(0, 1, 21)
    mae = [(w * val.pred_cal + (1 - w) * val.cams_corrected - val.y).abs().mean() for w in weights]
    d["w_model"] = w = weights[int(np.argmin(mae))]
    d["blend"] = w * d.pred_cal + (1 - w) * d.cams_corrected
    tables[h] = d
    print(f"h = {h}: {len(d):,} station-days with both forecasts "
          f"({len(val):,} in validation); CAMS bias on validation {(val.cams - val.y).mean():+.1f}; "
          f"blend weight on our model {w:.2f}")
"""),
    md("## 1. Station by station"),
    code("""
METHODS = {"persistence": "tomorrow = today", "cams": "CAMS", "cams_corrected": "CAMS, bias corrected",
           "pred_cal": "our model", "blend": "blend"}
rows = []
for h, d in tables.items():
    te = d[d.season.isin(TEST)]
    for col, name in METHODS.items():
        s = baselines.scores(te.y, te[col])
        rows.append({"h": h, "method": name, "MAE": s["MAE"], "RMSE": s["RMSE"],
                     "bias": (te[col] - te.y).mean(), "F1 above 50": s["F1"], "n": len(te)})
station = pd.DataFrame(rows).set_index(["h", "method"])
station.round(2)
"""),
    code("""
fig, ax = plt.subplots(figsize=(8, 3.8))
mae = station["MAE"].unstack("method")[list(METHODS.values())]
mae.plot.bar(ax=ax, width=0.8, color=["#bbbbbb", "#7fa7d1", "#3d6fa8", "#e8833a", "#8e5bb5"])
ax.set(xlabel="days ahead", ylabel="mean absolute error (µg/m³)", title="Station forecasts, test winters")
ax.legend(frameon=False, fontsize=8, ncol=3)
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.3)
"""),
    md("## 2. Province averages (what the anti-smog rule uses)"),
    code("""
rows = []
for h, d in tables.items():
    te = d[d.season.isin(TEST)]
    obs = tl.provincial_means(te[["sensor", "date", "y"]], st, col="y").stack().rename("obs")
    for col, name in METHODS.items():
        f = tl.provincial_means(te[["sensor", "date", col]], st, col=col).stack().rename("f")
        m = pd.concat([obs, f], axis=1).dropna()
        s = baselines.scores(m.obs, m.f)
        rows.append({"h": h, "method": name, "MAE": s["MAE"], "F1 above 50": s["F1"],
                     "precision": s["precision"], "recall": s["recall"]})
province = pd.DataFrame(rows).set_index(["h", "method"])
province.round(3)
"""),
    md("""
## 3. When the level jumps

An average can hide the hard days. Here the one-day provincial test is split by how much the
measured average really changed from the day before. This split uses the real result, so it only
explains the error; nobody knows it in advance. "Tomorrow = today" wins on calm days and loses on
big jumps by definition, so CAMS is the fairer comparison.
"""),
    code("""
te = tables[1][tables[1].season.isin(TEST)]
cols = ["y", *METHODS]
jump = pd.concat({c: tl.provincial_means(te[["sensor", "date", c]], st, col=c).stack() for c in cols}, axis=1).dropna()
change = jump.y - jump.persistence
error = jump[list(METHODS)].sub(jump.y, axis=0).abs().rename(columns=METHODS)
size = pd.cut(change.abs(), [0, 5, 10, 20, np.inf], right=False,
              labels=["under 5", "5 to 10", "10 to 20", "20 or more"]).rename("real change (µg/m³)")
by_size = error.groupby(size, observed=True).mean()
by_size.insert(0, "cases", size.value_counts())
by_size.loc["20 or more, rises only"] = [(change >= 20).sum(), *error[change >= 20].mean()]
big = change.abs() >= 20
right = np.sign(jump.pred_cal - jump.persistence)[big] == np.sign(change)[big]
print(f"{len(jump):,} province-days. Jumps of 20 or more: our model has the direction right in {right.mean():.0%}")
by_size.astype({"cases": int}).round(1)
"""),
    md("""
**The same question without hindsight.** The real jump is only known afterwards. So here the days
are split by the jump that CAMS predicts, which is known in advance. The last lines test a simple
switch: use CAMS on the days when it predicts a jump of 20 or more, and our model on the others.
"""),
    code("""
predicted = (jump.cams - jump.persistence).abs()
size_cams = pd.cut(predicted, [0, 5, 10, 20, np.inf], right=False,
                   labels=["under 5", "5 to 10", "10 to 20", "20 or more"]).rename("change CAMS predicts (µg/m³)")
by_cams = error.groupby(size_cams, observed=True).mean()
by_cams.insert(0, "cases", size_cams.value_counts())
by_cams["real jump of 20 or more"] = big.groupby(size_cams, observed=True).mean()
switch = jump.cams.where(predicted >= 20, jump.pred_cal)
print(f"mean error, all days: our model {error['our model'].mean():.1f}, blend {error['blend'].mean():.1f}, "
      f"switch to CAMS on predicted jumps {(switch - jump.y).abs().mean():.1f}")
by_cams.round({**{m: 1 for m in METHODS.values()}, "real jump of 20 or more": 2})
"""),
    md(
        "## 4. One winter, one province\nMilano's provincial average in January 2025, forecasts made 2 days ahead."
    ),
    code("""
d = tables[2]
win = d[(d.date >= "2025-01-01") & (d.date <= "2025-02-15")]
cols = {"y": "measured", "pred_cal": "our model", "cams": "CAMS"}
mi = {name: tl.provincial_means(win[["sensor", "date", c]], st, col=c)["MI"] for c, name in cols.items()}
ax = pd.DataFrame(mi).plot(figsize=(9, 3.5), color=["#222222", "#e8833a", "#3d6fa8"], lw=1.8)
ax.axhline(DAILY_LIMIT, ls="--", color="#c0392b", lw=1)
ax.set(xlabel=None, ylabel="PM10 (µg/m³)", title="Milano, 2 days ahead")
ax.legend(frameon=False)
"""),
    md("""
## What we learned

- **Our model beats CAMS clearly for Lombardy's stations.** On the test winters the station error
  (MAE) is 6.9 / 8.9 / 10.2 µg/m³ at 1 / 2 / 3 days ahead, against 12.0 / 12.6 / 12.7 for CAMS:
  42%, 29% and 19% lower. For the provincial averages it is 6.0 / 8.1 / 9.6 against
  10.5 / 11.0 / 11.2.
- **CAMS predicts too high and raises too many alarms.** It is about 4 µg/m³ too high on
  average and catches 72–74% of the provincial days above 50, but only 42–44% of its warnings
  come true. Removing its bias barely helps (MAE 11.8 at 1 day), so the gap is not just an offset.
- **CAMS keeps its skill further ahead.** Its error hardly grows from 1 to 3 days, while ours does.
  At 3 days, CAMS's F1 for provincial days above 50 (0.54) is a little above our model's (0.53).
- **Combining the two is best.** A weighted average (weights chosen on January to March 2024:
  80%, 70% and 65% our model at 1, 2 and 3 days) gives the lowest error everywhere. Station MAE
  falls to 6.7 / 8.3 / 9.2, provincial MAE to 5.7 / 7.2 / 8.2, and the provincial F1 at 3 days
  rises from 0.53 to 0.57.
- **Big jumps are our model's weak point.** When the provincial average changes by 20 µg/m³ or more
  in a day (346 of 4,004 cases), its one-day error is 14.0, against 11.2 for CAMS and 12.3 for the
  blend. It gets the direction right 97% of the time but underestimates the size.
- **But CAMS's win there can't be used in advance.** When CAMS predicts a jump of 20 or more (951
  cases), only 22% of them really happen. On those days its error is 19.6, against 7.5 for our model
  and 7.0 for the blend. Switching to CAMS on those days raises the total error from 6.0 to 8.9.
- **Why this makes sense.** CAMS is a physical model on a 10 km grid for all of Europe, not tuned to
  single stations. Our model learned each station's local behaviour from years of its own data,
  but it has no chemistry and no view of air moving in from far away. The two make different
  mistakes, so they help each other.
- **Limits.** CAMS also publishes forecasts corrected at the stations themselves (its "optimised at
  observation sites" product). That would be a harder opponent, and a good next test. The CAMS day
  is built from hourly values in Italian time, and lead day 0 has 23 of its 24 hours.

**Next:** the blend needs a CAMS forecast every morning. That means adding the data store key
as a GitHub secret; possible later. For now the live app keeps our model alone.

*Contains modified Copernicus Atmosphere Monitoring Service information [2026]. Neither the
European Commission nor ECMWF is responsible for any use that may be made of the Copernicus
information or data it contains. Licence: CC BY 4.0.*
"""),
]

NOTEBOOKS = {
    "01": ("01_data_and_baselines.ipynb", NB01),
    "02": ("02_weather_and_first_model.ipynb", NB02),
    "03": ("03_calibration_and_traffic_light.ipynb", NB03),
    "04": ("04_cams_benchmark.ipynb", NB04),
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
