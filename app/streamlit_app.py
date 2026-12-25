"""Smog Alert Lombardia: daily PM10 forecast and anti-smog traffic light, from open data.

The forecast itself runs every morning on GitHub Actions and writes to live/.
This app only reads those files, so it starts fast and needs no model.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

LIVE = Path(os.environ.get("SMOG_LIVE_DIR", Path(__file__).resolve().parents[1] / "live"))
REPO = "https://github.com/AliHaider5577/smog-alert-lombardia"
LEVELS = {0: "🟢 No measures", 1: "🟠 Level 1", 2: "🔴 Level 2"}
DAYS_EN = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

st.set_page_config(page_title="Smog Alert Lombardia", page_icon="🌫️", layout="wide")


@st.cache_data(ttl=600)
def load():
    summary = json.loads((LIVE / "latest.json").read_text())
    stations = pd.read_csv(LIVE / "stations_latest.csv") if (LIVE / "stations_latest.csv").exists() else None
    hist = {}
    for name in ("forecasts", "observed", "checks"):
        f = LIVE / "history" / f"{name}.csv"
        hist[name] = pd.read_csv(f) if f.exists() else pd.DataFrame()
    return summary, stations, hist


def day_label(iso: str) -> str:
    d = pd.Timestamp(iso)
    return f"{DAYS_EN[d.day_of_week]} {d.day} {d.strftime('%b')}"


def pm_color(v: float) -> list[int]:
    if v < 25:
        return [46, 160, 67, 200]
    if v < 50:
        return [230, 190, 30, 200]
    if v < 75:
        return [240, 120, 30, 210]
    return [200, 30, 30, 220]


def level_text(level) -> str:
    return "not known yet" if level is None or pd.isna(level) else LEVELS[int(level)]


if not (LIVE / "latest.json").exists():
    st.title("Smog Alert Lombardia")
    st.info("No forecast yet. The first daily run will appear here.")
    st.stop()

summary, stations, hist = load()
limit = summary["limit"]
provinces = summary["provinces"]

st.title("🌫️ Smog Alert Lombardia")
st.markdown(
    "PM10 air pollution forecast for Lombardy, 1 to 3 days ahead, and the chance that each "
    "province's **anti-smog measures** (the Region's *semaforo antismog*) switch on. "
    "Built only from open data."
)
st.caption(
    f"Issued {day_label(summary['issued'])} · measured PM10 up to {day_label(summary['data_until'])} · "
    f"updated {summary['generated_utc']} UTC · daily limit {limit:.0f} µg/m³"
)

tab_now, tab_map, tab_record, tab_how = st.tabs(["Provinces", "Map", "Track record", "How it works"])

# ------------------------------------------------------------------ provinces
with tab_now:
    if not summary["in_season"]:
        st.info(
            "The anti-smog season runs from 1 October to 31 March, and the model forecasts winter days "
            "only. Forecasts start again in October."
        )
    fc_dates = sorted({f["date"] for p in provinces for f in p["forecast"]})
    rows = []
    for p in provinces:
        row = {
            "Province": p["name"],
            "Today": level_text(p["level_today"]),
            "From tomorrow": level_text(p["level_tomorrow"]),
        }
        last = list(p["observed"].items())[-1:] if p["observed"] else []
        row["Last measured"] = f"{last[0][1]:.0f}" if last else "–"
        by_date = {f["date"]: f for f in p["forecast"]}
        for d in fc_dates:
            f = by_date.get(d)
            col = day_label(d) + (" (estimate)" if d < summary["issued"] else "")
            row[col] = f"{f['pm10']:.0f}  ·  {f['p_above']:.0%}" if f else "–"
        nc = p["next_check"]
        if not summary["in_season"]:
            row["Next check"] = "season closed"
        elif p["level_tomorrow"] or p["level_today"]:
            row["Next check"] = "measures in force"
        elif nc["p"] is None:
            row["Next check"] = f"{day_label(nc['date'])}: too far ahead"
        else:
            row["Next check"] = f"{day_label(nc['date'])}: {nc['p']:.0%}"
        rows.append(row)
    table = pd.DataFrame(rows).set_index("Province")
    st.dataframe(table, width="stretch", height=35 * (len(table) + 1) + 3)
    st.caption(
        "Forecast columns: provincial average PM10 in µg/m³ · chance it goes above 50. "
        "A day marked *estimate* is already over but not measured yet. "
        "**Next check**: chance that the next Monday or Thursday check finds two days in a row above 50, "
        "which starts level-1 measures the day after. Our provincial average leaves out Sondrio and stations "
        "above 600 m, a close stand-in for the official one."
    )

    names = {p["name"]: p for p in provinces}
    choice = st.selectbox("Province detail", list(names), index=list(names).index("Milano"))
    p = names[choice]
    obs = pd.DataFrame({"date": pd.to_datetime(list(p["observed"])), "pm10": list(p["observed"].values())})
    obs["kind"] = "measured"
    fc = pd.DataFrame(p["forecast"])
    if len(fc):
        fc["date"] = pd.to_datetime(fc["date"])
        fc["kind"] = "forecast"
    both = pd.concat([obs, fc[["date", "pm10", "kind"]] if len(fc) else None], ignore_index=True)
    bars = (
        alt.Chart(both)
        .mark_bar(size=28)
        .encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%a %d %b", labelAngle=0)),
            y=alt.Y("pm10:Q", title="PM10 (µg/m³)"),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=["measured", "forecast"], range=["#5b7083", "#e8833a"]),
                title=None,
            ),
            tooltip=[alt.Tooltip("date:T", format="%a %d %b"), alt.Tooltip("pm10:Q", format=".0f"), "kind"],
        )
    )
    rule = alt.Chart(pd.DataFrame({"y": [limit]})).mark_rule(strokeDash=[4, 4], color="#c0392b").encode(y="y")
    st.altair_chart((bars + rule).properties(height=260), width="stretch")

# ------------------------------------------------------------------ map
with tab_map:
    if stations is None or stations.empty:
        st.info("No station forecasts right now (outside the October to March season).")
    else:
        dates = sorted(stations["date"].unique())
        d = st.radio("Day", dates, format_func=day_label, horizontal=True)
        s = stations[stations["date"] == d].copy()
        s["color"] = s["pm10"].apply(pm_color)
        s["pct"] = (s["p_above"] * 100).round(0)
        layer = pdk.Layer(
            "ScatterplotLayer",
            s,
            get_position="[lng, lat]",
            get_fill_color="color",
            get_radius=3500,
            radius_min_pixels=6,
            radius_max_pixels=18,
            pickable=True,
            stroked=True,
            get_line_color=[255, 255, 255],
            line_width_min_pixels=1,
        )
        view = pdk.ViewState(latitude=45.55, longitude=9.75, zoom=7.3)
        tip = {
            "html": "<b>{station}</b><br/>{town} ({provincia})<br/>forecast PM10: <b>{pm10}</b> µg/m³"
            "<br/>chance above 50: {pct}%<br/>last measured: {pm10_last}"
        }
        st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, tooltip=tip, map_style=None))
        st.caption("Colours: green below 25, yellow 25–50, orange 50–75, red above 75 µg/m³.")

# ------------------------------------------------------------------ track record
with tab_record:
    f, o = hist["forecasts"], hist["observed"]
    if f.empty or o.empty:
        st.info("The track record builds up as daily forecasts meet the measured values.")
    else:
        m = f.merge(o.rename(columns={"pm10": "measured"}), on=["date", "province"])
        if m.empty:
            st.info(f"Forecasts are logged since {f['issued'].min()}; the first ones are not measured yet.")
        else:
            m["error"] = (m["pm10"] - m["measured"]).abs()
            m["above"] = m["measured"] > limit
            st.markdown(
                f"Live forecasts since **{f['issued'].min()}**, checked against the measured "
                "provincial averages."
            )
            cols = st.columns(3)
            for c, (h, g) in zip(cols, m.groupby("h"), strict=False):
                brier = ((g["above"].astype(float) - g["p_above"]) ** 2).mean()
                c.metric(
                    f"{h} day{'s' if h > 1 else ''} ahead: average error",
                    f"{g['error'].mean():.1f} µg/m³",
                    help=f"{len(g)} forecasts · Brier score {brier:.3f} (lower is better)",
                )
            prov = st.selectbox("Province", sorted(m["province"].unique()), key="rec_prov")
            g = m[(m["province"] == prov) & (m["h"] == 1)].copy()
            g["date"] = pd.to_datetime(g["date"])
            long = g.melt(id_vars="date", value_vars=["measured", "pm10"], var_name="series", value_name="v")
            long["series"] = long["series"].map({"measured": "measured", "pm10": "forecast 1 day ahead"})
            line = (
                alt.Chart(long)
                .mark_line(point=True)
                .encode(
                    x=alt.X("date:T", title=None),
                    y=alt.Y("v:Q", title="PM10 (µg/m³)"),
                    color=alt.Color("series:N", title=None),
                )
            )
            st.altair_chart((line + rule).properties(height=280), width="stretch")
    st.markdown(
        "**Back-test** (winters 2024-25 and 2025-26, with the weather forecasts that were really "
        "available at the time): provincial average error 6.0 / 8.1 / 9.5 µg/m³ at 1 / 2 / 3 days, "
        "against 8.9 / 12.6 / 14.4 for “tomorrow = today” and 10.5 / 11.0 / 11.2 for CAMS, the official "
        "European air-quality forecast. For the next check, a Brier score of 0.042 against 0.130."
    )

# ------------------------------------------------------------------ how it works
with tab_how:
    st.markdown(
        f"""
**Every morning** a scheduled job downloads the latest daily PM10 from 67 ARPA Lombardia stations and
the weather forecast from Open-Meteo, then runs gradient-boosted tree models (one for each day ahead)
trained on the winters 2017-18 to 2022-23.

**Honest probabilities.** The raw models were a bit too sure of themselves and predicted too high,
because the air in Lombardy keeps getting cleaner. Both were corrected on January–March 2024, the
first months with archived weather forecasts.

**The traffic light** follows the regional rule (DGR XII/2634 of 2024): from October to March,
level 1 starts after two days in a row above {limit:.0f} µg/m³ in a province's average, checked on
Mondays and Thursdays; level 2 after seven days; measures stop after two clean days.
Rebuilt from open data, it matches the Region's announcements we checked (January and December 2026).

**Compared with CAMS**, the Copernicus air-quality forecast for Europe, our model's error is 42%, 29%
and 19% lower at 1, 2 and 3 days ahead for these stations. CAMS keeps more of its skill further
ahead, and a blend of the two did best of all in testing.

**Limits.** This is not an official forecast: the Region also weighs other information, and the open
station list does not mark industrial stations. Probabilities near the top are still a little high.

**Code, notebooks and full method:** [{REPO.removeprefix("https://")}]({REPO})
"""
    )
    st.caption(
        f"Data: {summary['attribution']['arpa']}. {summary['attribution']['open_meteo']}. "
        "Benchmark: contains modified Copernicus Atmosphere Monitoring Service information [2026] "
        "(CC BY 4.0); neither the European Commission nor ECMWF is responsible for any use made of it. "
        f"{summary['note']}"
    )

st.divider()
st.caption(f"{summary['note']} Made by Ali Haider · [source code]({REPO})")
