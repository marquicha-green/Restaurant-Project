"""
Restaurant Demand Planner: Streamlit app.

Forecasts daily guests for a restaurant from the calendar, weather and advance
reservations, then turns the forecast into staffing and prep recommendations.
The model and lookup tables in ./model are produced by notebooks/train_model.ipynb.
"""

import hashlib
import json
import math
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import holidays as holidays_lib
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import (DOW_NAMES, add_calendar_features, attach_store_profiles, compute_store_profiles,
                      to_model_matrix)

st.set_page_config(page_title="Restaurant Demand Planner", page_icon="🍽️", layout="wide")

# ---------------------------------------------------------------- header

st.markdown("""
<style>
:root {
    --bg-main: #F8F6F3;
    --bg-soft: #F3F0EC;
    --surface: #FFFFFF;
    --surface-2: #FCFBFA;

    --sidebar-bg: #E7E0D8;
    --sidebar-card: #F8F5F1;

    --text-main: #1F1F1F;
    --text-muted: #6A655F;

    --accent: #A2555F;
    --accent-dark: #8F4450;
    --accent-soft: #F7ECEE;

    --border: #DDD6CF;
    --shadow: 0 4px 14px rgba(31, 31, 31, 0.06);
    --radius: 16px;
}

/* Main app background */
[data-testid="stAppViewContainer"] {
    background: var(--bg-main);
    color: var(--text-main);
}

/* Main content area */
.main .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
    max-width: 1400px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--sidebar-bg);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child {
    background: var(--sidebar-bg);
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem;
    padding-left: 1rem;
    padding-right: 1rem;
}

/* Sidebar title text */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: var(--text-main) !important;
}

/* Sidebar expanders */
[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: var(--sidebar-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: none;
}

[data-testid="stSidebar"] [data-testid="stExpander"] details {
    background: var(--sidebar-card);
    border-radius: 14px;
}

/* Inputs / selects / number inputs */
.stTextInput > div > div > input,
.stNumberInput input,
.stDateInput input,
.stSelectbox div[data-baseweb="select"] > div,
.stMultiSelect div[data-baseweb="select"] > div,
textarea {
    background: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text-main) !important;
}

/* Radio buttons / checkbox labels */
.stRadio label,
.stCheckbox label {
    color: var(--text-main) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 1.25rem;
    border-bottom: 1px solid var(--border);
}

.stTabs [data-baseweb="tab"] {
    color: var(--text-muted);
    font-weight: 500;
    padding-left: 0;
    padding-right: 0;
}

.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}

/* App title */
.app-title {
    font-size: 2rem;
    font-weight: 700;
    color: var(--text-main);
    margin-bottom: 0.2rem;
    letter-spacing: -0.02em;
}

.app-subtitle {
    font-size: 1rem;
    color: var(--text-muted);
    margin-bottom: 1.25rem;
}

/* Restaurant summary box */
.restaurant-summary {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-left: 5px solid var(--accent);
    border-radius: var(--radius);
    padding: 16px 18px;
    box-shadow: var(--shadow);
    margin-bottom: 1.2rem;
    color: var(--text-main);
}

/* Section headers */
h1, h2, h3 {
    color: var(--text-main);
}

.section-title {
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--text-main);
    margin-bottom: 0.75rem;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 16px 18px !important;
    box-shadow: var(--shadow);
    min-height: 118px;
}

/* Metric card labels */
[data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
}

/* Metric card values */
[data-testid="stMetricValue"] {
    color: var(--text-main) !important;
    font-size: 2rem !important;
    font-weight: 700 !important;
}

/* Optional delta / helper text */
[data-testid="stMetricDelta"] {
    color: var(--accent-dark) !important;
    font-weight: 600 !important;
}

/* Slight emphasis on the first forecast card only if you want it */
.highlight-card [data-testid="stMetric"] {
    border-top: 4px solid var(--accent) !important;
}

/* Divider spacing */
hr {
    border: none;
    border-top: 1px solid var(--border);
    margin-top: 1rem;
    margin-bottom: 1rem;
}

/* Info / note boxes */
.stAlert {
    border-radius: 14px !important;
}

/* Expanders in main area */
[data-testid="stExpander"] {
    border: 1px solid var(--border);
    border-radius: 14px;
    background: var(--surface);
    box-shadow: none;
}

/* Chart area */
[data-testid="stPlotlyChart"],
[data-testid="stImage"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 10px;
    box-shadow: var(--shadow);
}

/* Make the app feel less cramped */
[data-testid="column"] > div {
    padding-bottom: 0.4rem;
}

/* Buttons */
.stButton > button {
    background: var(--accent);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 0.5rem 1rem;
}

.stButton > button:hover {
    background: var(--accent-dark);
    color: white;
}

/* Small helper text */
small, .helper-text {
    color: var(--text-muted);
}


/* ================================================
   CUSTOM FORECAST CARDS — MUTED RED THEME
================================================ */

/* All four forecast cards */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #DDD6CF;
    border-radius: 16px;
    padding: 16px 18px;
    height: 118px;
    min-height: 118px;
    box-sizing: border-box;
    margin-bottom: 8px;
    box-shadow: 0 4px 14px rgba(31, 31, 31, 0.06);
    overflow: hidden;
}

/* Expected Guests — featured card */
.metric-card.primary {
    background: #A2555F;
    border: 1px solid #A2555F;
}

/* Likely Range — subtle blush */
.metric-card.secondary {
    background: #F7ECEE;
    border: 1px solid #E6CFD3;
}

/* Card label */
.metric-label {
    color: #6A655F;
    font-size: 0.85rem;
    font-weight: 600;
    margin-bottom: 5px;
}

/* Card number */
.metric-value {
    color: #1F1F1F;
    font-size: 1.65rem;
    font-weight: 700;
    line-height: 1.2;
    margin-bottom: 3px;
    white-space: nowrap;
}

/* Supporting information */
.metric-subtext {
    color: #6A655F;
    font-size: 0.75rem;
    line-height: 1.25;
}

/* White text on featured card */
.metric-card.primary .metric-label,
.metric-card.primary .metric-value,
.metric-card.primary .metric-subtext {
    color: #FFFFFF !important;
}

/* Responsive sizing */
@media (max-width: 768px) {
    .metric-card {
        height: auto;
        min-height: 118px;
        padding: 12px 14px;
    }
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- header


ROOT = Path(__file__).parent
# Look in model/ first; fall back to the repo root in case the files were uploaded without their folder.
MODEL_DIR = ROOT / "model" if (ROOT / "model" / "model.joblib").exists() else ROOT
SAMPLE_CSV = next((p for p in [ROOT / "sample_data" / "sakura_lane_izakaya.csv",
                               ROOT / "sakura_lane_izakaya.csv"] if p.exists()),
                  ROOT / "sample_data" / "sakura_lane_izakaya.csv")
CUSTOM_ID = "custom_restaurant"
BLUE, ORANGE, INK, MUTED, BAND, FLAG = "#257de0", "#f47230", "#191919", "#666666", "#b6d5f8", "#d03238"


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    return joblib.load(MODEL_DIR / "model.joblib")


@st.cache_data(show_spinner=False)
def load_tables():
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    stores = pd.read_csv(MODEL_DIR / "stores.csv")
    store_dow = pd.read_csv(MODEL_DIR / "store_dow.csv")
    month_wx = pd.read_csv(MODEL_DIR / "store_month_weather.csv")
    history = pd.read_csv(MODEL_DIR / "history.csv.gz", parse_dates=["visit_date"])
    holdout = pd.read_csv(MODEL_DIR / "holdout_daily.csv", parse_dates=["visit_date"])
    importance = pd.read_csv(MODEL_DIR / "feature_importance.csv")
    return meta, stores, store_dow, month_wx, history, holdout, importance


if not (MODEL_DIR / "model.joblib").exists():
    st.title("🍽️ Restaurant Demand Planner")
    st.error("No trained model found. Run `notebooks/train_model.ipynb` in Colab and upload "
             "the `model/` folder it produces to this repository.")
    st.stop()

try:
    model = load_model()
except Exception as exc:  # usually a scikit-learn version mismatch
    st.error(f"The model file couldn't be loaded ({exc}). Make sure `requirements.txt` pins the "
             "same scikit-learn version the notebook used.")
    st.stop()

META, STORES, STORE_DOW, MONTH_WX, HISTORY, HOLDOUT, IMPORTANCE = load_tables()
Q_LOW, Q_HIGH = META["interval"]["q_low"], META["interval"]["q_high"]


# ---------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False)
def holiday_set(years: tuple) -> set:
    """Japanese national holidays: the training calendar plus the `holidays` package for other years."""
    days = {pd.Timestamp(d) for d in META["holidays"]}
    for y in years:
        days |= {pd.Timestamp(d) for d in holidays_lib.Japan(years=y).keys()}
    return days


def typical_conditions(store_id: str, day: date) -> dict:
    ts = pd.Timestamp(day)
    own = MONTH_WX[MONTH_WX.air_store_id == store_id]
    wx = own[own.month == ts.month]
    if wx.empty and len(own):  # no history for this month: use the nearest month this restaurant has
        gap = (own.month - ts.month).abs()
        wx = own.loc[[np.minimum(gap, 12 - gap).idxmin()]]
    sd = STORE_DOW[(STORE_DOW.air_store_id == store_id) & (STORE_DOW.dow == ts.dayofweek)]
    return {
        "temp": float(wx.typical_temp.iloc[0]) if len(wx) else 15.0,
        "precip": float(wx.typical_precip.iloc[0]) if len(wx) else 0.0,
        "reservations": int(round(sd.typical_reservations.iloc[0])) if len(sd) else 0,
        "dow_mean": float(sd.store_dow_mean.iloc[0]) if len(sd) else np.nan,
        "dow_median": float(sd.store_dow_median.iloc[0]) if len(sd) else np.nan,
        "dow_days_open": int(sd.dow_days_open.iloc[0]) if len(sd) else 0,
    }


def forecast(store_id: str, rows: pd.DataFrame, no_show_pct: float = 0.0) -> pd.DataFrame:
    """rows: visit_date, avg_temperature, precipitation, reserve_visitors, holiday (bool).

    Confirmed bookings (less the no-show allowance) are a minimum: the forecast is never
    below the guests already booked. If the model's number is lower, the forecast and its
    range are shifted up to the bookings.
    """
    rows = rows.copy()
    rows["visit_date"] = pd.to_datetime(rows["visit_date"])
    rows["air_store_id"] = store_id
    years = tuple(sorted({d.year for d in rows.visit_date} | {(d + pd.Timedelta(days=1)).year for d in rows.visit_date}))
    feats = add_calendar_features(rows, holiday_set(years))
    if "holiday" in rows:  # the manager's override wins
        feats["holiday_flg"] = rows["holiday"].astype(int).values
    feats = attach_store_profiles(feats, STORES, STORE_DOW)
    log_pred = model.predict(to_model_matrix(feats))
    pred, low, high = np.expm1(log_pred), np.expm1(log_pred + Q_LOW), np.expm1(log_pred + Q_HIGH)
    floor = rows["reserve_visitors"].astype(float).values * (1 - no_show_pct / 100)
    lift = np.clip(floor - pred, 0, None)          # how far the model fell short of bookings
    rows["model_expected"] = pred
    rows["booked_floor"] = floor
    rows["raised"] = lift > 0
    rows["expected"] = pred + lift
    rows["low"] = np.maximum(low + lift, floor)
    rows["high"] = high + lift
    return rows


def staffing_plan(guests_expected: float, guests_high: float, a: dict) -> dict:
    plan_for = guests_high if a["plan_busy"] else guests_expected
    servers = max(1, math.ceil(plan_for / a["guests_per_server"]))
    cooks = max(1, math.ceil(plan_for / a["guests_per_cook"]))
    prep = math.ceil(plan_for * (1 + a["buffer"] / 100))
    labor_cost = (servers + cooks) * a["shift_hours"] * a["wage"]
    revenue = guests_expected * a["avg_check"]
    return {"plan_for": plan_for, "servers": servers, "cooks": cooks, "prep": prep,
            "labor_cost": labor_cost, "food_cost": prep * a["food_cost"], "revenue": revenue,
            "labor_pct": 100 * labor_cost / revenue if revenue else np.nan}


FEATURE_LABELS = {
    "dow": "Day of week", "month": "Month", "day_of_month": "Day of month", "is_weekend": "Weekend",
    "holiday_flg": "Public holiday", "prev_day_off": "Day after a day off", "next_day_off": "Day before a day off",
    "avg_temperature": "Temperature", "precipitation": "Rain", "reserve_visitors": "Advance reservations",
    "store_mean": "Restaurant's average", "store_median": "Restaurant's median",
    "store_dow_mean": "Restaurant's weekday average", "store_dow_median": "Restaurant's weekday median",
    "store_days_open": "Days of history", "genre_code": "Cuisine", "pref_code": "Prefecture",
    "latitude": "Latitude", "longitude": "Longitude",
}


def c_to_f(c: float) -> float:
    return c * 9 / 5 + 32


OUTLIER_HIGH, OUTLIER_LOW = 4, 10   # flag days above 4x or below 1/10 of the restaurant's median


COLUMN_ALIASES = {
    "date": ["date", "visit_date", "day"],
    "visitors": ["visitors", "guests", "covers", "customers"],
    "reservations": ["reservations", "reserve_visitors", "booked", "bookings"],
    "avg_temperature": ["avg_temperature", "temperature", "temp", "temp_c"],
    "precipitation": ["precipitation", "rain", "rain_mm", "precip"],
}


def read_restaurant_csv(file):
    """Read a restaurant's own daily history. Needs date + visitors; the rest is optional.

    Returns (history, notes). Rows that share a date (e.g. one row per shift) are combined:
    guests and bookings are added up, and the day's weather is counted once.
    """
    raw = pd.read_csv(file)
    lower = {c.lower().strip(): c for c in raw.columns}
    out = pd.DataFrame()
    for std, names in COLUMN_ALIASES.items():
        hit = next((lower[n] for n in names if n in lower), None)
        if hit is not None:
            out[std] = raw[hit]
    if not {"date", "visitors"} <= set(out.columns):
        raise ValueError("The file needs at least a `date` column and a `visitors` column.")
    out["visit_date"] = pd.to_datetime(out.pop("date"), errors="coerce")
    out["visitors"] = pd.to_numeric(out["visitors"], errors="coerce")
    for c in ["reservations", "avg_temperature", "precipitation"]:
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["visit_date", "visitors"])
    out = out[out.visitors > 0]
    dup_dates = int(out.visit_date.duplicated(keep=False).groupby(out.visit_date).any().sum())
    agg = {"visitors": "sum"}
    agg.update({c: "sum" for c in ["reservations"] if c in out})
    agg.update({c: "mean" for c in ["avg_temperature", "precipitation"] if c in out})
    out = out.groupby("visit_date", as_index=False).agg(agg)
    if len(out) < 28:
        raise ValueError(f"Only {len(out)} usable days found. Upload at least 4 weeks of history.")
    has_res = "reservations" in out
    out["reserve_visitors"] = out["reservations"].fillna(0) if has_res else 0
    out = out.drop(columns=["reservations"], errors="ignore").sort_values("visit_date")
    # Days far outside the restaurant's normal range: possible typos or one-off events.
    med = out.visitors.median()
    out["flagged"] = (out.visitors > OUTLIER_HIGH * med) | (out.visitors < med / OUTLIER_LOW)
    notes = {"duplicate_dates": dup_dates, "has_reservations": has_res,
             "has_weather": {"avg_temperature", "precipitation"} <= set(out.columns), "median": med}
    return out, notes


def build_custom_tables(hist: pd.DataFrame, name: str, genre: str, pref: str):
    """Turn an uploaded history into the same lookup tables the Kaggle restaurants have."""
    peers = STORES[STORES.prefecture == pref]
    lat, lon = (peers.latitude.median(), peers.longitude.median()) if len(peers) else (35.68, 139.7)
    info = pd.DataFrame([{"air_store_id": CUSTOM_ID, "air_genre_name": genre,
                          "air_area_name": f"{pref} · {name}", "latitude": lat, "longitude": lon}])
    v = hist.assign(air_store_id=CUSTOM_ID)
    st_tbl, st_dow = compute_store_profiles(v, info, META["genres"], META["prefectures"])
    st_tbl["area_short"], st_tbl["label"] = name, f"⭐ {name}"
    v["dow"] = v.visit_date.dt.dayofweek
    typ = v.groupby("dow")["reserve_visitors"].median().rename("typical_reservations").reset_index()
    st_dow = st_dow.merge(typ, on="dow", how="left").fillna({"typical_reservations": 0})
    if {"avg_temperature", "precipitation"} <= set(v.columns):
        v["month"] = v.visit_date.dt.month
        wx = (v.groupby("month").agg(typical_temp=("avg_temperature", "mean"),
                                     typical_precip=("precipitation", "median")).reset_index())
    else:  # no weather in the file: borrow typical weather from restaurants in the same area
        pool = MONTH_WX[MONTH_WX.air_store_id.isin(peers.air_store_id)] if len(peers) else MONTH_WX
        wx = pool.groupby("month")[["typical_temp", "typical_precip"]].median().reset_index()
    wx["air_store_id"] = CUSTOM_ID
    recent = v[v.visit_date >= v.visit_date.max() - pd.Timedelta(days=119)][
        ["air_store_id", "visit_date", "visitors", "reserve_visitors"]]
    return st_tbl, st_dow, wx, recent


def backtest_custom(hist: pd.DataFrame, weeks: int = 6) -> dict:
    """Score the model on the uploaded restaurant's last few weeks, using only earlier data for its profile."""
    cut = hist.visit_date.max() - pd.Timedelta(weeks=weeks)
    train, test = hist[hist.visit_date <= cut], hist[hist.visit_date > cut].copy()
    if len(train) < 28 or len(test) < 7:
        return {}
    info = STORES[STORES.air_store_id == CUSTOM_ID][["air_store_id", "air_genre_name", "air_area_name",
                                                       "latitude", "longitude"]]
    st_tbl, st_dow = compute_store_profiles(train.assign(air_store_id=CUSTOM_ID), info,
                                            META["genres"], META["prefectures"])
    test["air_store_id"] = CUSTOM_ID
    for c, default in [("avg_temperature", 15.0), ("precipitation", 0.0)]:
        if c not in test:
            test[c] = default
    years = tuple(sorted({d.year for d in test.visit_date} | {d.year + 1 for d in test.visit_date}))
    feats = attach_store_profiles(add_calendar_features(test, holiday_set(years)), st_tbl, st_dow)
    test["forecast"] = np.expm1(model.predict(to_model_matrix(feats)))
    lag = hist.set_index("visit_date")["visitors"]
    test["last_week"] = test.visit_date.map(lambda d: lag.get(d - pd.Timedelta(days=7), np.nan))
    test["last_week"] = test["last_week"].fillna(pd.Series(feats["store_dow_mean"].values, index=test.index))
    mae = lambda col: float(np.mean(np.abs(test[col] - test.visitors)))
    return {"days": len(test), "start": test.visit_date.min().date(), "end": test.visit_date.max().date(),
            "mae": mae("forecast"), "mae_base": mae("last_week"),
            "wape": 100 * float(np.abs(test.forecast - test.visitors).sum() / test.visitors.sum()),
            "detail": test[["visit_date", "visitors", "forecast", "last_week"]]}


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Restaurant Settings")

    with st.expander("Restaurant Selection", expanded=True):
        source = st.radio(
            "Data source",
            ["Dataset restaurants", "My restaurant (CSV)"],
            horizontal=True
        )

        CUSTOM_HIST, FLAGGED, EXCLUDED = None, pd.DataFrame(), False

        if source == "Dataset Restaurants":
            prefs = ["All areas"] + sorted(STORES.prefecture.unique())
            pref = st.selectbox("Area", prefs)
            pool = STORES if pref == "All areas" else STORES[STORES.prefecture == pref]
            genre = st.selectbox("Cuisine", ["All cuisines"] + sorted(pool.air_genre_name.unique()))
            if genre != "All cuisines":
                pool = pool[pool.air_genre_name == genre]
            pool = pool.sort_values("label")
            store_id = st.selectbox("Restaurant", pool.air_store_id,
                                    format_func=lambda s: STORES.set_index("air_store_id").at[s, "label"])
            DATA_SIG = "dataset"
        else:
            upload = st.file_uploader("Daily history (CSV)", type="csv",
                                      help="Columns: date, visitors, and optionally reservations, "
                                           "avg_temperature (°C), precipitation (mm).")
            if upload is None:
                st.caption("No file uploaded, so the sample restaurant *Sakura Lane Izakaya* is shown.")
            # Fingerprint of the data, so every input resets when a different file is loaded.
            DATA_SIG = hashlib.md5(upload.getvalue()).hexdigest()[:10] if upload is not None else "sample"
            default_name = Path(upload.name).stem.replace("_", " ").title() if upload else "Sakura Lane Izakaya"
            name = st.text_input("Restaurant name", default_name)
            genre = st.selectbox("Closest cuisine", META["genres"],
                                 index=META["genres"].index("Izakaya") if "Izakaya" in META["genres"] else 0)
            tokyo = [i for i, p in enumerate(META["prefectures"]) if p.startswith("T")]
            pref = st.selectbox("Area", META["prefectures"], index=tokyo[0] if tokyo else 0)
            try:
                CUSTOM_HIST, NOTES = read_restaurant_csv(upload if upload is not None else SAMPLE_CSV)
            except Exception as exc:
                st.error(f"Couldn't read that file: {exc}")
                st.stop()
            if NOTES["duplicate_dates"]:
                st.info(f"{NOTES['duplicate_dates']} date(s) appeared on more than one row. They were combined: "
                        "guests and bookings added together, and the day's weather counted once.")
            if not NOTES["has_reservations"]:
                st.info("No reservations column, so bookings start at 0. Enter them in the planner if you have them.")
            FLAGGED = CUSTOM_HIST[CUSTOM_HIST.flagged]
            if len(FLAGGED):
                lines = "\n".join(f"- {r.visit_date:%b %d, %Y}: {r.visitors:,.0f} guests" for r in FLAGGED.head(8).itertuples())
                st.warning(f"**{len(FLAGGED)} day(s) look unusual** compared with a typical "
                           f"{NOTES['median']:.0f} guests. Check whether each was a real event or a typo:\n{lines}")
                EXCLUDED = st.checkbox("Leave these days out of the forecast", value=True, key=f"excl_{DATA_SIG}")
                if EXCLUDED:
                    CUSTOM_HIST = CUSTOM_HIST[~CUSTOM_HIST.flagged]
            c_tbl, c_dow, c_wx, c_recent = build_custom_tables(CUSTOM_HIST.drop(columns="flagged"), name, genre, pref)
            STORES = pd.concat([STORES, c_tbl], ignore_index=True)
            STORE_DOW = pd.concat([STORE_DOW, c_dow], ignore_index=True)
            MONTH_WX = pd.concat([MONTH_WX, c_wx], ignore_index=True)
            HISTORY = pd.concat([HISTORY, c_recent], ignore_index=True)
            store_id = CUSTOM_ID

    with st.expander("Staffing & Financial Assumptions", expanded=False):
        st.caption(
            "Rules of thumb that turn the forecast into a plan. "
            "Adjust them for your restaurant."
        )
        assumptions = {
            "plan_busy": st.radio("Staff and prep for", ["Expected demand", "A busy day (top of range)"],
                              help="Planning for the top of the range costs more in labor but "
                                   "protects service if it's busier than expected.") != "Expected demand",
            "guests_per_server": st.number_input("Guests one server can handle per shift", 5, 80, 20),
            "guests_per_cook": st.number_input("Guests one cook can handle per shift", 10, 150, 35),
            "shift_hours": st.number_input("Shift length (hours)", 2.0, 12.0, 6.0, 0.5),
            "wage": st.number_input("Hourly wage ($)", 5.0, 60.0, 18.0, 0.5),
            "avg_check": st.number_input("Average spend per guest ($)", 5.0, 200.0, 28.0, 1.0),
            "food_cost": st.number_input("Food cost per guest ($)", 1.0, 80.0, 8.5, 0.5),
            "buffer": st.slider("Extra prep buffer (%)", 0, 40, 10),
            "no_show": st.slider("Expected no-shows (%)", 0, 50, 0,
                             help="Share of booked guests you expect not to arrive. The forecast never "
                                  "goes below booked guests minus this allowance."),
    }

store = STORES.set_index("air_store_id").loc[store_id]

# ---------------------------------------------------------------- header

st.markdown(
    '<div class="app-title">🍽️ Restaurant Demand Planner</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="app-subtitle">Forecast smarter. Staff efficiently. Reduce food waste.</div>',
    unsafe_allow_html=True
)

st.markdown(
    f'<div class="restaurant-summary">'
    f'<strong>{store.air_genre_name}</strong> | {store.air_area_name}'
    f'<p style="margin-top: 8px; margin-bottom: 0;">'
    f'Typical daily demand: <strong>{store.store_median:.0f} guests</strong> '
    f'based on {int(store.store_days_open)} days of historical data.'
    f'</p>'
    f'</div>',
    unsafe_allow_html=True
)

tab_day, tab_week, tab_hist, tab_model, tab_about = st.tabs(
    ["📅 Daily planner", "🗓️ Week ahead", "📈 History", "🔍 Model performance", "ℹ️ About"])

# ---------------------------------------------------------------- daily planner
with tab_day:
    c1, c2 = st.columns([1, 2], gap="large")
    with c1:
        st.subheader("Forecast Settings")
        day = st.date_input("Date", date.today() + timedelta(days=1))
        typ = typical_conditions(store_id, day)
        key = f"{store_id}_{DATA_SIG}_{day}"
        auto_holiday = pd.Timestamp(day) in holiday_set((day.year,))
        is_holiday = st.checkbox("Public holiday", value=auto_holiday, key=f"hol_{key}",
                                 help="Filled in from the Japanese holiday calendar. Tick it to test a holiday.")
        temp = st.slider("Average temperature (°C)", -10.0, 40.0, round(typ["temp"], 1), 0.5, key=f"t_{key}")
        st.caption(f"≈ {c_to_f(temp):.0f} °F · typical for this month: {typ['temp']:.1f} °C")
        precip = st.slider("Rain (mm)", 0.0, 100.0, round(typ["precip"], 1), 0.5, key=f"p_{key}",
                           help="Daily total. 1–5 mm is light rain, 20+ mm is heavy.")
        reservations = st.number_input("Guests already booked (reservations)", 0, 500,
                                       typ["reservations"], key=f"r_{key}",
                                       help="Reservations made at least a day ahead. "
                                            f"Typical for a {DOW_NAMES[day.weekday()]}: {typ['reservations']}.")

    row = pd.DataFrame([{"visit_date": day, "avg_temperature": temp, "precipitation": precip,
                         "reserve_visitors": reservations, "holiday": is_holiday}])
    f = forecast(store_id, row, assumptions["no_show"]).iloc[0]
    plan = staffing_plan(f.expected, f.high, assumptions)
    with c1:
          with st.expander("🌧️ Weather Impact Analysis", expanded=False):

            # What-if: How Does rain change the forecast, everything else held fixed?
              grid = pd.DataFrame({"precipitation": np.arange(0, 100.1, 2.5)})  # the slider's full range
              grid = grid.assign(visit_date=day, avg_temperature=temp,
                           reserve_visitors=reservations, holiday=is_holiday)
              g = forecast(store_id, grid, assumptions["no_show"])
              base = alt.Chart(g).encode(x=alt.X("precipitation:Q", title="Rain (mm)"))
              band = base.mark_area(color=BAND, opacity=0.6).encode(
              y=alt.Y("low:Q", title="Guests"), y2="high:Q")
              line = base.mark_line(color=BLUE, strokeWidth=2).encode(
              y="expected:Q",
              tooltip=[alt.Tooltip("precipitation:Q", title="Rain (mm)"),
                       alt.Tooltip("expected:Q", title="Expected guests", format=".0f"),
                       alt.Tooltip("low:Q", title="Low", format=".0f"),
                       alt.Tooltip("high:Q", title="High", format=".0f")])
              now = alt.Chart(pd.DataFrame({"x": [precip]})).mark_rule(color=MUTED, strokeDash=[4, 4]).encode(x="x:Q")
      
              st.markdown("##### Rainfall Impact on Demand?")
              st.altair_chart((band + line + now).properties(height=220), width="stretch")
              st.caption("Expected guests (line) and 80% range (shaded) at different rain levels, "
                   "with your other inputs held fixed. The dashed line is your current input.")
    with c2:
        st.subheader(f"{DOW_NAMES[day.weekday()]}, {day:%B %d, %Y}")
        if typ["dow_days_open"] < 5:
            st.warning(f"This restaurant rarely opens on {DOW_NAMES[day.weekday()]}s "
                       f"({typ['dow_days_open']} days in the data), so treat this forecast with caution.")
        m1, m2 = st.columns(2)
        m3, m4 = st.columns(2)
        delta = None
        if not np.isnan(typ["dow_median"]) and typ["dow_median"] > 0:
            delta = f"{(f.expected / typ['dow_median'] - 1):+.0%} vs typical {DOW_NAMES[day.weekday()][:3]}"
        
# ---------------- DAILY FORECAST CARDS ----------------

        with m1:
              st.markdown(
                f'<div class="metric-card primary">'
                f'<div class="metric-label">Expected Guests</div>'
                f'<div class="metric-value">{f.expected:.0f}</div>'
                f'<div class="metric-subtext">{delta or "Daily forecast"}</div>'
                f'</div>',
                unsafe_allow_html=True
          )
      
        with m2:
              st.markdown(
                f'<div class="metric-card secondary">'
                f'<div class="metric-label">Likely Range (80%)</div>'
                f'<div class="metric-value">{f.low:.0f} – {f.high:.0f}</div>'
                f'<div class="metric-subtext">Estimated Demand Range</div>'
                f'</div>',
                unsafe_allow_html=True
          )
      
        with m3:
              st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">Advance Reservations</div>'
                f'<div class="metric-value">{reservations}</div>'
                f'<div class="metric-subtext">'
                f'{str(assumptions["no_show"]) + "% no-shows assumed" if assumptions["no_show"] else "Advance reservations"}'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True
          )
      
        with m4:
              st.markdown(
                  f'<div class="metric-card">'
                  f'<div class="metric-label">Expected Revenue</div>'
                  f'<div class="metric-value">${plan["revenue"]:,.0f}</div>'
                  f'<div class="metric-subtext">Estimated daily sales</div>'
                  f'</div>',
                  unsafe_allow_html=True
    )

        if f.raised:
            st.info(f"**Raised to match bookings.** The model alone predicted {f.model_expected:.0f} guests, "
                    f"fewer than the {f.booked_floor:.0f} expected from {reservations} bookings"
                    + (f" (after {assumptions['no_show']}% no-shows)" if assumptions["no_show"] else "")
                    + ". The forecast and its range were shifted up so the plan covers everyone booked. "
                      "This restaurant rarely had this many advance bookings in its history, so walk-ins "
                      "on top of them are a rough estimate.")

        st.markdown(f"##### Recommended Plan · For **{plan['plan_for']:.0f} guests**")
        p1, p2 = st.columns(2)
        p3, p4 = st.columns(2)
        p1.metric("Servers", plan["servers"])
        p2.metric("Kitchen staff", plan["cooks"])
        p3.metric("Portions to prep", plan["prep"])
        p4.metric("Labor cost", f"${plan['labor_cost']:,.0f}")
        
        st.divider()

        food_col1, food_col2 = st.columns([2, 1])

        with food_col1:
            st.markdown("**Estimated Food Preparation Cost**")
            st.caption(
                f"{plan['prep']} portions × "
                f"${assumptions['food_cost']:.2f} per portion"
            )

        with food_col2:
            st.markdown(f"### ${plan['food_cost']:,.2f}")

        st.markdown(
            f"Estimated food preparation cost includes "
            f"{assumptions['buffer']}% additional preparation.  \n"
            f"Labor represents {plan['labor_pct']:.0f}% "
            f"of expected revenue.  \n"
            "Adjust the ratios in the sidebar to match your restaurant."
        )

# ---------------------------------------------------------------- week ahead
with tab_week:
    start = st.date_input("Week Starting: ", date.today() + timedelta(days=1), key="week_start")
    days = [start + timedelta(days=i) for i in range(7)]
    hols = holiday_set(tuple(sorted({d.year for d in days})))
    defaults = []
    for d in days:
        t = typical_conditions(store_id, d)
        defaults.append({"Date": d, "Day": DOW_NAMES[d.weekday()],
                         "Holiday": pd.Timestamp(d) in hols,
                         "Temp °C": round(t["temp"], 1), "Rain mm": round(t["precip"], 1),
                         "Reservations": t["reservations"]})
    st.markdown("Start from typical conditions for this restaurant, then **edit any cell** "
                "with the latest weather forecast or bookings.")
    with st.expander(
          "Adjust Weekly Forecast Inputs", 
          expanded=False
    ):
         edited = st.data_editor(
            pd.DataFrame(defaults), hide_index=True, width="stretch",
            key=f"week_{store_id}_{DATA_SIG}_{start}",
            disabled=["Date", "Day"],
            column_config={
            "Date": st.column_config.DateColumn(format="ddd MMM D"),
            "Temp °C": st.column_config.NumberColumn(min_value=-10, max_value=40, step=0.5),
            "Rain mm": st.column_config.NumberColumn(min_value=0, max_value=200, step=0.5),
            "Reservations": st.column_config.NumberColumn(min_value=0, max_value=500, step=1),
        })

    wk = forecast(store_id, pd.DataFrame({
        "visit_date": edited["Date"], "avg_temperature": edited["Temp °C"],
        "precipitation": edited["Rain mm"], "reserve_visitors": edited["Reservations"],
        "holiday": edited["Holiday"]}), assumptions["no_show"])
    plans = pd.DataFrame([staffing_plan(r.expected, r.high, assumptions) for r in wk.itertuples()])
    wk = pd.concat([wk.reset_index(drop=True), plans], axis=1)
    wk["Day"] = wk.visit_date.dt.strftime("%a %b %d")

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Guests this week", f"{wk.expected.sum():,.0f}")
    t2.metric("Staff shifts", f"{int(wk.servers.sum() + wk.cooks.sum())}")
    t3.metric("Labor cost", f"${wk.labor_cost.sum():,.0f}")
    t4.metric("Food cost (planned prep)", f"${wk.food_cost.sum():,.0f}")

# ============================================================
# WEEK AHEAD - DEMAND FORECAST
# Muted Red Line Chart with 80% Likely Range
# ============================================================

    st.markdown("#### Weekly Guest Demand Forecast")
  
    st.caption(
      "Explore expected customer demand over the next seven days "
      "and the uncertainty surrounding each forecast."
  )
  
      # Keep the days in chronological order
    order = list(wk["Day"])
      
      # Colors matching the restaurant dashboard
    FORECAST_RED = "#A2555F"
    FORECAST_DARK = "#8F4450"
    RANGE_BLUSH = "#E9C9CE"
    CHART_TEXT = "#6A655F"
      
      # Shared horizontal axis
    x_axis = alt.X(
          "Day:N",
          sort=order,
          title=None,
          axis=alt.Axis(
              labelAngle=0,
              labelColor=CHART_TEXT,
              labelFontSize=12,
              ticks=False,
              domain=False
          )
      )
      
      # 1. Shaded 80% likely range
    range_band = alt.Chart(wk).mark_area(
          color=RANGE_BLUSH,
          opacity=0.45
      ).encode(
          x=x_axis,
          y=alt.Y(
              "low:Q",
              title="Expected Guests",
              scale=alt.Scale(zero=True)
          ),
          y2="high:Q"
      )
      
      # 2. Expected guest forecast line
    forecast_line = alt.Chart(wk).mark_line(
          color=FORECAST_RED,
          strokeWidth=3,
          point=False
      ).encode(
          x=x_axis,
          y=alt.Y(
              "expected:Q",
              title="Expected Guests",
              scale=alt.Scale(zero=True)
          )
      )
      
      # 3. Interactive points with hover details
    forecast_points = alt.Chart(wk).mark_circle(
          color=FORECAST_DARK,
          size=95,
          opacity=1
      ).encode(
          x=x_axis,
          y=alt.Y(
              "expected:Q",
              scale=alt.Scale(zero=True)
          ),
          tooltip=[
              alt.Tooltip("Day:N", title="Date"),
              alt.Tooltip(
                  "expected:Q",
                  title="Expected Guests",
                  format=".0f"
              ),
              alt.Tooltip(
                  "low:Q",
                  title="Low Estimate",
                  format=".0f"
              ),
              alt.Tooltip(
                  "high:Q",
                  title="High Estimate",
                  format=".0f"
              ),
              alt.Tooltip("servers:Q", title="Servers"),
              alt.Tooltip("cooks:Q", title="Kitchen Staff"),
              alt.Tooltip("prep:Q", title="Portions to Prep"),
              alt.Tooltip(
                  "labor_cost:Q",
                  title="Labor Cost",
                  format="$,.0f"
              ),
              alt.Tooltip(
                  "food_cost:Q",
                  title="Food Cost",
                  format="$,.2f"
              )
          ]
      )
      
      # 4. Combine the shaded range, line, and points
    weekly_chart = (
          range_band + forecast_line + forecast_points
      ).properties(
          height=300,
          background="#FFFFFF"
      ).configure_view(
          stroke=None
      ).configure_axis(
          gridColor="#E9E4E1",
          gridOpacity=0.65,
          labelColor=CHART_TEXT,
          titleColor=CHART_TEXT
      )
      
      # 5. Display the chart
    st.altair_chart(
          weekly_chart,
          width="stretch"
      )
      
    st.caption(
          "The muted-red line shows expected guests. "
          "The shaded area represents the 80% likely range. "
          "Hover over any point for staffing and cost details."
      )
  
  
    # Add reservations and notes to weekly results
    wk["Booked"] = edited["Reservations"].values

    wk["Note"] = np.where(
        wk["raised"],
        "Raised to bookings",
        ""
    )

    if wk["raised"].any():
        st.info(
            "Some days were raised to match bookings: "
            "the model predicted fewer guests than were "
            "already booked, so those days plan for at "
            "least the booked guests."
        )

    # Create seven-day planning table
    show = wk[
        [
            "Day",
            "Booked",
            "expected",
            "low",
            "high",
            "servers",
            "cooks",
            "prep",
            "labor_cost",
            "food_cost",
            "Note"
        ]
    ].rename(
        columns={
            "expected": "Expected",
            "low": "Low",
            "high": "High",
            "servers": "Servers",
            "cooks": "Kitchen",
            "prep": "Prep portions",
            "labor_cost": "Labor $",
            "food_cost": "Food $"
        }
    )

    st.dataframe(
        show.round(0),
        hide_index=True,
        width="stretch",
        column_config={
            "Labor $": st.column_config.NumberColumn(
                format="$%d"
            ),
            "Food $": st.column_config.NumberColumn(
                format="$%d"
            )
        }
    )

    st.download_button(
        "Download This Week's Plan (CSV)",
        show.round(1).to_csv(index=False),
        key=f"dl_{store_id}_{DATA_SIG}_{start}",
        file_name=f"plan_{start}.csv",
        mime="text/csv"
    )

# ---------------------------------------------------------------- history
with tab_hist:
    h = HISTORY[HISTORY.air_store_id == store_id].copy()
    last_day = h.visit_date.max().date() if len(h) else META["data_end"]
    st.markdown(f"Daily guests and advance reservations for the last 120 days of data "
                f"(this restaurant's history ends {last_day}).")
    if h.empty:
        st.info("No recent history for this restaurant.")
    else:
        long = h.melt(id_vars="visit_date", value_vars=["visitors", "reserve_visitors"],
                      var_name="series", value_name="guests")
        long["series"] = long["series"].map({"visitors": "Guests served",
                                             "reserve_visitors": "Booked in advance"})
        chart = alt.Chart(long).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=20)).encode(
            x=alt.X("visit_date:T", title=None),
            y=alt.Y("guests:Q", title="Guests"),
            color=alt.Color("series:N", title=None,
                            scale=alt.Scale(domain=["Guests served", "Booked in advance"], range=["#A2555F", "#887C75"]),
                            legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("visit_date:T", title="Date"), alt.Tooltip("series:N", title=""),
                     alt.Tooltip("guests:Q", title="Guests")])
        layers = chart
        # Circle unusual days the manager chose to keep; excluded days are left off the chart entirely.
        flag_recent = FLAGGED[FLAGGED.visit_date >= h.visit_date.min()] if len(FLAGGED) and not EXCLUDED else FLAGGED.iloc[0:0]
        if len(flag_recent):
            flags = alt.Chart(flag_recent.assign(label="⚠ Check this day")).mark_point(
                shape="circle", size=180, filled=False, strokeWidth=2.5, color=FLAG).encode(
                x="visit_date:T", y="visitors:Q",
                tooltip=[alt.Tooltip("visit_date:T", title="Date"), alt.Tooltip("visitors:Q", title="Guests"),
                         alt.Tooltip("label:N", title="")])
            flag_text = flags.mark_text(dy=-16, color=FLAG, fontWeight="bold").encode(text="label:N")
            layers = chart + flags + flag_text
        st.altair_chart(layers.properties(height=320).interactive(bind_y=False), width="stretch")
        if len(flag_recent):
            st.caption("Circled days are far outside this restaurant's normal range and are included in the "
                       "forecast. Tick the box in the sidebar to leave them out.")
        elif EXCLUDED and len(FLAGGED):
            st.caption("Left out of the forecast and this chart: "
                       + ", ".join(f"{r.visit_date:%b %d} ({r.visitors:,.0f} guests)" for r in FLAGGED.itertuples())
                       + ". Untick the box in the sidebar to include them.")

        by_dow = STORE_DOW[STORE_DOW.air_store_id == store_id].sort_values("dow").copy()
        by_dow["Day"] = by_dow.dow.map(lambda d: DOW_NAMES[d][:3])
        dchart = alt.Chart(by_dow).mark_bar(color="#A2555F", cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=28).encode(
            x=alt.X("Day:N", sort=[d[:3] for d in DOW_NAMES], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("store_dow_median:Q", title="Typical guests (median)"),
            tooltip=[alt.Tooltip("Day:N"), alt.Tooltip("store_dow_median:Q", title="Typical guests", format=".0f"),
                     alt.Tooltip("dow_days_open:Q", title="Days in data")])
        st.markdown("##### Guest Demand by Day of the Week")
        st.altair_chart(dchart.properties(height=240), width="stretch")

        if CUSTOM_HIST is not None:
            bt = backtest_custom(CUSTOM_HIST)
            if bt:
                st.markdown("##### Forecast Accuracy & Performance")
                st.markdown(f"We built this restaurant's profile from its data **before {bt['start']}**, "
                            f"then forecast the {bt['days']} days from {bt['start']} to {bt['end']} "
                            "and compared with what actually happened.")
                b1, b2, b3 = st.columns(3)
                b1.metric("MAE", f"{bt['mae']:.1f} guests")
                b2.metric("WAPE", f"{bt['wape']:.1f}%")
                b3.metric("Same day last week (baseline MAE)", f"{bt['mae_base']:.1f} guests")
                det = bt["detail"].melt(id_vars="visit_date", var_name="series", value_name="guests")
                nm = {"visitors": "Actual", "forecast": "Model forecast", "last_week": "Same day last week"}
                det["series"] = det["series"].map(nm)
                bchart = alt.Chart(det).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=24)).encode(
                    x=alt.X("visit_date:T", title=None),
                    y=alt.Y("guests:Q", title="Guests"),
                    color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                                    scale=alt.Scale(domain=list(nm.values()), range=["#303030", "#A2555F", "#887C75"])),
                    strokeDash=alt.StrokeDash("series:N", legend=None, scale=alt.Scale(
                        domain=list(nm.values()), range=[[1, 0], [1, 0], [5, 4]])),
                    tooltip=[alt.Tooltip("visit_date:T", title="Date"), alt.Tooltip("series:N", title=""),
                             alt.Tooltip("guests:Q", format=".0f")])
                st.altair_chart(bchart.properties(height=300), width="stretch")

# ---------------------------------------------------------------- model performance
with tab_model:
    ho = META["holdout"]
    st.markdown(f"Models were trained on data before **{ho['start']}** and tested on the "
                f"6 weeks that followed (**{ho['start']} to {ho['end']}**), which the model never saw. "
                f"Scores cover {META['n_restaurants']} restaurants.")
    mt = pd.DataFrame(META["metrics"]).set_index("model")
    rf_row, base_row = mt.loc["Random forest"], mt.loc["Same day last week"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("MAE", f"{rf_row['MAE']:.1f} guests", help="Average miss per restaurant per day")
    k2.metric("RMSE", f"{rf_row['RMSE']:.1f} guests", help="Like MAE, but big misses count more")
    k3.metric("WAPE", f"{rf_row['WAPE_%']:.1f}%", help="Total error as a share of total guests")
    gain = 1 - rf_row["MAE"] / base_row["MAE"]
    k4.metric("Error vs. last-week baseline", f"{abs(gain):.0%} {'lower' if gain >= 0 else 'higher'}",
              help="MAE of the random forest compared with simply reusing last week's number")
    st.dataframe(mt[["MAE", "RMSE", "WAPE_%", "Bias"]].round(2), width="stretch",
                 column_config={"WAPE_%": st.column_config.NumberColumn("WAPE (%)"),
                                "Bias": st.column_config.NumberColumn(
                                    help="Average (prediction − actual). Negative = under-forecasts.")})

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("##### Key Forecasting Factors")
        imp = IMPORTANCE.sort_values("importance", ascending=False).head(12).copy()
        imp["feature"] = imp["feature"].map(lambda f: FEATURE_LABELS.get(f, f))
        ichart = alt.Chart(imp).mark_bar(color="#A2555F", cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=16).encode(
            x=alt.X("importance:Q", title="Importance"),
            y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
            tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("importance:Q", format=".3f")])
        st.altair_chart(ichart.properties(height=340), width="stretch")
    with c2:
        st.markdown("##### Actual vs. Predicted Guest Demand")
        hl = HOLDOUT.melt(id_vars="visit_date", value_vars=["actual", "random_forest", "last_week"],
                          var_name="series", value_name="guests")
        names = {"actual": "Actual", "random_forest": "Random forest", "last_week": "Same day last week"}
        hl["series"] = hl["series"].map(names)
        hchart = alt.Chart(hl).mark_line(strokeWidth=2).encode(
            x=alt.X("visit_date:T", title=None),
            y=alt.Y("guests:Q", title="Guests", scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=list(names.values()), range=["#303030", "#A2555F", "#887C75"])),
            strokeDash=alt.StrokeDash("series:N", legend=None,
                                      scale=alt.Scale(domain=list(names.values()), range=[[1, 0], [1, 0], [5, 4]])),
            tooltip=[alt.Tooltip("visit_date:T", title="Date"), alt.Tooltip("series:N", title=""),
                     alt.Tooltip("guests:Q", format=",.0f")])
        st.altair_chart(hchart.properties(height=340), width="stretch")

    ec = META["error_cost"]
    st.markdown(f"##### Estimated Cost of Forecast Error\nAssuming each guest we **didn't** plan for costs "
                f"${ec['under']:.0f} (lost sales, slow service) and each planned guest who didn't come costs "
                f"${ec['over']:.0f} (idle labor, waste):")
    st.dataframe(pd.Series(ec["per_model"], name="$ per restaurant per day").round(2).to_frame(),
                 width="stretch")
    st.caption(f"The 80% range covered {META['interval']['coverage_on_test']:.0%} of test days. "
               f"Trained with scikit-learn {META['versions']['scikit-learn']}.")

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown(f"""
### The Business Problem
Restaurants that misjudge demand either overstaff and over-prep (wasted labor and food) or
understaff and run out (slow service, lost sales). This app forecasts daily guests and turns the
forecast into a staffing and prep plan a manager can adjust.

### How It Works
- **Data:** {META['n_rows']:,} restaurant-days from the Kaggle *Recruit Restaurant Visitor Forecasting*
  dataset (Japanese restaurants, Jan 2016 – Apr 2017), joined to observed weather from each restaurant's
  nearest weather station and to reservations made at least a day ahead.
- **Model:** a random forest regression that predicts guests from the calendar (weekday, month, holidays and
  the days around them), weather, advance reservations, and each restaurant's own typical demand.
- **Evaluation:** a time-based split. The model was scored on 6 weeks it never saw, against simple baselines.
- **Recommendations:** rules of thumb (guests per server, guests per cook, prep buffer) applied to the
  forecast. These are assumptions, not learned from data, and are editable in the sidebar.

### Limitations
- **Old, foreign data.** The data covers Japanese restaurants in 2016–17. A real deployment would retrain on
  the restaurant's own point-of-sale data.
- **Weather inputs.** The model learned from *observed* weather, but planning uses *forecasts*, which are less
  accurate further ahead.
- **Reservations are incomplete.** Only bookings from two reservation systems are counted.
- **New restaurants.** Restaurants with no history (cold start) can't be forecast well.
- **Correlation, not causation.** The what-if tools show what the model has learned, not guaranteed effects.
- **No hourly detail.** Forecasts are daily; real schedules are built shift by shift.
""")
