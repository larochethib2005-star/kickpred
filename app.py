#!/usr/bin/env python3
"""
Interactive demo — predicts whether a planned Kickstarter campaign will
reach its funding goal, using our tuned XGBoost model.

Run with:  streamlit run app.py
"""
import base64
import time
import joblib
import nltk
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
from PIL import Image

# Self-healing: Streamlit Community Cloud starts from a fresh container,
# so the VADER lexicon isn't pre-downloaded there like it is locally.
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon", quiet=True)

from nltk.sentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="KickPred", page_icon=Image.open("assets/logo.png"), layout="wide")

# ---------------------------------------------------------------
# Palette — dark modern SaaS / startup look
# ---------------------------------------------------------------
PRIMARY = "#6366F1"       # indigo (brightened for dark backgrounds)
PRIMARY_DARK = "#A5B4FC"  # light indigo, used as "dark" accent text on dark cards
VIOLET = "#8B5CF6"
TEAL = "#34D399"          # positive
AMBER = "#FBBF24"         # caution
RED_SOFT = "#F87171"      # low / danger
BG = "#0E0C21"            # page background — deep navy, not black or white
CARD = "#17142E"          # card background, one step lighter than page
CARD_ALT = "#201C44"      # secondary / muted bar color on dark cards
BORDER = "#2A2650"
TEXT = "#F3F4F6"
MUTED = "#9CA3AF"
HERO_FROM = "#1E1B4B"
HERO_TO = "#4F46E5"
BADGE_BG = "rgba(99,102,241,0.16)"
BADGE_BG_MUTED = "rgba(255,255,255,0.06)"

LOGO_PATH = "assets/logo.png"

# Bucket edges must match scripts/05_similarity_lookup.py exactly.
GOAL_EDGES = [0, 1_000, 5_000, 10_000, 25_000, 50_000, 100_000, float("inf")]
GOAL_LABELS = ["< $1k", "$1k-5k", "$5k-10k", "$10k-25k", "$25k-50k", "$50k-100k", "$100k+"]
DUR_EDGES = [0, 10, 20, 30, 45, 60, float("inf")]
DUR_LABELS = ["<10d", "10-20d", "20-30d", "30-45d", "45-60d", "60d+"]

# ---------------------------------------------------------------
# Styling
# ---------------------------------------------------------------
st.markdown(f"""
<style>
.stApp {{ background-color: {BG}; }}
h1, h2, h3, h4 {{ font-family: Georgia, serif; color: {TEXT}; }}

@keyframes fadeInUp {{ from {{ opacity: 0; transform: translateY(14px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes floatBlob {{
    0%, 100% {{ transform: translate(0, 0) scale(1); }}
    50% {{ transform: translate(24px, -26px) scale(1.1); }}
}}
@keyframes gradientShift {{
    0% {{ background-position: 0% 50%; }}
    50% {{ background-position: 100% 50%; }}
    100% {{ background-position: 0% 50%; }}
}}
@keyframes pulseGlow {{
    0%, 100% {{ box-shadow: 0 4px 14px rgba(99,102,241,0.35); }}
    50% {{ box-shadow: 0 4px 26px rgba(99,102,241,0.65); }}
}}
@keyframes shimmer {{ 0% {{ left: -150%; }} 100% {{ left: 150%; }} }}
@keyframes growBar {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}

.hero {{
    background: linear-gradient(120deg, {HERO_FROM}, {HERO_TO}, {VIOLET}, {HERO_FROM});
    background-size: 300% 300%;
    animation: gradientShift 14s ease infinite;
    border-radius: 18px;
    padding: 32px 36px;
    margin-bottom: 18px;
    box-shadow: 0 8px 24px rgba(79,70,229,0.18);
    position: relative;
    overflow: hidden;
}}
.hero::before, .hero::after {{
    content: ""; position: absolute; border-radius: 50%; filter: blur(44px);
    opacity: 0.35; animation: floatBlob 9s ease-in-out infinite; pointer-events: none;
}}
.hero::before {{ width: 160px; height: 160px; background: {VIOLET}; top: -50px; right: 8%; }}
.hero::after {{ width: 200px; height: 200px; background: {TEAL}; bottom: -70px; left: 4%; animation-delay: 2.5s; }}

.card {{
    background-color: {CARD};
    border-radius: 16px;
    padding: 22px 24px;
    margin-bottom: 18px;
    border: 1px solid {BORDER};
    box-shadow: 0 2px 10px rgba(30,27,75,0.04);
    animation: fadeInUp 0.55s ease both;
    transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
}}
.card:hover {{
    transform: translateY(-4px);
    box-shadow: 0 12px 30px rgba(99,102,241,0.2);
    border-color: {PRIMARY};
}}
div[data-testid="stSidebar"] {{ background-color: {CARD}; border-right: 1px solid {BORDER}; }}
div.stButton > button {{
    background: linear-gradient(90deg, {PRIMARY} 0%, {VIOLET} 100%);
    color: white; border: none; border-radius: 10px;
    font-weight: 600; padding: 0.65em 0; font-size: 16px;
    animation: pulseGlow 2.6s ease-in-out infinite;
    transition: transform 0.15s ease;
}}
div.stButton > button:hover {{ opacity: 0.95; color: white; transform: translateY(-1px); }}
div.stButton > button:active {{ transform: scale(0.97); }}
hr {{ border-color: {BORDER}; }}
.badge {{
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    font-size: 12px; font-weight: 600; background: {BADGE_BG}; color: {PRIMARY_DARK};
    position: relative; overflow: hidden;
}}
.badge::before {{
    content: ""; position: absolute; top: 0; left: -150%; width: 50%; height: 100%;
    background: linear-gradient(120deg, transparent, rgba(255,255,255,0.4), transparent);
    animation: shimmer 3.2s ease-in-out infinite;
}}
.growbar {{ transform-origin: left; animation: growBar 1.1s cubic-bezier(.2,.8,.2,1) both; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("data/model.pkl")


@st.cache_data
def load_category_benchmarks():
    df = pd.read_csv("data/category_benchmarks.csv", index_col="category")
    return df["success_rate"].sort_values(ascending=False)


@st.cache_data
def load_similarity_benchmarks():
    return pd.read_csv("data/similarity_benchmarks.csv")


@st.cache_data
def logo_base64() -> str:
    with open(LOGO_PATH, "rb") as f:
        return base64.b64encode(f.read()).decode()


@st.cache_resource
def get_sentiment_analyzer():
    return SentimentIntensityAnalyzer()


# Approximate centroid for each country in our data, for the globe
COUNTRY_INFO = {
    "AT": ("Austria", 47.5, 14.5), "AU": ("Australia", -25.0, 133.0),
    "BE": ("Belgium", 50.8, 4.0), "CA": ("Canada", 56.0, -106.0),
    "CH": ("Switzerland", 46.8, 8.2), "DE": ("Germany", 51.0, 9.0),
    "DK": ("Denmark", 56.0, 10.0), "ES": ("Spain", 40.0, -4.0),
    "FR": ("France", 46.0, 2.0), "GB": ("United Kingdom", 54.0, -2.0),
    "GR": ("Greece", 39.0, 22.0), "HK": ("Hong Kong", 22.3, 114.2),
    "IE": ("Ireland", 53.0, -8.0), "IT": ("Italy", 42.8, 12.8),
    "JP": ("Japan", 36.0, 138.0), "LU": ("Luxembourg", 49.8, 6.1),
    "MX": ("Mexico", 23.0, -102.0), "NL": ("Netherlands", 52.3, 5.5),
    "NO": ("Norway", 62.0, 10.0), "NZ": ("New Zealand", -41.0, 174.0),
    "PL": ("Poland", 52.0, 20.0), "SE": ("Sweden", 62.0, 15.0),
    "SG": ("Singapore", 1.35, 103.8), "SI": ("Slovenia", 46.1, 14.8),
    "US": ("United States", 39.8, -98.6),
}

bundle = load_model()
model = bundle["model"]
feature_columns = bundle["feature_columns"]
cat_cols = bundle["cat_cols"]
cat_options = bundle["cat_options"]
num_ranges = bundle["num_ranges"]
test_accuracy = bundle["test_accuracy"]
vague_pitch_words = bundle["vague_pitch_words"]
category_benchmarks = load_category_benchmarks()
similarity_benchmarks = load_similarity_benchmarks()
sia = get_sentiment_analyzer()


def predict(inputs: dict) -> float:
    row = pd.DataFrame([inputs])
    row = pd.get_dummies(row, columns=cat_cols)
    row = row.reindex(columns=feature_columns, fill_value=0)
    return float(model.predict_proba(row)[0, 1])


def _bucket_for(value: float, edges: list, labels: list) -> str:
    for lo, hi, label in zip(edges[:-1], edges[1:], labels):
        if lo <= value < hi:
            return label
    return labels[-1]


def find_similar_campaigns(category: str, goal: float, duration_days: float, sim_df: pd.DataFrame):
    """Looks up the precomputed (category, goal bucket, duration bucket) success
    rate; falls back to the whole category if that exact bucket has too few
    historical campaigns to be reliable."""
    gb = _bucket_for(goal, GOAL_EDGES, GOAL_LABELS)
    db = _bucket_for(duration_days, DUR_EDGES, DUR_LABELS)
    exact = sim_df[(sim_df["category"] == category) & (sim_df["goal_bucket"] == gb) & (sim_df["duration_bucket"] == db)]
    if not exact.empty:
        return float(exact.iloc[0]["success_rate"]), int(exact.iloc[0]["count"]), gb, db
    same_cat = sim_df[sim_df["category"] == category]
    if not same_cat.empty:
        weighted = float((same_cat["success_rate"] * same_cat["count"]).sum() / same_cat["count"].sum())
        return weighted, int(same_cat["count"].sum()), None, None
    return None, 0, None, None


def generate_recommendations(base_inputs: dict, current_prob: float, num_ranges: dict) -> list:
    """Sweeps a realistic range of values for each lever (holding everything
    else fixed) and keeps the best value found per lever — a true per-lever
    optimization rather than a few fixed guesses, so the advice actually
    varies with the scenario instead of always being 'lower the goal'."""
    candidates = []

    def best_over(field, values, label, action_fmt):
        values = [v for v in values if v != base_inputs[field]]
        if not values:
            return None
        probs = {v: predict({**base_inputs, field: v, "staff_pick": 0}) for v in values}
        best_v = max(probs, key=probs.get)
        if probs[best_v] - current_prob > 0.01:
            return {"factor": label, "action": action_fmt(best_v), "prob": probs[best_v]}
        return None

    goal = base_inputs["goal"]
    goal_min, _, goal_max = num_ranges["goal"]
    if goal > max(goal_min, 100):
        goal_values = np.geomspace(max(goal_min, 100), goal, 15)
        rec = best_over("goal", goal_values, "Funding goal",
                         lambda v: f"Lower your goal to ~${v:,.0f} (from ${goal:,.0f})")
        if rec:
            candidates.append(rec)

    duration = base_inputs["duration_days"]
    dur_min, _, dur_max = num_ranges["duration_days"]
    dur_values = [d for d in [7, 10, 12, 15, 20, 25, 30, 35, 45, 60] if dur_min <= d <= min(dur_max, 90)]
    rec = best_over("duration_days", dur_values, "Campaign duration",
                     lambda v: f"{'Shorten' if v < duration else 'Lengthen'} your campaign to ~{int(v)} days (from {duration})")
    if rec:
        candidates.append(rec)

    current_month = base_inputs["month"]
    month_probs = {m: predict({**base_inputs, "month": m, "staff_pick": 0}) for m in range(1, 13)}
    best_month = max(month_probs, key=month_probs.get)
    if best_month != current_month and month_probs[best_month] - current_prob > 0.01:
        month_name = pd.Timestamp(2026, best_month, 1).strftime("%B")
        candidates.append({
            "factor": "Launch month", "action": f"Launch in {month_name} instead",
            "prob": month_probs[best_month],
        })

    prep = base_inputs["prep_days"]
    prep_min, _, prep_max = num_ranges["prep_days"]
    prep_values = [p for p in [7, 14, 21, 30, 45, 60, 90, 120, 180] if prep_min <= p <= min(prep_max, 365) and p > prep]
    rec = best_over("prep_days", prep_values, "Preparation time",
                     lambda v: f"Spend ~{int(v)} days prepping before launch (from {prep})")
    if rec:
        candidates.append(rec)

    flagged_words = [w for w in vague_pitch_words if base_inputs.get(f"kw_{w}") == 1]
    if flagged_words:
        cleaned = {**base_inputs, **{f"kw_{w}": 0 for w in flagged_words}}
        p = predict({**cleaned, "staff_pick": 0})
        word_list = ", ".join(f'"{w}"' for w in flagged_words)
        candidates.append({
            "factor": "Tagline wording",
            "action": f"Rephrase your tagline to avoid vague words like {word_list} — be concrete about what you're making",
            "prob": p,
        })

    for c in candidates:
        c["delta"] = c["prob"] - current_prob
    candidates = [c for c in candidates if c["delta"] > 0.01]
    candidates.sort(key=lambda c: c["delta"], reverse=True)
    return candidates[:3]


def text_features(text: str) -> dict:
    """Live sentiment + keyword features, computed the same way as training."""
    text = text or ""
    sentiment = sia.polarity_scores(text)["compound"]
    lower = text.lower()
    kw = {f"kw_{w}": int(f" {w} " in f" {lower} " or lower.startswith(w) or lower.endswith(w))
          for w in vague_pitch_words}
    return {"sentiment": sentiment, **kw}


def make_gauge(value: float, title: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        number={"suffix": "%", "font": {"color": TEXT, "size": 44}},
        title={"text": title, "font": {"color": MUTED, "size": 13}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": MUTED, "tickfont": {"color": MUTED}},
            "bar": {"color": PRIMARY, "thickness": 0.3},
            "bgcolor": CARD,
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "#3B1420"},
                {"range": [40, 70], "color": "#3B2F14"},
                {"range": [70, 100], "color": "#113B2C"},
            ],
        },
    ))
    fig.update_layout(
        height=230, margin=dict(l=20, r=20, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)", font={"color": TEXT},
        transition={"duration": 700, "easing": "cubic-in-out"},
    )
    return fig


def make_world_globe() -> go.Figure:
    """Un-highlighted overview globe for the landing page. Drag it to spin —
    Plotly's orthographic projection rotates live in the browser."""
    codes = list(COUNTRY_INFO.keys())
    lats = [COUNTRY_INFO[c][1] for c in codes]
    lons = [COUNTRY_INFO[c][2] for c in codes]
    names = [COUNTRY_INFO[c][0] for c in codes]

    fig = go.Figure(go.Scattergeo(
        lon=lons, lat=lats, text=names, mode="markers",
        marker=dict(size=9, color=VIOLET, opacity=0.75, line=dict(width=1, color="white")),
        hoverinfo="text",
    ))
    fig.update_geos(
        projection_type="orthographic",
        projection_rotation=dict(lon=-20, lat=25, roll=0),
        showland=True, landcolor="#EEF2FF",
        showocean=True, oceancolor="#1E1B4B",
        showcountries=True, countrycolor="#C7D2FE",
        showframe=False, bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        height=360, margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)", dragmode="orbit",
    )
    return fig


def make_globe(selected_country: str) -> go.Figure:
    codes = list(COUNTRY_INFO.keys())
    names = [COUNTRY_INFO[c][0] for c in codes]
    lats = [COUNTRY_INFO[c][1] for c in codes]
    lons = [COUNTRY_INFO[c][2] for c in codes]
    colors = [PRIMARY if c == selected_country else "#C7D2FE" for c in codes]
    sizes = [22 if c == selected_country else 7 for c in codes]

    sel_name, sel_lat, sel_lon = COUNTRY_INFO[selected_country]

    fig = go.Figure()
    fig.add_trace(go.Scattergeo(
        lon=lons, lat=lats, text=names, mode="markers",
        marker=dict(size=sizes, color=colors, line=dict(width=1, color="white")),
        hoverinfo="text",
    ))
    fig.update_geos(
        projection_type="orthographic",
        projection_rotation=dict(lon=sel_lon, lat=sel_lat, roll=0),
        showland=True, landcolor="#EEF2FF",
        showocean=True, oceancolor=BG,
        showcountries=True, countrycolor="#C7D2FE",
        showframe=False, bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        height=320, margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)", dragmode="orbit",
    )
    return fig


def animated_number_html(target: int, suffix: str, color: str, label: str, size: int = 72, height: int = 140) -> str:
    """A big number that counts up from 0 on render, inside a tiny isolated
    HTML component (so the animation actually executes — <script> tags inside
    st.markdown are stripped by Streamlit's sanitizer, but components.html
    renders real, executable JS in its own iframe)."""
    return f"""
    <html><body style="margin:0; background:{BG};">
    <div style="text-align:center; font-family: Georgia, 'Segoe UI', sans-serif; padding:6px 0;">
      <div id="n" style="font-size:{size}px; font-weight:800; color:{color}; line-height:1;">0{suffix}</div>
      <div style="font-size:12px; color:{MUTED}; letter-spacing:0.06em; margin-top:6px;">{label}</div>
    </div>
    <script>
    (function() {{
        var el = document.getElementById('n');
        var target = {target};
        var start = null;
        function step(ts) {{
            if (!start) start = ts;
            var p = Math.min((ts - start) / 1300, 1);
            var eased = 1 - Math.pow(1 - p, 3);
            el.textContent = Math.round(eased * target).toLocaleString() + "{suffix}";
            if (p < 1) requestAnimationFrame(step);
        }}
        requestAnimationFrame(step);
    }})();
    </script>
    </body></html>
    """


# ---------------------------------------------------------------
# Header
# ---------------------------------------------------------------
st.markdown(f"""
<div class="hero">
  <img src="data:image/png;base64,{logo_base64()}" style="max-width:280px; width:100%; height:auto; margin-bottom:12px;" />
  <p style="color:#C7D2FE; margin-bottom:0; font-size:15px;">AI for Business and Society · SKEMA BBA4 · Thibault & Khoubeybe
  — model trained on 598,740 past campaigns, {test_accuracy:.1%} test accuracy</p>
</div>
""", unsafe_allow_html=True)

n_categories = len(cat_options["category"])
n_countries = len(COUNTRY_INFO)
stats_row = f"""
<html><body style="margin:0; background:{BG};">
<div style="display:flex; gap:12px; justify-content:center; flex-wrap:wrap; font-family: 'Segoe UI', sans-serif;">
  {''.join(f'''
  <div style="text-align:center; min-width:130px;">
    <div id="s{i}" style="font-size:28px; font-weight:800; color:{color};">0{suf}</div>
    <div style="font-size:11px; color:{MUTED}; letter-spacing:0.05em;">{lbl}</div>
  </div>''' for i, (color, suf, lbl) in enumerate([
      (PRIMARY_DARK, "", "CAMPAIGNS ANALYZED"),
      (TEAL, "%", "MODEL ACCURACY"),
      (VIOLET, "", "COUNTRIES COVERED"),
      (AMBER, "", "CATEGORIES"),
  ]))}
</div>
<script>
function animateCount(id, target, suffix, duration) {{
    var el = document.getElementById(id);
    var start = null;
    function step(ts) {{
        if (!start) start = ts;
        var p = Math.min((ts - start) / duration, 1);
        var eased = 1 - Math.pow(1 - p, 3);
        el.textContent = Math.round(eased * target).toLocaleString() + suffix;
        if (p < 1) requestAnimationFrame(step);
    }}
    requestAnimationFrame(step);
}}
animateCount('s0', 598740, '', 1500);
animateCount('s1', {round(test_accuracy * 100)}, '%', 1500);
animateCount('s2', {n_countries}, '', 1100);
animateCount('s3', {n_categories}, '', 1100);
</script>
</body></html>
"""
components.html(stats_row, height=80)

# ---------------------------------------------------------------
# Sidebar — inputs
# ---------------------------------------------------------------
with st.sidebar:
    st.markdown("### Your Campaign")

    blurb_text = st.text_area(
        "Your campaign tagline (blurb)", placeholder="e.g. A modular, eco-friendly backpack for daily commuters.",
        height=80,
    )

    category = st.selectbox("Category", cat_options["category"])
    subcategory = st.selectbox("Subcategory", cat_options["subcategory"])
    country = st.selectbox("Country", cat_options["country"],
                             format_func=lambda c: f"{COUNTRY_INFO.get(c, (c,))[0]}")
    location_type = st.selectbox("Location type", cat_options["location_type"])

    goal_min, goal_med, goal_max = num_ranges["goal"]
    goal_input_max = min(goal_max, 1_000_000)
    goal = st.number_input(
        "Funding goal (USD)", min_value=0.0, max_value=float(goal_input_max),
        value=float(min(goal_med, 20000)), step=500.0,
    )

    dur_min, dur_med, dur_max = num_ranges["duration_days"]
    duration_days = st.slider(
        "Campaign duration (days)", min_value=int(dur_min), max_value=min(int(dur_max), 90),
        value=int(dur_med),
    )

    month = st.selectbox(
        "Launch month", list(range(1, 13)),
        format_func=lambda m: pd.Timestamp(2026, m, 1).strftime("%B"), index=5,
    )

    with st.expander("More details"):
        name_min, name_med, name_max = num_ranges["name_length"]
        name_length = st.slider("Project name length (words)", int(name_min),
                                  min(int(name_max), 20), int(name_med))
        prep_min, prep_med, prep_max = num_ranges["prep_days"]
        prep_days = st.slider("Days prepping before launch", int(prep_min),
                                min(int(prep_max), 365), int(min(prep_med, 30)))

    year = 2026  # most recent year in the training data
    run = st.button("Predict my chances", use_container_width=True)

# ---------------------------------------------------------------
# Results
# ---------------------------------------------------------------
if not run:
    lc, rc = st.columns([1, 1])
    with lc:
        st.markdown(f"""
        <div class="card" style="height:360px; display:flex; flex-direction:column; justify-content:center;">
          <span class="badge">GET STARTED</span>
          <h2 style="margin:14px 0 6px;">Know your odds before you launch</h2>
          <p style="color:{MUTED}; margin:0; font-size:15px;">Fill in your planned campaign on the left — including
          your tagline — and click <b style="color:{PRIMARY};">Predict my chances</b>. You'll get a success
          probability, how your goal and timing affect your odds, where you're launching from, how your category
          compares, and concrete recommendations to improve your chances.</p>
        </div>
        """, unsafe_allow_html=True)
    with rc:
        st.markdown(f"""<div class="card" style="padding:12px;">""", unsafe_allow_html=True)
        st.plotly_chart(make_world_globe(), use_container_width=True)
        st.markdown(f"""
        <p style="text-align:center; color:{MUTED}; font-size:13px; margin:-6px 0 6px;">
        598,740 campaigns across 25 countries, 2009–2026 · drag the globe to spin it</p>
        </div>
        """, unsafe_allow_html=True)
else:
    progress_placeholder = st.empty()
    bar = progress_placeholder.progress(0, text="Reading your campaign plan...")
    for pct, label in [
        (20, "Reading your campaign plan..."),
        (45, "Comparing against 598,740 historical campaigns..."),
        (70, "Scoring with our tuned XGBoost model..."),
        (90, "Simulating goal, duration and timing scenarios..."),
        (100, "Done."),
    ]:
        bar.progress(pct, text=label)
        time.sleep(0.2)
    progress_placeholder.empty()

    blurb_feats = text_features(blurb_text)
    blurb_length = len(blurb_text.split()) if blurb_text else int(num_ranges.get("blurb_length", (0, 10, 10))[1])

    base_inputs = {
        "category": category, "subcategory": subcategory, "country": country,
        "location_type": location_type, "goal": goal, "duration_days": duration_days,
        "month": month, "blurb_length": blurb_length, "name_length": name_length,
        "prep_days": prep_days, "year": year, **blurb_feats,
    }
    prob_not_picked = predict({**base_inputs, "staff_pick": 0})
    prob_picked = predict({**base_inputs, "staff_pick": 1})

    if prob_not_picked >= 0.7:
        st.balloons()

    verdict_color = TEAL if prob_not_picked >= 0.6 else (AMBER if prob_not_picked >= 0.4 else RED_SOFT)
    components.html(
        animated_number_html(round(prob_not_picked * 100), "%", verdict_color,
                              "YOUR REALISTIC SUCCESS PROBABILITY (NO STAFF PICK)"),
        height=130,
    )

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(make_gauge(prob_not_picked, "WITHOUT A STAFF PICK"), use_container_width=True)
    with g2:
        st.plotly_chart(make_gauge(prob_picked, "IF KICKSTARTER FEATURES YOU"), use_container_width=True)

    st.caption(
        "We show both because `staff_pick` is decided by Kickstarter after you launch, not "
        "something you control — it's our model's single strongest predictor, worth seeing."
    )

    if prob_not_picked < 0.4:
        st.warning("Your realistic (non-featured) odds are on the lower side — see the chart below "
                    "for how lowering your goal could change that.")
    elif prob_not_picked > 0.6:
        st.success("Your realistic odds look solid — this plan compares well to similar past campaigns.")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1, 1])

    with c1:
        st.markdown("#### How your goal changes your odds")
        goal_sweep_max = min(goal_max, 200_000)
        goal_range = np.geomspace(max(goal_min, 100), max(goal_sweep_max, 1000), 25)
        probs_np = [predict({**base_inputs, "goal": g, "staff_pick": 0}) * 100 for g in goal_range]
        probs_sp = [predict({**base_inputs, "goal": g, "staff_pick": 1}) * 100 for g in goal_range]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=goal_range, y=probs_np, mode="lines", name="Without Staff Pick",
                                   line=dict(color=PRIMARY, width=3)))
        fig.add_trace(go.Scatter(x=goal_range, y=probs_sp, mode="lines", name="If Staff Pick",
                                   line=dict(color=VIOLET, width=2, dash="dot")))
        fig.add_vline(x=goal, line_dash="dash", line_color=MUTED,
                       annotation_text="You", annotation_font_color=MUTED)
        tick_vals = [100, 1000, 5000, 10000, 50000, 100000, 200000]
        tick_text = ["$100", "$1k", "$5k", "$10k", "$50k", "$100k", "$200k"]
        fig.update_layout(
            yaxis_title="Success probability (%)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=CARD, font={"color": TEXT},
            legend=dict(orientation="h", y=-0.3), margin=dict(l=10, r=10, t=10, b=10), height=300,
            yaxis=dict(gridcolor=BORDER, range=[0, 100]),
            xaxis=dict(type="log", title="Funding goal", gridcolor=BORDER,
                        tickmode="array", tickvals=tick_vals, ticktext=tick_text),
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("#### Where you're launching from")
        st.plotly_chart(make_globe(country), use_container_width=True)
        st.caption(f"**{COUNTRY_INFO[country][0]}** highlighted — most campaigns in our data launch from the US and UK.")

    with c3:
        st.markdown("#### How your category compares")
        bench = category_benchmarks.copy() * 100
        colors = [PRIMARY if c == category else CARD_ALT for c in bench.index]
        fig2 = go.Figure(go.Bar(x=bench.values, y=bench.index, orientation="h", marker_color=colors))
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=CARD, font={"color": TEXT, "size": 10},
            xaxis_title="Historical success rate (%)", margin=dict(l=10, r=10, t=10, b=10), height=300,
            xaxis=dict(gridcolor=BORDER, range=[0, 100]), yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.caption(f"**{category}** historically succeeds {category_benchmarks[category]:.0%} of the time.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### Goal × Duration: where's your sweet spot?")
    goal_grid = np.geomspace(max(goal_min, 500), min(goal_max, 150_000), 14)
    dur_grid = np.linspace(max(dur_min, 5), min(dur_max, 60), 10)
    heat_z = [[predict({**base_inputs, "goal": g, "duration_days": d, "staff_pick": 0}) * 100
               for g in goal_grid] for d in dur_grid]
    heat = go.Figure(go.Heatmap(
        x=goal_grid, y=dur_grid, z=heat_z,
        colorscale=[[0, RED_SOFT], [0.5, AMBER], [1, TEAL]],
        colorbar=dict(title="Success %", tickcolor=MUTED, outlinewidth=0),
        hovertemplate="Goal: $%{x:,.0f}<br>Duration: %{y:.0f}d<br>Success: %{z:.1f}%<extra></extra>",
    ))
    heat.add_trace(go.Scatter(
        x=[goal], y=[duration_days], mode="markers", name="You", hoverinfo="skip",
        marker=dict(size=18, color="white", symbol="star", line=dict(width=2, color=PRIMARY)),
    ))
    heat.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=CARD, font={"color": TEXT},
        xaxis=dict(type="log", title="Funding goal", gridcolor=BORDER),
        yaxis=dict(title="Duration (days)", gridcolor=BORDER),
        margin=dict(l=10, r=10, t=10, b=10), height=360, showlegend=False,
    )
    st.plotly_chart(heat, use_container_width=True)
    st.caption("The star marks your current plan. Greener = higher modeled success probability for that "
               "goal/duration combination (staff pick excluded) — hover any cell for its exact value.")

    st.markdown("<br>", unsafe_allow_html=True)
    sim_rate, sim_count, sim_gb, sim_db = find_similar_campaigns(category, goal, duration_days, similarity_benchmarks)
    if sim_rate is not None and sim_count > 0:
        bucket_text = f"same category, {sim_gb} goal, {sim_db} duration" if sim_gb else "same category"
        sim_color = TEAL if sim_rate >= 0.5 else RED_SOFT
        st.markdown(f"""
        <div class="card">
          <span class="badge">SIMILAR PAST CAMPAIGNS</span>
          <p style="margin:10px 0 6px; color:{MUTED}; font-size:14px;">{sim_count:,} historical campaigns like
          yours ({bucket_text}):</p>
          <div style="background:{CARD_ALT}; border-radius:8px; height:14px; overflow:hidden; margin-bottom:8px;">
            <div class="growbar" style="height:100%; width:{sim_rate*100:.1f}%;
                 background:linear-gradient(90deg,{PRIMARY},{TEAL});"></div>
          </div>
          <p style="margin:0; font-size:22px; font-weight:700; color:{sim_color};">{sim_rate:.0%} succeeded</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    recommendations = generate_recommendations(
        {**base_inputs, "staff_pick": 0}, prob_not_picked, num_ranges
    )
    if recommendations:
        row_parts = []
        for i, rec in enumerate(recommendations):
            tag = "BIGGEST OPPORTUNITY" if i == 0 else "ALSO CONSIDER"
            badge_bg = BADGE_BG if i == 0 else BADGE_BG_MUTED
            badge_color = PRIMARY_DARK if i == 0 else MUTED
            row_parts.append(
                f'<div style="display:flex; justify-content:space-between; align-items:center; '
                f'padding:14px 0; border-bottom:1px solid {BORDER}; animation: fadeInUp 0.5s ease {0.15*i:.2f}s both;">'
                f'<div style="max-width:78%;">'
                f'<span class="badge" style="background:{badge_bg}; color:{badge_color};">{tag}</span>'
                f'<p style="margin:8px 0 2px; font-weight:600; color:{TEXT};">{rec["factor"]}</p>'
                f'<p style="margin:0; color:{MUTED}; font-size:14px;">{rec["action"]}</p>'
                f'</div>'
                f'<div style="text-align:right;">'
                f'<p style="margin:0; font-size:22px; font-weight:700; color:{TEAL};">+{rec["delta"]*100:.0f} pts</p>'
                f'<p style="margin:0; color:{MUTED}; font-size:12px;">&rarr; {rec["prob"]:.0%}</p>'
                f'</div></div>'
            )
        rows = "".join(row_parts)
        card_html = (
            f'<div class="card"><span class="badge">RECOMMENDATIONS</span>'
            f'<p style="margin:10px 0 4px; color:{MUTED}; font-size:14px;">Changes to your plan that would most '
            f'improve your realistic (non-featured) odds — each one is the single best value found by testing a '
            f'realistic range for that lever, not a fixed guess:</p>{rows}</div>'
        )
        st.markdown(card_html, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="card">
          <span class="badge">RECOMMENDATIONS</span>
          <p style="margin:10px 0 0; color:{MUTED};">We tested a realistic range of goals, durations, launch months,
          and prep times — none would meaningfully raise your odds further. Your plan already looks
          well-optimized on the factors we can test.</p>
        </div>
        """, unsafe_allow_html=True)

    if blurb_text:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="card">
          <span class="badge">TAGLINE ANALYSIS</span>
          <p style="margin:10px 0 0; color:{TEXT};">Sentiment score: <b>{blurb_feats['sentiment']:+.2f}</b>
          (-1 very negative, +1 very positive). Our research found that vague pitch language
          ("want", "create", "people"...) correlates with lower success — specific, concrete
          descriptions tend to do better.</p>
        </div>
        """, unsafe_allow_html=True)

st.divider()
st.caption(
    "Model: XGBoost (tuned), trained on Kaggle's Kickstarter Full Campaigns dataset, "
    "with sentiment + keyword features from the campaign tagline. "
    "Predictions are estimates based on historical patterns, not guarantees."
)
