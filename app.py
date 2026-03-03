import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from datetime import datetime

# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Singapore Tourism Forecast Dashboard",
    page_icon="🌏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS — Executive Dashboard Theme
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Overall background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%);
    }

    /* Main header */
    .dashboard-header {
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
    }
    .dashboard-header h1 {
        color: #ffffff;
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: 1px;
        margin-bottom: 0.2rem;
    }
    .dashboard-header p {
        color: #8a8aa0;
        font-size: 1rem;
        margin-top: 0;
    }

    /* KPI card styling */
    .kpi-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem 1.2rem;
        text-align: center;
        backdrop-filter: blur(10px);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 32px rgba(99, 102, 241, 0.15);
    }
    .kpi-label {
        color: #8a8aa0;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 0.5rem;
        font-weight: 500;
    }
    .kpi-value {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #8a8aa0;
    }
    .kpi-positive { color: #34d399; }
    .kpi-negative { color: #f87171; }

    /* Section titles */
    .section-title {
        color: #c7c7e0;
        font-size: 1.15rem;
        font-weight: 600;
        margin-top: 2rem;
        margin-bottom: 0.8rem;
        letter-spacing: 0.5px;
    }

    /* Narrative box */
    .narrative-box {
        background: rgba(255, 255, 255, 0.04);
        border-left: 4px solid #6366f1;
        border-radius: 8px;
        padding: 1.2rem 1.5rem;
        color: #d1d1e9;
        font-size: 0.95rem;
        line-height: 1.7;
        margin-top: 1rem;
    }

    /* Divider */
    .exec-divider {
        border: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(99,102,241,0.3), transparent);
        margin: 1.5rem 0;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #141432 0%, #1c1c40 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown {
        color: #c7c7e0;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# DATA & MODEL LOADING (cached)
# ──────────────────────────────────────────────────────────────────────────────
EXOG_COLS = ["is_covid", "changi_passengers", "singapore hotel", "singapore flight", "changi"]
SCALED_FEATURES = ["changi_passengers", "singapore hotel", "singapore flight", "changi"]


@st.cache_data
def load_data():
    """Load and prepare the historical CSV data."""
    df = pd.read_csv("cleaned_forecasting_data.csv", parse_dates=["ds"])
    df = df.sort_values("ds").reset_index(drop=True)
    df.set_index("ds", inplace=True)
    df.index.freq = "MS"  # Monthly Start frequency
    return df


@st.cache_resource
def load_model():
    """Load the pre-trained SARIMAX model."""
    try:
        model = joblib.load("best_sarimax_model.pkl")
        return model
    except FileNotFoundError:
        st.error("❌ **Model file not found.** Please ensure `best_sarimax_model.pkl` is in the app directory.")
        st.stop()
    except Exception as e:
        st.error(f"❌ **Error loading model:** {e}")
        st.stop()


@st.cache_resource
def load_scaler():
    """Load the exogenous variable scaler."""
    try:
        scaler = joblib.load("exog_scaler.pkl")
        return scaler
    except FileNotFoundError:
        st.error("❌ **Scaler file not found.** Please ensure `exog_scaler.pkl` is in the app directory.")
        st.stop()
    except Exception as e:
        st.error(f"❌ **Error loading scaler:** {e}")
        st.stop()


# ──────────────────────────────────────────────────────────────────────────────
# HELPER: Scale exogenous features
# ──────────────────────────────────────────────────────────────────────────────
def scale_exog(df_subset, scaler):
    """
    Scale the 4 continuous exogenous features and combine with is_covid.
    Handles NaN by filling with trailing 12-month average before scaling.
    Returns a DataFrame in EXOG_COLS order.
    """
    exog_raw = df_subset[SCALED_FEATURES].copy()
    # Fill NaN with trailing mean from the full column
    for col in SCALED_FEATURES:
        if exog_raw[col].isna().any():
            valid = exog_raw[col].dropna()
            fill_val = valid.iloc[-12:].mean() if len(valid) >= 12 else valid.mean()
            exog_raw[col] = exog_raw[col].fillna(fill_val)

    exog_scaled = pd.DataFrame(
        scaler.transform(exog_raw),
        index=exog_raw.index,
        columns=exog_raw.columns,
    )

    result = pd.DataFrame(index=df_subset.index)
    result["is_covid"] = df_subset["is_covid"].values
    for col in SCALED_FEATURES:
        result[col] = exog_scaled[col]
    return result[EXOG_COLS]


# ──────────────────────────────────────────────────────────────────────────────
# EXTEND MODEL WITH NEW OBSERVATIONS (cached)
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def extend_model_with_new_data(_model, _scaler, _df):
    """
    If the CSV has observations beyond the model's training period,
    extend the model using model.apply() so that forecasts start from
    the latest available data point.
    """
    model_end = _model.model.data.dates[-1]
    data_end = _df.index[-1]

    if data_end > model_end:
        # Select only the new data after the model's training end
        new_data = _df.loc[_df.index > model_end]
        new_exog = scale_exog(new_data, _scaler)
        extended_model = _model.apply(new_data["y"], exog=new_exog)
        return extended_model
    return _model


# ──────────────────────────────────────────────────────────────────────────────
# FORECASTING LOGIC
# ──────────────────────────────────────────────────────────────────────────────
def create_future_exog(df, horizon, scaler):
    """
    Build a future exogenous DataFrame for the forecast horizon.
    - is_covid = 0  (NOT scaled — binary flag)
    - Other 4 features = trailing 12-month average (ignoring NaN), then scaled
    """
    # Compute trailing averages from last 12 non-NaN rows per feature
    fill_values = {}
    for col in SCALED_FEATURES:
        valid = df[col].dropna()
        fill_values[col] = valid.iloc[-12:].mean() if len(valid) >= 12 else valid.mean()

    # Build future DataFrame
    last_date = df.index[-1]
    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=horizon, freq="MS")

    # Create the 4 continuous features and scale them
    future_cont = pd.DataFrame(index=future_dates)
    for col in SCALED_FEATURES:
        future_cont[col] = fill_values[col]

    future_cont_scaled = pd.DataFrame(
        scaler.transform(future_cont),
        index=future_cont.index,
        columns=future_cont.columns,
    )

    # Prepend is_covid (unscaled binary) and assemble in EXOG_COLS order
    future_exog_scaled = pd.DataFrame(index=future_dates)
    future_exog_scaled["is_covid"] = 0
    for col in SCALED_FEATURES:
        future_exog_scaled[col] = future_cont_scaled[col]

    # Ensure final column order matches what the model expects
    future_exog_scaled = future_exog_scaled[EXOG_COLS]
    return future_exog_scaled


def generate_forecast(model, future_exog_scaled, horizon, alpha=0.20):
    """
    Use the SARIMAX model to forecast with confidence intervals.
    alpha=0.20 gives the 80% confidence interval.
    """
    forecast_result = model.get_forecast(steps=horizon, exog=future_exog_scaled, alpha=alpha)
    forecast_mean = forecast_result.predicted_mean
    conf_int = forecast_result.conf_int(alpha=alpha)
    return forecast_mean, conf_int


# ──────────────────────────────────────────────────────────────────────────────
# DYNAMIC NARRATIVE
# ──────────────────────────────────────────────────────────────────────────────
def build_narrative(forecast_mean, last_actual, horizon):
    """Generate a dynamic text narrative in Indonesian from the forecast results."""
    first_forecast = forecast_mean.iloc[0]
    last_forecast = forecast_mean.iloc[-1]
    peak_val = forecast_mean.max()
    peak_date = forecast_mean.idxmax()
    trough_val = forecast_mean.min()
    trough_date = forecast_mean.idxmin()

    mom_growth = ((first_forecast - last_actual) / last_actual) * 100

    # Determine overall trend direction
    trend_slope = np.polyfit(range(len(forecast_mean)), forecast_mean.values, 1)[0]

    parts = []

    if trend_slope > 0:
        parts.append(
            f"📈 <b>Prospek: Positif.</b> Model memproyeksikan tren kenaikan selama "
            f"<b>{horizon} bulan</b> ke depan, dengan jumlah pengunjung diperkirakan "
            f"mencapai puncak sebesar <b>{peak_val:,.0f}</b> pada <b>{peak_date.strftime('%B %Y')}</b>."
        )
    elif trend_slope < 0:
        parts.append(
            f"📉 <b>Prospek: Waspada.</b> Model memproyeksikan tren penurunan selama "
            f"<b>{horizon} bulan</b> ke depan. Titik terendah diproyeksikan sebesar "
            f"<b>{trough_val:,.0f}</b> pengunjung pada <b>{trough_date.strftime('%B %Y')}</b>."
        )
    else:
        parts.append(
            f"➡️ <b>Prospek: Stabil.</b> Model memproyeksikan jumlah pengunjung yang relatif stabil "
            f"selama <b>{horizon} bulan</b> ke depan."
        )

    if mom_growth >= 0:
        parts.append(
            f"Dibandingkan bulan terakhir yang tercatat, bulan pertama proyeksi menunjukkan "
            f"kenaikan sebesar <b>+{mom_growth:.1f}%</b>."
        )
    else:
        parts.append(
            f"Dibandingkan bulan terakhir yang tercatat, bulan pertama proyeksi menunjukkan "
            f"penurunan sebesar <b>{mom_growth:.1f}%</b>."
        )

    total_visitors = forecast_mean.sum()
    avg_monthly = forecast_mean.mean()
    parts.append(
        f"Total proyeksi pengunjung selama periode ini adalah <b>{total_visitors:,.0f}</b>, "
        f"dengan rata-rata <b>{avg_monthly:,.0f}</b> per bulan."
    )

    return " ".join(parts)


# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎛️ Dashboard Controls")
    st.markdown("<hr class='exec-divider'>", unsafe_allow_html=True)

    forecast_horizon = st.slider(
        "📅 Forecast Horizon (Months)",
        min_value=1,
        max_value=24,
        value=12,
        help="Number of months to project into the future.",
    )

    show_full_history = st.checkbox(
        "📊 Show Full Historical Data",
        value=False,
        help="If unchecked, only data from 2018 onwards is displayed. Check to see all data from 2008.",
    )

    st.markdown("<hr class='exec-divider'>", unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#6b6b8d; font-size:0.75rem; text-align:center;'>"
        "Powered by SARIMAX · Streamlit<br>Singapore Tourism Board Data</p>",
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# MAIN DASHBOARD
# ──────────────────────────────────────────────────────────────────────────────
# Header
st.markdown(
    "<div class='dashboard-header'>"
    "<h1>🌏 Singapore Tourism Forecast Dashboard</h1>"
    "<p>Executive overview of international visitor arrivals — powered by SARIMAX</p>"
    "</div>",
    unsafe_allow_html=True,
)
st.markdown("<hr class='exec-divider'>", unsafe_allow_html=True)

# Load everything
df = load_data()
raw_model = load_model()
scaler = load_scaler()

# Extend model with any new observations beyond its training period
model = extend_model_with_new_data(raw_model, scaler, df)

# Generate forecast
future_exog_scaled = create_future_exog(df, forecast_horizon, scaler)
forecast_mean, conf_int = generate_forecast(model, future_exog_scaled, forecast_horizon)

# ── KPI CARDS ─────────────────────────────────────────────────────────────────
last_actual = df["y"].dropna().iloc[-1]
first_forecast = forecast_mean.iloc[0]
last_forecast = forecast_mean.iloc[-1]
horizon_growth = ((last_forecast - last_actual) / last_actual) * 100
total_projected = forecast_mean.sum()

growth_color = "kpi-positive" if horizon_growth >= 0 else "kpi-negative"
growth_arrow = "▲" if horizon_growth >= 0 else "▼"

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        f"""<div class='kpi-card'>
            <div class='kpi-label'>Projected Visitors Next Month</div>
            <div class='kpi-value'>{first_forecast:,.0f}</div>
            <div class='kpi-sub'>{forecast_mean.index[0].strftime('%B %Y')}</div>
        </div>""",
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        f"""<div class='kpi-card'>
            <div class='kpi-label'>Growth over Horizon</div>
            <div class='kpi-value {growth_color}'>{growth_arrow} {abs(horizon_growth):.1f}%</div>
            <div class='kpi-sub'>{forecast_mean.index[-1].strftime('%B %Y')} vs. {df['y'].dropna().index[-1].strftime('%B %Y')}</div>
        </div>""",
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        f"""<div class='kpi-card'>
            <div class='kpi-label'>Total Projected Visitors</div>
            <div class='kpi-value'>{total_projected:,.0f}</div>
            <div class='kpi-sub'>Over {forecast_horizon} month{'s' if forecast_horizon > 1 else ''}</div>
        </div>""",
        unsafe_allow_html=True,
    )

# ── INTERACTIVE CHART ─────────────────────────────────────────────────────────
st.markdown("<p class='section-title'>📊 Visitor Arrivals — Historical & Forecast</p>", unsafe_allow_html=True)

# Filter history based on sidebar toggle
if show_full_history:
    hist = df["y"].dropna()
else:
    hist = df.loc[df.index >= "2018-01-01", "y"].dropna()

# Confidence interval columns
lower_col = conf_int.columns[0]
upper_col = conf_int.columns[1]

fig = go.Figure()

# Historical actuals
fig.add_trace(go.Scatter(
    x=hist.index,
    y=hist.values,
    mode="lines",
    name="Historical Actuals",
    line=dict(color="#60a5fa", width=2.5),
    hovertemplate="<b>%{x|%b %Y}</b><br>Visitors: %{y:,.0f}<extra></extra>",
))

# Confidence interval (shaded area)
fig.add_trace(go.Scatter(
    x=list(forecast_mean.index) + list(forecast_mean.index[::-1]),
    y=list(conf_int[upper_col].values) + list(conf_int[lower_col].values[::-1]),
    fill="toself",
    fillcolor="rgba(251, 146, 60, 0.15)",
    line=dict(color="rgba(0,0,0,0)"),
    name="80% Confidence Interval",
    hoverinfo="skip",
    showlegend=True,
))

# Forecast line
fig.add_trace(go.Scatter(
    x=forecast_mean.index,
    y=forecast_mean.values,
    mode="lines+markers",
    name="Forecast",
    line=dict(color="#fb923c", width=2.5, dash="dash"),
    marker=dict(size=5, color="#fb923c"),
    hovertemplate="<b>%{x|%b %Y}</b><br>Forecast: %{y:,.0f}<extra></extra>",
))

# Bridge line connecting last actual to first forecast
fig.add_trace(go.Scatter(
    x=[hist.index[-1], forecast_mean.index[0]],
    y=[hist.values[-1], forecast_mean.values[0]],
    mode="lines",
    line=dict(color="#fb923c", width=1.5, dash="dot"),
    showlegend=False,
    hoverinfo="skip",
))

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#c7c7e0"),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
        bgcolor="rgba(0,0,0,0)",
        font=dict(size=12),
    ),
    xaxis=dict(
        title="",
        gridcolor="rgba(255,255,255,0.05)",
        showgrid=True,
        tickformat="%b %Y",
    ),
    yaxis=dict(
        title="Visitor Arrivals",
        gridcolor="rgba(255,255,255,0.05)",
        showgrid=True,
        tickformat=",",
    ),
    margin=dict(l=60, r=30, t=40, b=50),
    height=500,
    hovermode="x unified",
)

st.plotly_chart(fig, use_container_width=True)

# ── DYNAMIC NARRATIVE ─────────────────────────────────────────────────────────
st.markdown("<p class='section-title'>🔍 Forecast Insight</p>", unsafe_allow_html=True)

narrative = build_narrative(forecast_mean, last_actual, forecast_horizon)
st.markdown(f"<div class='narrative-box'>{narrative}</div>", unsafe_allow_html=True)

# Footer
st.markdown("<hr class='exec-divider'>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#4a4a6a; font-size:0.75rem;'>"
    "© 2025 Singapore Tourism Forecast Dashboard · Data sourced from STB & Google Trends"
    "</p>",
    unsafe_allow_html=True,
)
