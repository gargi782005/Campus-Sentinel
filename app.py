import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Campus Wi-Fi Login Abuse Detection",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "processed" / "rba_features.csv"
TEST_PATH = BASE_DIR / "dataset" / "processed" / "test.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
IMPORTANCE_PATH = BASE_DIR / "results" / "feature_importance.csv"

SEQUENCE_PATH = BASE_DIR / "results" / "login_failure_success_sequences.csv"
SEQUENCE_USER_PATH = BASE_DIR / "results" / "login_sequence_user_summary.csv"
SEQUENCE_IP_PATH = BASE_DIR / "results" / "login_sequence_ip_summary.csv"

THRESHOLD = 0.80

ICON_URL = "https://cdn.jsdelivr.net/npm/lucide-static@0.460.0/icons/{}.svg"

NAV_ITEMS = [
    ("Overview", "layout-dashboard"),
    ("Login Analytics", "chart-column"),
    ("Threat Detection", "shield-alert"),
    ("Model Performance", "gauge"),
    ("Feature Importance", "list-ordered"),
]


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --blue: #1764F5;
    --orange: #F5A623;
    --background: #F7F8FA;
    --text: #20242B;
    --muted: #858B95;
    --border: #E9EBEF;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--text);
}

.block-container {
    max-width: 1500px;
    padding: 4rem 2rem 3rem;
}

[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E9EBEF;
}

[data-testid="stSidebar"] > div:first-child {
    padding: 1.2rem 1rem;
}

[data-testid="stSidebar"] hr {
    border-color: #EEEEEE;
}

@media(min-width: 769px) {
    [data-testid="stSidebarCollapseButton"] {
        display: none !important;
    }
}

[data-testid="stSidebar"] [data-testid="stButton"] {
    width: 100%;
    margin-bottom: 7px;
}

[data-testid="stSidebar"] [data-testid="stButton"] button {
    width: 100%;
    min-height: 44px;
    border-radius: 9px;
    padding: 9px 14px;
    text-align: left;
    justify-content: flex-start;
    gap: 10px;
    font-size: 13px;
    font-weight: 500;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stButton"] button div {
    justify-content: flex-start;
    text-align: left;
}

[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
    background: #FFFFFF !important;
    color: #626B76 !important;
    border: 1px solid transparent !important;
    box-shadow: none !important;
}

[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
    background: #EEF3FF !important;
    color: #1764F5 !important;
    border-color: #EEF3FF !important;
}

[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    background: #1764F5 !important;
    color: #FFFFFF !important;
    border: 1px solid #1764F5 !important;
    font-weight: 700 !important;
    box-shadow: 0 3px 8px rgba(23,100,245,0.15) !important;
}

[data-testid="stSidebar"] [data-testid="stButton"] button p {
    font-size: 13px;
    margin: 0;
}

[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    font-size: 11px;
    font-weight: 600;
    color: #89919C;
    letter-spacing: .04em;
}

[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #FFFFFF;
    border-color: #E4E7EB;
    border-radius: 7px;
}

.main-title {
    font-size: 21px;
    font-weight: 800;
    color: #20242B;
    letter-spacing: -.7px;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 13px;
    color: #858B95;
    margin-bottom: 24px;
}

.section-title {
    font-size: 17px;
    font-weight: 700;
    color: #292E36;
    margin-top: 24px;
    margin-bottom: 13px;
}

.project-title {
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 30px;
    font-weight: 800;
    color: #1764F5;
    padding-bottom: 16px;
    margin-bottom: 20px;
    border-bottom: 1px solid #E9EBEF;
}

.metric-card {
    background: #FFFFFF;
    border: 1px solid #ECEEF1;
    border-radius: 12px;
    padding: 19px 20px;
    min-height: 125px;
    box-shadow: 0 2px 8px rgba(0,0,0,.025);
}

.metric-label {
    display: flex;
    align-items: center;
    gap: 8px;
    color: #858B95;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: .06em;
}

.metric-value {
    color: #1764F5;
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
    overflow-wrap: anywhere;
}

.metric-note {
    color: #999FA8;
    font-size: 11px;
    margin-top: 5px;
}

.status-pill {
    display: inline-block;
    background: #EAF1FF;
    color: #1764F5;
    padding: 6px 11px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 700;
}

[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #ECEEF1;
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 2px 8px rgba(0,0,0,.02);
}

[data-testid="stDataFrame"] {
    border: 1px solid #ECEEF1;
    border-radius: 10px;
    overflow: hidden;
}

[data-testid="stMain"] .stButton button,
[data-testid="stMain"] .stDownloadButton button {
    background: #1764F5;
    color: #FFFFFF;
    border: none;
    border-radius: 7px;
    padding: 9px 16px;
    font-weight: 600;
}

[data-testid="stMain"] .stButton button:hover,
[data-testid="stMain"] .stDownloadButton button:hover {
    background: #1052D0;
    color: #FFFFFF;
}

.lucide-icon {
    display: inline-block;
    flex-shrink: 0;
    background-color: currentColor;
    mask: var(--icon) center / contain no-repeat;
    -webkit-mask: var(--icon) center / contain no-repeat;
}

hr {
    border-color: #E9EBEF;
}

@media(max-width: 900px) {
    .block-container {
        padding: 1rem;
    }
}

/* Plotly toolbar - high visibility */
.js-plotly-plot .modebar-container {
    opacity: 1 !important;
}

.js-plotly-plot .modebar {
    background: transparent !important;
    opacity: 1 !important;
}

.js-plotly-plot .modebar-btn {
    background-color: #f1f5f9 !important;
    color: #334155 !important;
    opacity: 1 !important;
    border-radius: 5px !important;
    margin: 2px !important;
    padding: 4px !important;
    box-shadow: none !important;
}

.js-plotly-plot .modebar-btn svg {
    opacity: 1 !important;
}

.js-plotly-plot .modebar-btn svg path {
    fill: #334155 !important;
    stroke: #334155 !important;
}

.js-plotly-plot .modebar-btn:hover {
    background-color: #dbeafe !important;
    color: #1d4ed8 !important;
}

.js-plotly-plot .modebar-btn:hover svg path {
    fill: #1d4ed8 !important;
    stroke: #1d4ed8 !important;
}

</style>
""", unsafe_allow_html=True)

nav_css = "".join(
    f""".st-key-nav_{name.lower().replace(' ', '_')} button::before {{
        content: ""; width: 17px; height: 17px; flex-shrink: 0;
        background-color: currentColor;
        mask: url({ICON_URL.format(icon_name)}) center / contain no-repeat;
        -webkit-mask: url({ICON_URL.format(icon_name)}) center / contain no-repeat;
    }}"""
    for name, icon_name in NAV_ITEMS
)

st.html(f"<style>{nav_css}</style>")


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def to_bool(series):
    """Convert True/False, 1/0 or yes/no values to booleans."""

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0", "yes"])
    )


def icon(name, size=16):
    return (
        f'<span class="lucide-icon" style="--icon:url({ICON_URL.format(name)});'
        f'width:{size}px;height:{size}px;"></span>'
    )


def metric_card(label, value, note="", icon_name="activity"):
    st.html(
        '<div class="metric-card">'
        f'<div class="metric-label">{icon(icon_name)}{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-note">{note}</div>'
        '</div>'
    )


def section_title(text):
    st.html(f'<div class="section-title">{text}</div>')


def show_chart(fig, height=330):
    st.plotly_chart(
        chart_layout(fig, height),
        width="stretch",
        config={
            "displaylogo": False,
            "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"]
        }
    )


def chart_layout(fig, height=330):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=15, r=15, t=75, b=15),
        title=dict(y=0.91, yanchor="middle", x=0.02),
        font=dict(
            family="Inter",
            color="#344454",
            size=12
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )

    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E9EDF1")

    return fig


def page_heading(title, subtitle):
    st.html(
        '<div class="project-title">'
        'Campus Wi-Fi Login Abuse Detection</div>'
        f'<div class="main-title">{title}</div>'
        f'<div class="subtitle">{subtitle}</div>'
    )


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    df = pd.read_csv(DATA_PATH)

    df["Login Timestamp"] = pd.to_datetime(
        df["Login Timestamp"],
        errors="coerce",
        utc=True
    )

    df["Login Successful"] = to_bool(df["Login Successful"])
    df["Is Account Takeover"] = to_bool(df["Is Account Takeover"])
    df["Is Weekend"] = to_bool(df["Is Weekend"])
    df["Is Night Login"] = to_bool(df["Is Night Login"])

    df = df.dropna(subset=["Login Timestamp"])

    return df


@st.cache_data
def load_test_data():
    return pd.read_csv(TEST_PATH)


@st.cache_data
def load_importance():
    return pd.read_csv(IMPORTANCE_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# =========================================================
# NEW: SEQUENCE ANALYSIS DATA LOADERS
# =========================================================

@st.cache_data
def load_sequence_data():

    seq = pd.read_csv(
        SEQUENCE_PATH,
        dtype={"User ID": "string"}
    )

    seq["Login Timestamp"] = pd.to_datetime(
        seq["Login Timestamp"],
        errors="coerce",
        utc=True
    )

    bool_columns = [
        "New IP Compared to Previous Success",
        "New Browser Compared to Previous Success",
        "New OS Compared to Previous Success",
        "Is Account Takeover"
    ]

    for col in bool_columns:
        if col in seq.columns:
            seq[col] = to_bool(seq[col])

    if "Recent Failed Attempts" in seq.columns:
        seq["Recent Failed Attempts"] = pd.to_numeric(
            seq["Recent Failed Attempts"],
            errors="coerce"
        ).fillna(0)

    seq = seq.dropna(subset=["Login Timestamp"])

    return seq


@st.cache_data
def load_sequence_user_summary():
    return pd.read_csv(
        SEQUENCE_USER_PATH,
        dtype={"User ID": "string"}
    )


@st.cache_data
def load_sequence_ip_summary():
    return pd.read_csv(SEQUENCE_IP_PATH)


# =========================================================
# APPLICATION DATA
# =========================================================

try:

    df = load_data()
    test_df = load_test_data()
    importance_df = load_importance()
    model = load_model()

    # NEW: Load sequence-analysis results
    sequence_df = load_sequence_data()
    sequence_user_df = load_sequence_user_summary()
    sequence_ip_df = load_sequence_ip_summary()

except Exception as e:

    st.error(f"Unable to load project files: {e}")

    st.info(
        "Check dataset/processed, models and results folders. "
        "Also verify that all three sequence-analysis CSV files exist."
    )

    st.stop()


# =========================================================
# MODEL PREDICTIONS
# =========================================================

@st.cache_data
def create_test_predictions(_model, data, threshold):

    if hasattr(_model, "feature_names_in_"):
        X = data[list(_model.feature_names_in_)]
    else:
        X = data.drop(
            columns=["Is Account Takeover"],
            errors="ignore"
        )

    y = to_bool(
        data["Is Account Takeover"]
    ).astype(int)

    probabilities = _model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    result = data.copy()

    result["Risk Score"] = probabilities
    result["Predicted Attack"] = predictions

    result["Detection Status"] = np.where(
        predictions == 1,
        "Suspicious",
        "Normal"
    )

    return result, y, predictions, probabilities


try:

    prediction_df, y_test, y_pred, y_prob = create_test_predictions(
        model,
        test_df,
        THRESHOLD
    )

except Exception as e:

    st.error(f"Model prediction error: {e}")
    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.html(
        '<div style="font-size:10px;font-weight:700;color:#9299A3;'
        'letter-spacing:1.5px;margin:15px 0;">MAIN MENU</div>'
    )

    if "active_page" not in st.session_state:
        st.session_state.active_page = "Overview"

    def open_page(name):
        st.session_state.active_page = name

    for page_name, _ in NAV_ITEMS:

        st.button(
            page_name,
            key=f"nav_{page_name.lower().replace(' ', '_')}",
            type="primary" if st.session_state.active_page == page_name else "secondary",
            width="stretch",
            on_click=open_page,
            args=(page_name,)
        )

    page = st.session_state.active_page

    st.markdown("---")

    st.html(
        '<div style="font-size:10px;font-weight:700;color:#9299A3;'
        'letter-spacing:1.5px;margin:10px 0 12px;">DATA FILTERS</div>'
    )

    min_date = df["Login Timestamp"].min().date()
    max_date = df["Login Timestamp"].max().date()

    date_range = st.date_input(
        "Login date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="sidebar_login_date_range"
    )

    countries = sorted(
        df["Country"].dropna().astype(str).unique().tolist()
    )

    selected_countries = st.multiselect(
        "Country",
        countries,
        default=[],
        key="sidebar_country_filter"
    )

    devices = sorted(
        df["Device Type"].dropna().astype(str).unique().tolist()
    )

    selected_devices = st.multiselect(
        "Device type",
        devices,
        default=[],
        key="sidebar_device_filter"
    )

    st.markdown("---")

    st.html(
        '<div style="padding:8px 3px;">'
        '<div style="font-size:11px;font-weight:700;color:#1764F5;letter-spacing:1px;">'
        'MODEL STATUS</div>'
        '<div style="display:flex;align-items:center;gap:7px;font-size:12px;'
        'color:#555555;margin-top:10px;">'
        f'<span style="color:#1F9D55;display:flex;">{icon("circle-check", 14)}</span>'
        'Random Forest loaded</div>'
        '<div style="font-size:11px;color:#9299A3;margin-top:7px;">'
        f'Decision threshold: {THRESHOLD:.2f}</div>'
        '</div>'
    )

    st.markdown("---")

    st.html(
        '<div style="font-size:11px;color:#9299A3;text-align:center;line-height:1.8;">'
        'MSc Data Science Project<br>Campus Network Security</div>'
    )


# =========================================================
# APPLY FILTERS - ONLY ONCE
# =========================================================

filtered_df = df.copy()

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:

    start_date, end_date = date_range

    filtered_df = filtered_df[
        (filtered_df["Login Timestamp"].dt.date >= start_date)
        &
        (filtered_df["Login Timestamp"].dt.date <= end_date)
    ]

if selected_countries:

    filtered_df = filtered_df[
        filtered_df["Country"].astype(str).isin(selected_countries)
    ]

if selected_devices:

    filtered_df = filtered_df[
        filtered_df["Device Type"].astype(str).isin(selected_devices)
    ]


if page in ("Overview", "Login Analytics") and filtered_df.empty:

    st.warning("No login records match these filters. Widen the date range or clear a filter.")
    st.stop()


# =========================================================
# PAGE 1 - OVERVIEW
# =========================================================

if page == "Overview":

    page_heading(
        "Security overview",
        "Authentication activity, login behaviour and account takeover indicators across the selected dataset."
    )

    st.html('<span class="status-pill">Dataset loaded successfully</span>')

    total = len(filtered_df)

    successful = int(
        filtered_df["Login Successful"].sum()
    )

    failed = total - successful

    takeovers = int(
        filtered_df["Is Account Takeover"].sum()
    )

    success_rate = (
        successful / total * 100 if total else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "TOTAL LOGIN ATTEMPTS",
            f"{total:,}",
            "Filtered records",
            icon_name="log-in"
        )

    with c2:
        metric_card(
            "SUCCESSFUL LOGINS",
            f"{successful:,}",
            f"{success_rate:.1f}% of attempts",
            icon_name="circle-check"
        )

    with c3:
        metric_card(
            "FAILED LOGINS",
            f"{failed:,}",
            "Authentication failures",
            icon_name="circle-x"
        )

    with c4:
        metric_card(
            "TAKEOVER LABELS",
            f"{takeovers:,}",
            "Dataset-labelled events",
            icon_name="user-x"
        )

    section_title("Authentication activity")

    trend_df = (
        filtered_df
        .assign(Date=filtered_df["Login Timestamp"].dt.date)
        .groupby("Date")
        .agg(
            Total=("Login Successful", "size"),
            Successful=("Login Successful", "sum")
        )
        .reset_index()
    )

    trend_df["Failed"] = (
        trend_df["Total"] - trend_df["Successful"]
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=trend_df["Date"],
        y=trend_df["Successful"],
        name="Successful",
        mode="lines",
        line=dict(color="#1764F5", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(23,100,245,0.10)"
    ))

    fig.add_trace(go.Scatter(
        x=trend_df["Date"],
        y=trend_df["Failed"],
        name="Failed",
        mode="lines",
        line=dict(color="#F5A623", width=2)
    ))

    fig.update_layout(
        title="Daily login activity",
        xaxis_title="Date",
        yaxis_title="Number of logins"
    )

    show_chart(fig, 350)

    left, right = st.columns(2)

    with left:

        device_counts = (
            filtered_df["Device Type"]
            .fillna("Unknown")
            .value_counts()
            .reset_index()
        )

        device_counts.columns = ["Device", "Count"]

        fig = px.pie(
            device_counts,
            names="Device",
            values="Count",
            hole=0.62,
            title="Login distribution by device"
        )

        fig.update_traces(
            marker=dict(
                colors=[
                    "#1764F5",
                    "#8CB4FF",
                    "#F8D58A",
                    "#F5A623",
                    "#DCE5F2"
                ]
            )
        )

        show_chart(fig)

    with right:

        status_counts = pd.DataFrame({
            "Status": ["Successful", "Failed"],
            "Count": [successful, failed]
        })

        fig = px.bar(
            status_counts,
            x="Status",
            y="Count",
            color="Status",
            title="Successful vs failed logins",
            color_discrete_map={
                "Successful": "#1764F5",
                "Failed": "#F5A623"
            }
        )

        fig.update_layout(showlegend=False)

        show_chart(fig)

    section_title("Geographical activity")

    country_data = (
        filtered_df["Country"]
        .fillna("Unknown")
        .value_counts()
        .head(10)
        .reset_index()
    )

    country_data.columns = ["Country", "Logins"]

    fig = px.bar(
        country_data.sort_values("Logins"),
        x="Logins",
        y="Country",
        orientation="h",
        title="Top 10 countries by login volume",
        color_discrete_sequence=["#1764F5"]
    )

    show_chart(fig, 370)


# =========================================================
# PAGE 2 - LOGIN ANALYTICS
# =========================================================

elif page == "Login Analytics":

    page_heading(
        "Login analytics",
        "Explore login timing, geographical activity and device behaviour."
    )

    left, right = st.columns(2)

    with left:

        hour_data = (
            filtered_df["Login Hour"]
            .value_counts()
            .reindex(range(24), fill_value=0)
            .sort_index()
            .reset_index()
        )

        hour_data.columns = ["Hour", "Logins"]

        fig = px.area(
            hour_data,
            x="Hour",
            y="Logins",
            title="Login activity across 24 hours"
        )

        fig.update_traces(
            line_color="#1764F5",
            fillcolor="rgba(23,100,245,0.14)"
        )

        fig.update_xaxes(
            tickmode="linear",
            dtick=2
        )

        show_chart(fig)

    with right:

        day_order = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ]

        day_data = (
            filtered_df["Login Day"]
            .value_counts()
            .reindex(day_order, fill_value=0)
            .reset_index()
        )

        day_data.columns = ["Day", "Logins"]

        fig = px.bar(
            day_data,
            x="Day",
            y="Logins",
            title="Login activity by day",
            color_discrete_sequence=["#F5A623"]
        )

        show_chart(fig)

    section_title("Login behaviour by device")

    device_data = (
        filtered_df
        .groupby("Device Type", dropna=False)
        .agg(
            Total=("Login Successful", "size"),
            Failed=("Login Successful", lambda x: (~x).sum())
        )
        .reset_index()
    )

    device_data["Device Type"] = (
        device_data["Device Type"].fillna("Unknown")
    )

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=device_data["Device Type"],
        y=device_data["Total"] - device_data["Failed"],
        name="Successful",
        marker_color="#1764F5"
    ))

    fig.add_trace(go.Bar(
        x=device_data["Device Type"],
        y=device_data["Failed"],
        name="Failed",
        marker_color="#F5A623"
    ))

    fig.update_layout(
        barmode="stack",
        title="Successful and failed logins by device",
        xaxis_title="Device",
        yaxis_title="Login count"
    )

    show_chart(fig)

    section_title("Country-level login activity")

    country_data = (
        filtered_df
        .groupby("Country", dropna=False)
        .agg(
            Total_Logins=("Login Successful", "size"),
            Failed_Logins=("Login Successful", lambda x: (~x).sum()),
            Successful_Logins=("Login Successful", "sum")
        )
        .reset_index()
        .sort_values("Total_Logins", ascending=False)
        .head(15)
    )

    country_data["Country"] = (
        country_data["Country"].fillna("Unknown")
    )

    st.dataframe(
        country_data,
        width="stretch",
        hide_index=True
    )

    # =====================================================
    # NEW: LOGIN FAILURE-TO-SUCCESS SEQUENCE ANALYSIS
    # =====================================================

    st.markdown("---")

    section_title("Login failure-to-success sequence analysis")

    st.caption(
        "Analysis of successful logins that were preceded by failed login attempts. "
        "These results are calculated separately from the Random Forest model."
    )

    # Apply the selected date range to the sequence records.
    # Country and device filters are not applied because these
    # sequence output files do not contain those columns.

    sequence_filtered = sequence_df.copy()

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:

        seq_start, seq_end = date_range

        sequence_filtered = sequence_filtered[
            (sequence_filtered["Login Timestamp"].dt.date >= seq_start)
            &
            (sequence_filtered["Login Timestamp"].dt.date <= seq_end)
        ]

    sequence_total = len(sequence_filtered)

    sequence_users = (
        sequence_filtered["User ID"].nunique()
        if "User ID" in sequence_filtered.columns
        else 0
    )

    repeated_failures = (
        int(
            (sequence_filtered["Recent Failed Attempts"] >= 3).sum()
        )
        if "Recent Failed Attempts" in sequence_filtered.columns
        else 0
    )

    new_ip = (
        int(
            sequence_filtered[
                "New IP Compared to Previous Success"
            ].sum()
        )
        if "New IP Compared to Previous Success" in sequence_filtered.columns
        else 0
    )

    new_browser = (
        int(
            sequence_filtered[
                "New Browser Compared to Previous Success"
            ].sum()
        )
        if "New Browser Compared to Previous Success" in sequence_filtered.columns
        else 0
    )

    new_os = (
        int(
            sequence_filtered[
                "New OS Compared to Previous Success"
            ].sum()
        )
        if "New OS Compared to Previous Success" in sequence_filtered.columns
        else 0
    )

    # First row of sequence metrics

    s1, s2, s3 = st.columns(3)

    with s1:
        metric_card(
            "FAILURE-TO-SUCCESS SEQUENCES",
            f"{sequence_total:,}",
            "Successful logins preceded by failures",
            icon_name="git-merge"
        )

    with s2:
        metric_card(
            "UNIQUE USERS",
            f"{sequence_users:,}",
            "Users represented in sequences",
            icon_name="users"
        )

    with s3:
        metric_card(
            "3+ RECENT FAILURES",
            f"{repeated_failures:,}",
            "Sequences with at least 3 recent failures",
            icon_name="triangle-alert"
        )

    # Second row of sequence metrics

    s4, s5, s6 = st.columns(3)

    with s4:
        metric_card(
            "NEW IP ADDRESS",
            f"{new_ip:,}",
            "Compared with previous successful login",
            icon_name="globe"
        )

    with s5:
        metric_card(
            "NEW BROWSER",
            f"{new_browser:,}",
            "Compared with previous successful login",
            icon_name="monitor"
        )

    with s6:
        metric_card(
            "NEW OPERATING SYSTEM",
            f"{new_os:,}",
            "Compared with previous successful login",
            icon_name="laptop"
        )

    # Sequence charts

    left, right = st.columns(2)

    with left:

        section_title("Behavioural signal distribution")

        signal_data = pd.DataFrame({
            "Signal": [
                "3+ recent failures",
                "New IP address",
                "New browser",
                "New operating system"
            ],
            "Events": [
                repeated_failures,
                new_ip,
                new_browser,
                new_os
            ]
        })

        fig = px.bar(
            signal_data,
            x="Events",
            y="Signal",
            orientation="h",
            color_discrete_sequence=["#1764F5"]
        )

        fig.update_layout(
            title="Frequency of behavioural indicators",
            xaxis_title="Number of events",
            yaxis_title=""
        )

        show_chart(fig, 340)

    with right:

        section_title("Daily failure-to-success sequences")

        if not sequence_filtered.empty:

            daily_sequences = (
                sequence_filtered
                .assign(
                    Date=sequence_filtered["Login Timestamp"].dt.date
                )
                .groupby("Date")
                .size()
                .reset_index(name="Sequences")
            )

            fig = px.line(
                daily_sequences,
                x="Date",
                y="Sequences",
                markers=True,
                color_discrete_sequence=["#1764F5"]
            )

            fig.update_layout(
                title="Daily sequence trend",
                xaxis_title="Date",
                yaxis_title="Number of sequences"
            )

            show_chart(fig, 340)

        else:
            st.info("No sequences found for the selected date range.")

    section_title("Understanding the sequence indicators")

    st.markdown("""
    - **Repeated failures:** Multiple unsuccessful login attempts before a successful login.
    - **New IP address:** The successful login uses a different IP address compared with the previous successful login.
    - **New browser:** Browser information differs from the previous successful login.
    - **New operating system:** Operating system information differs from the previous successful login.

    These indicators help identify unusual authentication behaviour. A new IP address,
    browser or operating system does not automatically mean an account has been compromised.
    """)

    st.info(
        "Sequence analysis identifies behavioural indicators, not confirmed attacks. "
        "Multiple indicators and additional context should be reviewed before classifying an event as suspicious."
    )


# =========================================================
# PAGE 3 - THREAT DETECTION
# =========================================================

elif page == "Threat Detection":

    page_heading(
        "Threat detection centre",
        "Review model-flagged login records from the held-out test dataset."
    )

    st.caption("Sidebar filters do not apply here: this page always uses the full test set.")

    alerts = prediction_df[
        prediction_df["Predicted Attack"] == 1
    ].copy()

    total_alerts = len(alerts)

    actual_correct = int(
        (
            (prediction_df["Predicted Attack"] == 1)
            &
            to_bool(prediction_df["Is Account Takeover"])
        ).sum()
    )

    false_alerts = total_alerts - actual_correct

    a, b, c = st.columns(3)

    with a:
        metric_card(
            "FLAGGED LOGINS",
            f"{total_alerts:,}",
            f"At threshold {THRESHOLD:.2f}",
            icon_name="flag"
        )

    with b:
        metric_card(
            "TRUE POSITIVES",
            f"{actual_correct:,}",
            "Matched takeover labels",
            icon_name="circle-check"
        )

    with c:
        metric_card(
            "FALSE POSITIVES",
            f"{false_alerts:,}",
            "Not takeover-labelled",
            icon_name="triangle-alert"
        )

    section_title("Suspicious login records")

    if not alerts.empty:

        display_columns = [
            "Login Timestamp",
            "Country",
            "Device Type",
            "Browser Name and Version",
            "OS Name and Version",
            "Risk Score",
            "Detection Status"
        ]

        display_alerts = alerts[
            [column for column in display_columns if column in alerts.columns]
        ].copy()

        display_alerts["Risk Score"] = (
            display_alerts["Risk Score"] * 100
        ).round(2)

        display_alerts = display_alerts.sort_values(
            "Risk Score",
            ascending=False
        )

        st.dataframe(
            display_alerts,
            width="stretch",
            hide_index=True
        )

        csv = display_alerts.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download suspicious login records",
            data=csv,
            file_name="suspicious_login_records.csv",
            mime="text/csv"
        )

        fig = px.histogram(
            alerts,
            x="Risk Score",
            nbins=15,
            title="Risk score distribution among flagged records",
            color_discrete_sequence=["#F5A623"]
        )

        show_chart(fig)

    else:

        st.success(
            "No records were flagged at the selected threshold."
        )

    st.info(
        "These are model predictions on the held-out test sample, "
        "not live campus network alerts. A flagged record is a model "
        "prediction, not confirmed malicious activity."
    )

    # =====================================================
    # NEW: INDEPENDENT SEQUENCE INDICATORS IN THREAT PAGE
    # =====================================================

    st.markdown("---")

    section_title("Independent login sequence indicators")

    st.caption(
        "These indicators come from the separate sequence-analysis process. "
        "They are not additional Random Forest alerts."
    )

    total_sequences = len(sequence_df)

    unique_sequence_users = (
        sequence_df["User ID"].nunique()
        if "User ID" in sequence_df.columns
        else 0
    )

    repeated_failure_events = (
        int(
            (sequence_df["Recent Failed Attempts"] >= 3).sum()
        )
        if "Recent Failed Attempts" in sequence_df.columns
        else 0
    )

    new_ip_events = (
        int(
            sequence_df[
                "New IP Compared to Previous Success"
            ].sum()
        )
        if "New IP Compared to Previous Success" in sequence_df.columns
        else 0
    )

    new_browser_events = (
        int(
            sequence_df[
                "New Browser Compared to Previous Success"
            ].sum()
        )
        if "New Browser Compared to Previous Success" in sequence_df.columns
        else 0
    )

    new_os_events = (
        int(
            sequence_df[
                "New OS Compared to Previous Success"
            ].sum()
        )
        if "New OS Compared to Previous Success" in sequence_df.columns
        else 0
    )

    q1, q2, q3 = st.columns(3)

    with q1:
        metric_card(
            "TOTAL SEQUENCES",
            f"{total_sequences:,}",
            "Failure-to-success events",
            icon_name="git-merge"
        )

    with q2:
        metric_card(
            "UNIQUE USERS",
            f"{unique_sequence_users:,}",
            "Users in sequence records",
            icon_name="users"
        )

    with q3:
        metric_card(
            "3+ FAILURE EVENTS",
            f"{repeated_failure_events:,}",
            "Repeated failure indicator",
            icon_name="triangle-alert"
        )

    q4, q5, q6 = st.columns(3)

    with q4:
        metric_card(
            "NEW IP EVENTS",
            f"{new_ip_events:,}",
            "IP change indicator",
            icon_name="globe"
        )

    with q5:
        metric_card(
            "NEW BROWSER EVENTS",
            f"{new_browser_events:,}",
            "Browser change indicator",
            icon_name="monitor"
        )

    with q6:
        metric_card(
            "NEW OS EVENTS",
            f"{new_os_events:,}",
            "Operating system change indicator",
            icon_name="laptop"
        )

    sequence_takeover_labels = (
        int(sequence_df["Is Account Takeover"].sum())
        if "Is Account Takeover" in sequence_df.columns
        else 0
    )

    st.warning(
        f"The sequence analysis contains {total_sequences:,} events, "
        f"of which {sequence_takeover_labels:,} have an account takeover label. "
        "These events should be treated as behavioural indicators, not confirmed attacks."
    )

    
    section_title("Recommended security response")

    response_data = pd.DataFrame({
        "Priority": [
            "HIGH",
            "HIGH",
            "MEDIUM",
            "MEDIUM",
            "MEDIUM"
        ],
        "Detection indicator": [
            "Repeated failures followed by successful login",
            "Random Forest risk score >= 0.80",
            "New IP address",
            "New browser or operating system",
            "Unusual login time"
        ],
        "What to investigate": [
            "Check the number and timing of failed attempts before success.",
            "Review the flagged login and the user's recent authentication history.",
            "Check whether the IP address is expected for the account.",
            "Verify whether the user recently changed their device or browser.",
            "Compare the login time with the user's normal activity."
        ],
        "Recommended security action": [
            "Verify the user's identity. If compromise is suspected, reset credentials and review active sessions.",
            "Send the record for manual security review and request additional authentication where appropriate.",
            "Ask the user to confirm the login. Monitor if the IP change is unexpected.",
            "Request additional verification if the change occurs alongside other suspicious indicators.",
            "Monitor the account and investigate if unusual timing occurs with other risk signals."
        ],
        "Escalation": [
            "Escalate if repeated failures and other suspicious signals are present.",
            "Escalate if the user cannot verify the login or other evidence supports compromise.",
            "Escalate if the IP is linked to other suspicious login activity.",
            "Escalate if multiple device changes occur with unusual authentication behaviour.",
            "Escalate if unusual timing is combined with repeated failures or unfamiliar devices."
        ]
    })

    st.dataframe(
        response_data,
        width="stretch",
        hide_index=True,
        height=310
    )

    st.info(
        "Security response guidance: These are investigation recommendations, "
        "not automatic enforcement actions. A model prediction or a single "
        "behavioural change does not confirm an account compromise. "
        "Verify the user's identity and consider multiple indicators before "
        "locking an account or resetting credentials."
    )

    st.caption(
        "Priority levels are suggested operational priorities for this academic "
        "project. They are not confirmed incident severity classifications."
    )



# =========================================================
# PAGE 4 - MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    page_heading(
        "Model performance",
        "Compare Random Forest machine learning with rule-based login abuse detection."
    )

    st.caption(
        "Both methods are evaluated on the same held-out test dataset."
    )

    # -----------------------------------------------------
    # RANDOM FOREST METRICS
    # -----------------------------------------------------

    y_true = y_test
    y_prediction = y_pred

    accuracy = accuracy_score(y_true, y_prediction)
    precision = precision_score(y_true, y_prediction, zero_division=0)
    recall = recall_score(y_true, y_prediction, zero_division=0)
    f1 = f1_score(y_true, y_prediction, zero_division=0)

    pr_auc = average_precision_score(y_true, y_prob)

    roc_auc = (
        roc_auc_score(y_true, y_prob)
        if y_true.nunique() == 2
        else float("nan")
    )

    section_title("Random Forest performance")

    m1, m2, m3 = st.columns(3)

    with m1:
        metric_card(
            "ACCURACY",
            f"{accuracy * 100:.2f}%",
            "Overall correct predictions",
            icon_name="target"
        )

    with m2:
        metric_card(
            "PRECISION",
            f"{precision * 100:.2f}%",
            "Correct among flagged records",
            icon_name="crosshair"
        )

    with m3:
        metric_card(
            "RECALL",
            f"{recall * 100:.2f}%",
            "Actual positive records detected",
            icon_name="search"
        )

    m4, m5, m6 = st.columns(3)

    with m4:
        metric_card(
            "F1 SCORE",
            f"{f1:.4f}",
            "Balance of precision and recall",
            icon_name="scale"
        )

    with m5:
        metric_card(
            "PR-AUC",
            f"{pr_auc:.4f}",
            "Precision-recall performance",
            icon_name="chart-line"
        )

    with m6:
        metric_card(
            "ROC-AUC",
            f"{roc_auc:.4f}",
            "Ranking discrimination",
            icon_name="chart-spline"
        )

    # -----------------------------------------------------
    # RANDOM FOREST CONFUSION MATRIX
    # -----------------------------------------------------

    section_title("Random Forest confusion matrix")

    rf_cm = confusion_matrix(
        y_true,
        y_prediction,
        labels=[0, 1]
    )

    rf_cm_fig = go.Figure(
        data=go.Heatmap(
            z=rf_cm,
            x=["Predicted Normal", "Predicted Attack"],
            y=["Actual Normal", "Actual Attack"],
            text=rf_cm,
            texttemplate="%{text}",
            colorscale=[
                [0, "#E8EFF5"],
                [0.5, "#8CB4FF"],
                [1, "#1764F5"]
            ],
            showscale=False
        )
    )

    rf_cm_fig.update_layout(
        height=340,
        template="plotly_white",
        margin=dict(l=15, r=15, t=30, b=15),
        yaxis=dict(autorange="reversed")
    )

    st.plotly_chart(
        rf_cm_fig,
        width="stretch"
    )

    # -----------------------------------------------------
    # RULE-BASED DETECTION
    # -----------------------------------------------------

    st.markdown("---")

    section_title("Rule-based detection performance")

    try:

        rule_df = pd.read_csv(
            BASE_DIR / "results" / "rule_based_test_predictions.csv"
        )

        required_columns = [
            "Is Account Takeover",
            "Rule Based Suspicious"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in rule_df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        rule_y_true = to_bool(
            rule_df["Is Account Takeover"]
        ).astype(int)

        rule_y_pred = to_bool(
            rule_df["Rule Based Suspicious"]
        ).astype(int)

        if len(rule_y_true) != len(y_true):
            raise ValueError(
                "Rule-based and Random Forest test datasets have different row counts."
            )

        if not np.array_equal(
            rule_y_true.to_numpy(),
            y_true.to_numpy()
        ):
            raise ValueError(
                "Actual labels do not match between the two test datasets."
            )

        rule_accuracy = accuracy_score(
            rule_y_true,
            rule_y_pred
        )

        rule_precision = precision_score(
            rule_y_true,
            rule_y_pred,
            zero_division=0
        )

        rule_recall = recall_score(
            rule_y_true,
            rule_y_pred,
            zero_division=0
        )

        rule_f1 = f1_score(
            rule_y_true,
            rule_y_pred,
            zero_division=0
        )

        r1, r2, r3, r4 = st.columns(4)

        with r1:
            metric_card(
                "RULE ACCURACY",
                f"{rule_accuracy * 100:.2f}%",
                "Overall correct predictions",
                icon_name="target"
            )

        with r2:
            metric_card(
                "RULE PRECISION",
                f"{rule_precision * 100:.2f}%",
                "Correct among flagged records",
                icon_name="crosshair"
            )

        with r3:
            metric_card(
                "RULE RECALL",
                f"{rule_recall * 100:.2f}%",
                "Actual positive records detected",
                icon_name="search"
            )

        with r4:
            metric_card(
                "RULE F1 SCORE",
                f"{rule_f1:.4f}",
                "Balance of precision and recall",
                icon_name="scale"
            )

        # -------------------------------------------------
        # COMPARISON TABLE
        # -------------------------------------------------

        st.markdown("---")

        section_title("Random Forest vs Rule-Based comparison")

        comparison_df = pd.DataFrame({
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ],
            "Random Forest": [
                accuracy,
                precision,
                recall,
                f1
            ],
            "Rule-Based Detection": [
                rule_accuracy,
                rule_precision,
                rule_recall,
                rule_f1
            ]
        })

        comparison_display = comparison_df.copy()

        for col in [
            "Random Forest",
            "Rule-Based Detection"
        ]:
            comparison_display[col] = (
                comparison_display[col] * 100
            ).round(2).astype(str) + "%"

        st.dataframe(
            comparison_display,
            width="stretch",
            hide_index=True
        )

        # -------------------------------------------------
        # COMPARISON CHART
        # -------------------------------------------------

        section_title("Performance metric comparison")

        comparison_long = comparison_df.melt(
            id_vars="Metric",
            var_name="Detection Method",
            value_name="Score"
        )

        fig = px.bar(
            comparison_long,
            x="Metric",
            y="Score",
            color="Detection Method",
            barmode="group",
            text=comparison_long["Score"].apply(
                lambda value: f"{value * 100:.1f}%"
            ),
            color_discrete_map={
                "Random Forest": "#1764F5",
                "Rule-Based Detection": "#F5A623"
            }
        )

        fig.update_traces(
            textposition="outside"
        )

        fig.update_layout(
            title="Random Forest vs Rule-Based Detection",
            yaxis_title="Score",
            xaxis_title="Evaluation metric",
            yaxis=dict(
                tickformat=".0%",
                range=[0, 1.15]
            )
        )

        show_chart(fig, 400)

        # -------------------------------------------------
        # CONFUSION MATRIX COMPARISON
        # -------------------------------------------------

        section_title("Confusion matrix comparison")

        rule_cm = confusion_matrix(
            rule_y_true,
            rule_y_pred,
            labels=[0, 1]
        )

        cm_left, cm_right = st.columns(2)

        with cm_left:

            st.markdown("**Random Forest**")

            fig = go.Figure(
                data=go.Heatmap(
                    z=rf_cm,
                    x=["Normal", "Attack"],
                    y=["Normal", "Attack"],
                    text=rf_cm,
                    texttemplate="%{text}",
                    colorscale="Blues",
                    showscale=False
                )
            )

            fig.update_layout(
                height=320,
                template="plotly_white",
                margin=dict(l=10, r=10, t=25, b=10),
                yaxis=dict(autorange="reversed")
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        with cm_right:

            st.markdown("**Rule-Based Detection**")

            fig = go.Figure(
                data=go.Heatmap(
                    z=rule_cm,
                    x=["Normal", "Attack"],
                    y=["Normal", "Attack"],
                    text=rule_cm,
                    texttemplate="%{text}",
                    colorscale="Oranges",
                    showscale=False
                )
            )

            fig.update_layout(
                height=320,
                template="plotly_white",
                margin=dict(l=10, r=10, t=25, b=10),
                yaxis=dict(autorange="reversed")
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        # -------------------------------------------------
        # PERFORMANCE INTERPRETATION
        # -------------------------------------------------

        st.markdown("---")

        section_title("What do these results tell us?")

        if f1 > rule_f1:

            st.success(
                "Random Forest achieved a higher F1 score than "
                "Rule-Based Detection on this test dataset."
            )

        elif f1 < rule_f1:

            st.info(
                "Rule-Based Detection achieved a higher F1 score "
                "than Random Forest on this test dataset."
            )

        else:

            st.info(
                "Both methods achieved the same F1 score."
            )

        st.markdown(f"""
        **Random Forest**
        - Precision: {precision * 100:.2f}%
        - Recall: {recall * 100:.2f}%
        - F1 Score: {f1:.4f}

        **Rule-Based Detection**
        - Precision: {rule_precision * 100:.2f}%
        - Recall: {rule_recall * 100:.2f}%
        - F1 Score: {rule_f1:.4f}

        The comparison helps evaluate how a machine learning approach
        performs against simple predefined security rules.

        A high accuracy score alone does not guarantee effective
        threat detection, especially when takeover events are rare.
        """)

        st.caption(
            "Both approaches are evaluated against the same actual "
            "test labels. Rule-based detection uses predefined behavioural "
            "conditions; Random Forest uses learned patterns."
        )

    except Exception as e:

        st.error(
            f"Unable to load or compare rule-based results: {e}"
        )

        st.info(
            "Check that results/rule_based_test_predictions.csv exists "
            "and contains the required prediction and target columns."
        )

    # -----------------------------------------------------
    # RANDOM FOREST METRIC SUMMARY
    # -----------------------------------------------------

    st.markdown("---")

    section_title("Random Forest metric summary")

    report_df = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "PR-AUC",
            "ROC-AUC"
        ],
        "Score": [
            accuracy,
            precision,
            recall,
            f1,
            pr_auc,
            roc_auc
        ]
    })

    st.dataframe(
        report_df,
        width="stretch",
        hide_index=True
    )

    st.caption(
        f"Random Forest decision threshold: {THRESHOLD:.2f}. "
        "Accuracy should be interpreted carefully because the dataset "
        "has a highly imbalanced target."
    )



# =========================================================
# PAGE 5 - FEATURE IMPORTANCE
# =========================================================

elif page == "Feature Importance":

    page_heading(
        "Feature importance",
        "Understand which login attributes contribute most to Random Forest predictions."
    )

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    top15 = importance_df.head(15).sort_values(
        "Importance",
        ascending=True
    )

    top_feature = importance_df.iloc[0]

    c1, c2 = st.columns(2)

    with c1:

        metric_card(
            "MOST IMPORTANT FEATURE",
            str(top_feature["Feature"]),
            "Highest Random Forest importance",
            icon_name="star"
        )

    with c2:

        metric_card(
            "IMPORTANCE SCORE",
            f"{top_feature['Importance'] * 100:.2f}%",
            "Relative importance",
            icon_name="percent"
        )

    fig = px.bar(
        top15,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 15 influential features",
        color="Importance",
        color_continuous_scale=[
            "#EAF1FF",
            "#1764F5"
        ]
    )

    fig.update_xaxes(
        tickformat=".0%",
        title="Importance"
    )

    fig.update_layout(
        coloraxis_showscale=False
    )

    show_chart(fig, 550)

    section_title("Complete feature ranking")

    importance_display = importance_df.copy()

    importance_display["Importance (%)"] = (
        importance_display["Importance"] * 100
    ).round(3)

    importance_display = importance_display.drop(
        columns=["Importance"]
    )

    st.dataframe(
        importance_display,
        width="stretch",
        hide_index=True
    )

    csv = importance_display.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download feature ranking",
        data=csv,
        file_name="feature_importance_ranking.csv",
        mime="text/csv"
    )


# =========================================================
# MAIN PAGE FOOTER
# =========================================================

st.markdown("---")

st.html(
    '<div style="text-align:center;padding:12px 0;font-size:11px;color:#89939C;">'
    'Academic Cybersecurity Analytics Project</div>'
)