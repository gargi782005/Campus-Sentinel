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

THRESHOLD = 0.80

# Icons come from the Lucide library (https://lucide.dev), loaded from jsDelivr.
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

/* GENERAL */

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


/* =========================================================
   SIDEBAR
========================================================= */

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


/* Hide the sidebar collapse arrows on desktop (kept on phones) */

@media(min-width: 769px) {
    [data-testid="stSidebarCollapseButton"] {
        display: none !important;
    }
}


/* =========================================================
   CUSTOM SIDEBAR NAVIGATION
========================================================= */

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

/* Inactive navigation */

[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
    background: #FFFFFF !important;
    color: #626B76 !important;
    border: 1px solid transparent !important;
    box-shadow: none !important;
}

/* Hover */

[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
    background: #EEF3FF !important;
    color: #1764F5 !important;
    border-color: #EEF3FF !important;
}

/* Active navigation */

[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    background: #1764F5 !important;
    color: #FFFFFF !important;
    border: 1px solid #1764F5 !important;
    font-weight: 700 !important;
    box-shadow: 0 3px 8px rgba(23,100,245,0.15) !important;
}

/* Navigation text */

[data-testid="stSidebar"] [data-testid="stButton"] button p {
    font-size: 13px;
    margin: 0;
}


/* =========================================================
   SIDEBAR FILTERS
========================================================= */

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


/* =========================================================
   MAIN PAGE HEADINGS
========================================================= */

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


/* =========================================================
   METRIC CARDS
========================================================= */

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


/* =========================================================
   STATUS
========================================================= */

.status-pill {
    display: inline-block;
    background: #EAF1FF;
    color: #1764F5;
    padding: 6px 11px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 700;
}


/* =========================================================
   CHARTS
========================================================= */

[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #ECEEF1;
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 2px 8px rgba(0,0,0,.02);
}


/* =========================================================
   TABLES
========================================================= */

[data-testid="stDataFrame"] {
    border: 1px solid #ECEEF1;
    border-radius: 10px;
    overflow: hidden;
}


/* =========================================================
   MAIN CONTENT BUTTONS
========================================================= */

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


.icon {
    display: inline-block;
    flex-shrink: 0;
    background-color: currentColor;
    mask: var(--icon) center / contain no-repeat;
    -webkit-mask: var(--icon) center / contain no-repeat;
}

/* GENERAL */

hr {
    border-color: #E9EBEF;
}

@media(max-width: 900px) {
    .block-container {
        padding: 1rem;
    }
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
    """Convert True/False, 1/0 or yes/no values to booleans. Blanks become False."""

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0", "yes"])
    )


def icon(name, size=16):

    return (
        f'<span class="icon" style="--icon:url({ICON_URL.format(name)});'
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

    st.plotly_chart(chart_layout(fig, height), width="stretch")


def chart_layout(fig, height=330):

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=15, r=15, t=45, b=15),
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
# APPLICATION DATA
# =========================================================

try:

    df = load_data()
    test_df = load_test_data()
    importance_df = load_importance()
    model = load_model()

except Exception as e:

    st.error(f"Unable to load project files: {e}")

    st.info(
        "Check dataset/processed, models and results folders."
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
        X = data.drop(columns=["Is Account Takeover"], errors="ignore")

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

    # -----------------------------------------------------
    # MAIN MENU
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # DATA FILTERS
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # MODEL STATUS
    # -----------------------------------------------------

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

        # Shown as a percentage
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


# =========================================================
# PAGE 4 - MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    page_heading(
        "Model performance",
        "Evaluation of the selected Random Forest classifier on the test dataset."
    )

    st.caption("Sidebar filters do not apply here: this page always uses the full test set.")

    y_true = y_test
    y_prediction = y_pred

    accuracy = accuracy_score(
        y_true,
        y_prediction
    )

    precision = precision_score(
        y_true,
        y_prediction,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_prediction,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_prediction,
        zero_division=0
    )

    pr_auc = average_precision_score(
        y_true,
        y_prob
    )

    # ROC-AUC is undefined when the test set contains only one class
    roc_auc = (
        roc_auc_score(y_true, y_prob)
        if y_true.nunique() == 2
        else float("nan")
    )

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

    section_title("Confusion matrix")

    cm = confusion_matrix(
        y_true,
        y_prediction,
        labels=[0, 1]
    )

    cm_fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Predicted Normal", "Predicted Attack"],
            y=["Actual Normal", "Actual Attack"],
            text=cm,
            texttemplate="%{text}",
            colorscale=[
                [0, "#E8EFF5"],
                [0.5, "#8CB4FF"],
                [1, "#1764F5"]
            ],
            showscale=False
        )
    )

    cm_fig.update_layout(
        height=340,
        template="plotly_white",
        margin=dict(l=15, r=15, t=30, b=15),
        yaxis=dict(autorange="reversed")
    )

    st.plotly_chart(
        cm_fig,
        width="stretch"
    )

    section_title("Metric summary")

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
        f"Decision threshold: {THRESHOLD:.2f}. Accuracy should be interpreted "
        "carefully because the dataset has a highly imbalanced target."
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