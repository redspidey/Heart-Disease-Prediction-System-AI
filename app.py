import base64
import html
import io
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

try:
    from streamlit_option_menu import option_menu
except Exception:
    option_menu = None


st.set_page_config(
    page_title="Heart Disease Prediction System",
    page_icon="HD",
    layout="wide",
    initial_sidebar_state="expanded",
)


APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "heart.csv"
MODEL_PATH = APP_DIR / "optimized_decision_tree_model.pkl"
NOTEBOOK_PATH = APP_DIR / "decision_tree_project.ipynb"
TARGET_COLUMN = "target"

FEATURE_ORDER = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

FEATURES = {
    "age": {
        "label": "Age",
        "help": "Patient age in years.",
        "kind": "number",
        "min": 18,
        "max": 100,
        "step": 1,
        "default": 55,
        "unit": "years",
    },
    "sex": {
        "label": "Biological Sex",
        "help": "Encoded as used by the trained model.",
        "kind": "select",
        "default": 1,
        "options": {0: "Female", 1: "Male"},
    },
    "cp": {
        "label": "Chest Pain Type",
        "help": "Clinical chest pain category.",
        "kind": "select",
        "default": 0,
        "options": {
            0: "Typical angina",
            1: "Atypical angina",
            2: "Non-anginal pain",
            3: "Asymptomatic",
        },
    },
    "trestbps": {
        "label": "Resting Blood Pressure",
        "help": "Resting blood pressure on admission.",
        "kind": "number",
        "min": 80,
        "max": 220,
        "step": 1,
        "default": 130,
        "unit": "mm Hg",
    },
    "chol": {
        "label": "Serum Cholesterol",
        "help": "Serum cholesterol measurement.",
        "kind": "number",
        "min": 100,
        "max": 650,
        "step": 1,
        "default": 240,
        "unit": "mg/dl",
    },
    "fbs": {
        "label": "Fasting Blood Sugar",
        "help": "Whether fasting blood sugar is greater than 120 mg/dl.",
        "kind": "select",
        "default": 0,
        "options": {0: "120 mg/dl or lower", 1: "Greater than 120 mg/dl"},
    },
    "restecg": {
        "label": "Resting ECG",
        "help": "Resting electrocardiographic result.",
        "kind": "select",
        "default": 1,
        "options": {
            0: "Normal",
            1: "ST-T wave abnormality",
            2: "Left ventricular hypertrophy",
        },
    },
    "thalach": {
        "label": "Maximum Heart Rate",
        "help": "Maximum heart rate achieved.",
        "kind": "number",
        "min": 60,
        "max": 230,
        "step": 1,
        "default": 150,
        "unit": "bpm",
    },
    "exang": {
        "label": "Exercise Induced Angina",
        "help": "Whether angina is induced by exercise.",
        "kind": "select",
        "default": 0,
        "options": {0: "No", 1: "Yes"},
    },
    "oldpeak": {
        "label": "ST Depression",
        "help": "ST depression induced by exercise relative to rest.",
        "kind": "number",
        "min": 0.0,
        "max": 7.0,
        "step": 0.1,
        "default": 1.0,
        "unit": "oldpeak",
    },
    "slope": {
        "label": "ST Slope",
        "help": "Slope of the peak exercise ST segment.",
        "kind": "select",
        "default": 1,
        "options": {0: "Upsloping", 1: "Flat", 2: "Downsloping"},
    },
    "ca": {
        "label": "Major Vessels",
        "help": "Number of major vessels colored by fluoroscopy.",
        "kind": "select",
        "default": 0,
        "options": {0: "0 vessels", 1: "1 vessel", 2: "2 vessels", 3: "3 vessels", 4: "4 vessels"},
    },
    "thal": {
        "label": "Thalassemia Status",
        "help": "Thalassemia category encoded by the dataset.",
        "kind": "select",
        "default": 2,
        "options": {0: "Unknown", 1: "Fixed defect", 2: "Normal", 3: "Reversible defect"},
    },
}


LABELS = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest Pain",
    "trestbps": "Resting BP",
    "chol": "Cholesterol",
    "fbs": "Fasting Blood Sugar",
    "restecg": "Resting ECG",
    "thalach": "Max Heart Rate",
    "exang": "Exercise Angina",
    "oldpeak": "ST Depression",
    "slope": "ST Slope",
    "ca": "Major Vessels",
    "thal": "Thalassemia",
    "target": "Heart Disease Risk",
}


THEMES = {
    "light": {
        "bg": "#f5f8fb",
        "surface": "rgba(255, 255, 255, 0.86)",
        "surface_strong": "#ffffff",
        "text": "#102033",
        "muted": "#5c6b7a",
        "line": "rgba(24, 48, 77, 0.12)",
        "primary": "#0e8f9e",
        "primary_dark": "#096775",
        "accent": "#d2415f",
        "success": "#14855f",
        "warning": "#b97300",
        "danger": "#bc2f45",
        "hero_a": "#083344",
        "hero_b": "#0e7490",
        "shadow": "0 18px 45px rgba(24, 48, 77, 0.10)",
    },
    "dark": {
        "bg": "#020407",
        "surface": "rgba(10, 14, 20, 0.88)",
        "surface_strong": "#05080d",
        "text": "#f5fbff",
        "muted": "#9aa8b5",
        "line": "rgba(255, 255, 255, 0.12)",
        "primary": "#18d3e6",
        "primary_dark": "#087d90",
        "accent": "#ff4f70",
        "success": "#22c77b",
        "warning": "#ffc247",
        "danger": "#ff4d61",
        "hero_a": "#000000",
        "hero_b": "#0a121c",
        "shadow": "0 18px 50px rgba(0, 0, 0, 0.62)",
    },
}


def css_color(color: str) -> str:
    return html.escape(color, quote=True)


def apply_theme(theme_name: str) -> None:
    theme = THEMES[theme_name]
    st.markdown(
        f"""
        <style>
            :root {{
                --app-bg: {css_color(theme["bg"])};
                --surface: {css_color(theme["surface"])};
                --surface-strong: {css_color(theme["surface_strong"])};
                --text: {css_color(theme["text"])};
                --muted: {css_color(theme["muted"])};
                --line: {css_color(theme["line"])};
                --primary: {css_color(theme["primary"])};
                --primary-dark: {css_color(theme["primary_dark"])};
                --accent: {css_color(theme["accent"])};
                --success: {css_color(theme["success"])};
                --warning: {css_color(theme["warning"])};
                --danger: {css_color(theme["danger"])};
                --hero-a: {css_color(theme["hero_a"])};
                --hero-b: {css_color(theme["hero_b"])};
                --shadow: {css_color(theme["shadow"])};
            }}

            [data-testid="stAppViewContainer"] {{
                background:
                    radial-gradient(circle at 16% 0%, rgba(14, 143, 158, 0.18), transparent 28rem),
                    linear-gradient(180deg, var(--app-bg) 0%, var(--app-bg) 100%);
                color: var(--text);
            }}

            [data-testid="stSidebar"] {{
                background: linear-gradient(180deg, var(--surface-strong), var(--surface));
                border-right: 1px solid var(--line);
            }}

            [data-testid="stHeader"] {{
                background: rgba(0, 0, 0, 0);
            }}

            .block-container {{
                padding-top: 1.25rem;
                padding-bottom: 3rem;
                max-width: 1440px;
            }}

            h1, h2, h3, h4, h5, h6, p, span, label {{
                color: var(--text);
            }}

            div[data-testid="stMetric"] {{
                background: var(--surface);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 1rem;
                box-shadow: var(--shadow);
                backdrop-filter: blur(18px);
            }}

            .hero {{
                border: 1px solid rgba(255, 255, 255, 0.16);
                border-radius: 8px;
                padding: 2.25rem;
                background:
                    linear-gradient(120deg, var(--hero-a), var(--hero-b)),
                    repeating-linear-gradient(135deg, rgba(255,255,255,0.05) 0 1px, transparent 1px 14px);
                box-shadow: var(--shadow);
                position: relative;
                overflow: hidden;
            }}

            .hero h1 {{
                color: #ffffff;
                font-size: 3rem;
                line-height: 1.05;
                margin: 0 0 0.8rem 0;
                letter-spacing: 0;
            }}

            .hero p {{
                color: rgba(255, 255, 255, 0.86);
                font-size: 1.03rem;
                max-width: 760px;
                margin-bottom: 1.25rem;
            }}

            .hero-strip {{
                display: flex;
                flex-wrap: wrap;
                gap: 0.7rem;
                margin-top: 1.4rem;
            }}

            .hero-pill {{
                color: #ffffff;
                border: 1px solid rgba(255, 255, 255, 0.28);
                background: rgba(255, 255, 255, 0.12);
                border-radius: 999px;
                padding: 0.45rem 0.7rem;
                font-size: 0.86rem;
            }}

            .glass-card {{
                background: var(--surface);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 1.1rem;
                box-shadow: var(--shadow);
                backdrop-filter: blur(18px);
                transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
                height: 100%;
            }}

            .glass-card:hover {{
                transform: translateY(-2px);
                border-color: rgba(14, 143, 158, 0.36);
            }}

            .card-title {{
                font-size: 0.83rem;
                color: var(--muted);
                text-transform: uppercase;
                letter-spacing: 0.04em;
                margin-bottom: 0.35rem;
            }}

            .card-value {{
                font-size: 1.75rem;
                font-weight: 750;
                color: var(--text);
                margin-bottom: 0.25rem;
            }}

            .card-note {{
                color: var(--muted);
                font-size: 0.92rem;
            }}

            .section-title {{
                margin-top: 1.25rem;
                margin-bottom: 0.75rem;
                font-size: 1.3rem;
                font-weight: 760;
                color: var(--text);
            }}

            .status-dot {{
                display: inline-block;
                width: 0.68rem;
                height: 0.68rem;
                border-radius: 999px;
                margin-right: 0.45rem;
                vertical-align: middle;
            }}

            .status-low {{ background: var(--success); }}
            .status-medium {{ background: var(--warning); }}
            .status-high {{ background: var(--danger); }}

            .report-box {{
                background: var(--surface);
                border-left: 4px solid var(--primary);
                border-radius: 8px;
                padding: 1rem 1.1rem;
                box-shadow: var(--shadow);
            }}

            .stButton > button, .stDownloadButton > button {{
                border-radius: 8px;
                border: 1px solid rgba(14, 143, 158, 0.40);
                background: linear-gradient(135deg, var(--primary), var(--primary-dark));
                color: white;
                font-weight: 700;
                min-height: 2.8rem;
                box-shadow: 0 12px 24px rgba(14, 143, 158, 0.20);
                transition: transform 160ms ease, box-shadow 160ms ease, filter 160ms ease;
            }}

            .stButton > button:hover, .stDownloadButton > button:hover {{
                transform: translateY(-1px);
                filter: brightness(1.04);
                box-shadow: 0 14px 28px rgba(14, 143, 158, 0.28);
                color: white;
                border-color: rgba(14, 143, 158, 0.65);
            }}

            div[data-testid="stDataFrame"] {{
                border-radius: 8px;
                border: 1px solid var(--line);
                overflow: hidden;
            }}

            .small-muted {{
                color: var(--muted);
                font-size: 0.9rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def plotly_template(theme_name: str) -> str:
    return "plotly_dark" if theme_name == "dark" else "plotly_white"


def get_palette(theme_name: str) -> list[str]:
    if theme_name == "dark":
        return ["#25bfd0", "#ff6f8a", "#30c991", "#ffc857", "#8da2fb", "#c084fc"]
    return ["#0e8f9e", "#d2415f", "#14855f", "#b97300", "#4f6bdc", "#8b5cf6"]


def safe_label(column: str) -> str:
    return LABELS.get(column, column.replace("_", " ").title())


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH.name}")
    data = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    missing_columns = [col for col in FEATURE_ORDER + [TARGET_COLUMN] if col not in data.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")
    return data


@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH.name}")
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


def get_model_features(model) -> list[str]:
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is not None:
        return list(feature_names)
    return FEATURE_ORDER


def prepare_features(values: dict, model) -> pd.DataFrame:
    feature_names = get_model_features(model)
    row = pd.DataFrame([{feature: values.get(feature, 0) for feature in feature_names}])
    return row[feature_names]


def class_probability(model, row: pd.DataFrame) -> tuple[np.ndarray | None, float, float]:
    if not hasattr(model, "predict_proba"):
        return None, 0.0, 0.0
    probabilities = model.predict_proba(row)[0]
    classes = list(getattr(model, "classes_", [0, 1]))
    risk_index = classes.index(1) if 1 in classes else int(np.argmax(probabilities))
    safe_index = classes.index(0) if 0 in classes else 0
    return probabilities, float(probabilities[risk_index]), float(probabilities[safe_index])


def risk_tier(risk_probability: float, prediction: int) -> dict:
    if risk_probability >= 0.85:
        return {
            "name": "Critical Risk",
            "class": "status-high",
            "tone": "danger",
            "recommendation": "Schedule an urgent cardiology review and validate the inputs with clinical records.",
        }
    if risk_probability >= 0.65 or prediction == 1:
        return {
            "name": "High Risk",
            "class": "status-high",
            "tone": "danger",
            "recommendation": "Recommend clinician review, blood pressure and lipid follow-up, and risk-factor management.",
        }
    if risk_probability >= 0.35:
        return {
            "name": "Moderate Risk",
            "class": "status-medium",
            "tone": "warning",
            "recommendation": "Recommend routine clinical follow-up and lifestyle risk review.",
        }
    return {
        "name": "Low Risk",
        "class": "status-low",
        "tone": "success",
        "recommendation": "Continue preventive monitoring and maintain healthy activity, nutrition, and screening habits.",
    }


def init_session_state() -> None:
    if "theme" not in st.session_state:
        st.session_state.theme = "dark"
    if "black_theme_migrated" not in st.session_state:
        st.session_state.theme = "dark"
        st.session_state.black_theme_migrated = True
    if "last_prediction" not in st.session_state:
        st.session_state.last_prediction = None
    for feature, config in FEATURES.items():
        key = f"input_{feature}"
        if key not in st.session_state:
            st.session_state[key] = config["default"]


def reset_prediction_inputs() -> None:
    for feature, config in FEATURES.items():
        st.session_state[f"input_{feature}"] = config["default"]
    st.session_state.last_prediction = None


def section_title(title: str) -> None:
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)


def render_card(title: str, value: str, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="card-title">{html.escape(title)}</div>
            <div class="card-value">{html.escape(str(value))}</div>
            <div class="card-note">{html.escape(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_feature_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="card-title">{html.escape(title)}</div>
            <div class="card-note">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status(label: str, css_class: str, details: str) -> None:
    st.markdown(
        f"""
        <div class="report-box">
            <strong><span class="status-dot {html.escape(css_class)}"></span>{html.escape(label)}</strong>
            <div class="small-muted" style="margin-top: .35rem;">{html.escape(details)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def create_gauge(value: float, title: str, theme_name: str, suffix: str = "%") -> go.Figure:
    theme = THEMES[theme_name]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(value * 100, 1),
            number={"suffix": suffix, "font": {"size": 30}},
            title={"text": title, "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": theme["primary"]},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 35], "color": "rgba(20, 133, 95, 0.25)"},
                    {"range": [35, 65], "color": "rgba(185, 115, 0, 0.25)"},
                    {"range": [65, 100], "color": "rgba(188, 47, 69, 0.25)"},
                ],
                "threshold": {
                    "line": {"color": theme["accent"], "width": 4},
                    "thickness": 0.78,
                    "value": round(value * 100, 1),
                },
            },
        )
    )
    fig.update_layout(
        template=plotly_template(theme_name),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=270,
        margin=dict(l=10, r=10, t=48, b=6),
        font=dict(color=theme["text"]),
    )
    return fig


def standard_layout(fig: go.Figure, theme_name: str, height: int = 380) -> go.Figure:
    theme = THEMES[theme_name]
    fig.update_layout(
        template=plotly_template(theme_name),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=20, r=20, t=58, b=30),
        font=dict(color=theme["text"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="rgba(128,128,128,0.16)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.16)", zeroline=False)
    return fig


def encode_file_link(path: Path) -> str:
    if not path.exists():
        return "#"
    encoded = base64.b64encode(path.read_bytes()).decode()
    return f"data:application/octet-stream;base64,{encoded}"


def render_sidebar(theme_name: str) -> tuple[str, str]:
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: .55rem 0 1rem 0;">
                <div style="font-weight: 850; font-size: 1.25rem;">HeartCare AI</div>
                <div class="small-muted">Clinical risk intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        dark_theme = st.toggle("Black theme", value=theme_name == "dark")
        selected_theme = "dark" if dark_theme else "light"

        pages = [
            "Home",
            "Prediction",
            "Analytics Dashboard",
            "Data Insights",
            "Model Performance",
            "About Project",
        ]
        icons = ["house", "activity", "bar-chart-line", "database", "speedometer2", "info-circle"]
        if option_menu:
            selected = option_menu(
                menu_title=None,
                options=pages,
                icons=icons,
                default_index=0,
                styles={
                    "container": {
                        "padding": "0",
                        "background-color": "rgba(0,0,0,0)",
                    },
                    "icon": {"color": THEMES[selected_theme]["primary"], "font-size": "17px"},
                    "nav-link": {
                        "font-size": "0.94rem",
                        "text-align": "left",
                        "margin": "0.15rem 0",
                        "border-radius": "8px",
                        "color": THEMES[selected_theme]["text"],
                    },
                    "nav-link-selected": {
                        "background": f"linear-gradient(135deg, {THEMES[selected_theme]['primary']}, {THEMES[selected_theme]['primary_dark']})",
                        "color": "#ffffff",
                    },
                },
            )
        else:
            selected = st.radio("Navigate", pages, label_visibility="collapsed")

        st.markdown("---")
        st.caption("Decision Tree Classifier")
        st.caption("Dataset: heart.csv")
        st.caption("Target: Heart Disease Risk")
    return selected, selected_theme


def page_home(data: pd.DataFrame, model, model_error: str | None, theme_name: str) -> None:
    positive_rate = data[TARGET_COLUMN].mean()
    duplicate_count = int(data.duplicated().sum())
    model_features = len(get_model_features(model)) if model is not None else len(FEATURE_ORDER)

    st.markdown(
        """
        <div class="hero">
            <h1>Heart Disease Prediction System</h1>
            <p>
                A production-ready healthcare analytics platform for patient-level cardiac risk screening,
                cohort intelligence, and transparent decision-tree model monitoring.
            </p>
            <div class="hero-strip">
                <span class="hero-pill">Clinical Risk Prediction</span>
                <span class="hero-pill">Decision Tree ML</span>
                <span class="hero-pill">Interactive Patient Analytics</span>
                <span class="hero-pill">Deployment Ready</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_title("Operating Snapshot")
    metric_cols = st.columns(4)
    with metric_cols[0]:
        render_card("Patient Records", f"{len(data):,}", "Rows available for analytics")
    with metric_cols[1]:
        render_card("Input Features", str(model_features), "Aligned to trained model schema")
    with metric_cols[2]:
        render_card("Observed Risk Rate", f"{positive_rate:.1%}", "Share of records with target = 1")
    with metric_cols[3]:
        render_card("Data Quality", f"{duplicate_count} duplicate", "No missing values in source data")

    if model_error:
        st.warning(f"Model artifact could not be loaded: {model_error}")

    section_title("Platform Capabilities")
    c1, c2, c3 = st.columns(3)
    with c1:
        render_feature_card(
            "Risk Screening",
            "Structured patient inputs are aligned to the trained decision-tree feature order before inference.",
        )
    with c2:
        render_feature_card(
            "Cohort Analytics",
            "Interactive Plotly views summarize distributions, categories, correlations, and target patterns.",
        )
    with c3:
        render_feature_card(
            "Model Governance",
            "Performance metrics, ROC analysis, confusion matrix, and feature importance are generated on demand.",
        )

    section_title("Key Health Metrics")
    age_mean = data["age"].mean()
    chol_mean = data["chol"].mean()
    bp_mean = data["trestbps"].mean()
    hr_mean = data["thalach"].mean()
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        st.plotly_chart(create_gauge(age_mean / 100, "Avg Age", theme_name), use_container_width=True)
    with g2:
        st.plotly_chart(create_gauge(min(chol_mean / 350, 1), "Cholesterol Index", theme_name), use_container_width=True)
    with g3:
        st.plotly_chart(create_gauge(min(bp_mean / 200, 1), "Blood Pressure Index", theme_name), use_container_width=True)
    with g4:
        st.plotly_chart(create_gauge(min(hr_mean / 220, 1), "Heart Rate Index", theme_name), use_container_width=True)

    section_title("Technology Stack")
    tech_cols = st.columns(5)
    technologies = [
        ("Streamlit", "Premium interactive web application"),
        ("Plotly", "Analytics-grade visualizations"),
        ("Pandas", "Dataset profiling and feature handling"),
        ("Scikit-learn", "Decision Tree inference and metrics"),
        ("Pickle", "Reusable trained model artifact"),
    ]
    for col, (name, description) in zip(tech_cols, technologies):
        with col:
            render_feature_card(name, description)


def render_input_widget(feature: str):
    config = FEATURES[feature]
    key = f"input_{feature}"
    label = config["label"]
    help_text = config["help"]

    if config["kind"] == "select":
        raw_options = list(config["options"].keys())
        current_raw = st.session_state.get(key, config["default"])
        index = raw_options.index(current_raw) if current_raw in raw_options else raw_options.index(config["default"])
        selected = st.selectbox(
            label,
            raw_options,
            index=index,
            format_func=lambda value: f"{value} - {config['options'][value]}",
            help=help_text,
            key=key,
        )
        return int(selected)

    value = st.number_input(
        label,
        min_value=config["min"],
        max_value=config["max"],
        value=st.session_state.get(key, config["default"]),
        step=config["step"],
        help=f"{help_text} Unit: {config.get('unit', 'value')}.",
        key=key,
    )
    return value


def build_prediction_report(result: dict, values: dict) -> str:
    input_lines = []
    for feature in FEATURE_ORDER:
        config = FEATURES[feature]
        value = values[feature]
        if config["kind"] == "select":
            label = config["options"].get(int(value), str(value))
            input_lines.append(f"- {config['label']}: {value} ({label})")
        else:
            unit = config.get("unit", "")
            input_lines.append(f"- {config['label']}: {value} {unit}".strip())

    return "\n".join(
        [
            "# Heart Disease Prediction Report",
            "",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Prediction",
            f"- Result: {result['label']}",
            f"- Risk tier: {result['tier']['name']}",
            f"- Heart disease probability: {result['risk_probability']:.2%}",
            f"- Confidence: {result['confidence']:.2%}",
            "",
            "## Recommendation",
            result["tier"]["recommendation"],
            "",
            "## Input Profile",
            *input_lines,
            "",
            "## Disclaimer",
            "This report is generated by a machine learning decision-support tool. It is not a diagnosis and must be reviewed with a qualified healthcare professional.",
        ]
    )


def page_prediction(data: pd.DataFrame, model, model_error: str | None, theme_name: str) -> None:
    st.title("Patient Risk Prediction")
    st.caption("Enter clinical values, run inference, and generate a downloadable prediction report.")

    if model is None:
        st.error(f"Prediction is unavailable because the model could not be loaded. {model_error or ''}")
        return

    top_cols = st.columns([0.75, 0.25])
    with top_cols[0]:
        render_status(
            "Model Ready",
            "status-low",
            f"Loaded {MODEL_PATH.name} with {len(get_model_features(model))} aligned input features.",
        )
    with top_cols[1]:
        st.button("Reset Inputs", on_click=reset_prediction_inputs, use_container_width=True)

    section_title("Patient Input Panel")
    input_values = {}
    groups = [
        ("Demographics and Symptoms", ["age", "sex", "cp", "exang"]),
        ("Vitals and Labs", ["trestbps", "chol", "fbs", "thalach"]),
        ("Cardiac Test Results", ["restecg", "oldpeak", "slope", "ca", "thal"]),
    ]

    for group_title, group_features in groups:
        with st.container(border=True):
            st.subheader(group_title)
            columns = st.columns(3)
            for idx, feature in enumerate(group_features):
                with columns[idx % 3]:
                    input_values[feature] = render_input_widget(feature)

    for feature in FEATURE_ORDER:
        input_values.setdefault(feature, st.session_state.get(f"input_{feature}", FEATURES[feature]["default"]))

    predict_clicked = st.button("Predict Heart Disease Risk", type="primary", use_container_width=True)
    if predict_clicked:
        try:
            row = prepare_features(input_values, model)
            prediction = int(model.predict(row)[0])
            probabilities, risk_probability, safe_probability = class_probability(model, row)
            if probabilities is None:
                risk_probability = float(prediction)
                safe_probability = 1.0 - risk_probability
                confidence = 1.0
            else:
                confidence = float(np.max(probabilities))
            tier = risk_tier(risk_probability, prediction)
            label = "Heart Disease Risk Detected" if prediction == 1 else "No Heart Disease Risk Detected"
            st.session_state.last_prediction = {
                "values": dict(input_values),
                "prediction": prediction,
                "label": label,
                "risk_probability": risk_probability,
                "safe_probability": safe_probability,
                "confidence": confidence,
                "tier": tier,
            }
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    result = st.session_state.last_prediction
    if result:
        section_title("Prediction Result")
        r1, r2, r3 = st.columns([0.36, 0.32, 0.32])
        with r1:
            render_status(result["tier"]["name"], result["tier"]["class"], result["label"])
            st.markdown("")
            st.progress(min(max(result["confidence"], 0), 1), text=f"Confidence Score: {result['confidence']:.1%}")
        with r2:
            st.plotly_chart(create_gauge(result["risk_probability"], "Risk Meter", theme_name), use_container_width=True)
        with r3:
            proba_df = pd.DataFrame(
                {
                    "Class": ["No Risk", "Risk Detected"],
                    "Probability": [result["safe_probability"], result["risk_probability"]],
                }
            )
            fig = px.bar(
                proba_df,
                x="Class",
                y="Probability",
                color="Class",
                color_discrete_sequence=get_palette(theme_name),
                text=proba_df["Probability"].map(lambda value: f"{value:.1%}"),
                title="Probability Distribution",
            )
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            st.plotly_chart(standard_layout(fig, theme_name, height=270), use_container_width=True)

        section_title("Recommendation")
        st.info(result["tier"]["recommendation"])
        st.caption("This tool supports clinical decision-making but does not replace professional medical diagnosis.")

        report_text = build_prediction_report(result, result["values"])
        st.download_button(
            label="Download Prediction Report",
            data=report_text,
            file_name=f"heart_disease_prediction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            mime="text/markdown",
            use_container_width=True,
        )

        with st.expander("Aligned Model Input"):
            st.dataframe(prepare_features(result["values"], model), use_container_width=True)


def page_analytics(data: pd.DataFrame, theme_name: str) -> None:
    st.title("Analytics Dashboard")
    st.caption("Interactive cohort analytics generated from dataset columns.")

    chart_data = data.copy()
    chart_data["Risk Label"] = chart_data[TARGET_COLUMN].map({0: "No Risk", 1: "Risk Detected"})
    numeric_features = [feature for feature in FEATURE_ORDER if pd.api.types.is_numeric_dtype(chart_data[feature])]
    categorical_features = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_card("Risk Cases", f"{int(data[TARGET_COLUMN].sum()):,}", "Records with target = 1")
    with k2:
        render_card("No-Risk Cases", f"{int((data[TARGET_COLUMN] == 0).sum()):,}", "Records with target = 0")
    with k3:
        render_card("Average Cholesterol", f"{data['chol'].mean():.1f}", "mg/dl")
    with k4:
        render_card("Average Max HR", f"{data['thalach'].mean():.1f}", "bpm")

    section_title("Population Overview")
    c1, c2 = st.columns(2)
    with c1:
        target_counts = chart_data["Risk Label"].value_counts().reset_index()
        target_counts.columns = ["Risk Label", "Records"]
        fig = px.pie(
            target_counts,
            names="Risk Label",
            values="Records",
            hole=0.58,
            title="Target Distribution",
            color_discrete_sequence=get_palette(theme_name),
        )
        st.plotly_chart(standard_layout(fig, theme_name), use_container_width=True)
    with c2:
        selected_hist = st.selectbox(
            "Distribution Feature",
            ["age", "chol", "trestbps", "thalach", "oldpeak"],
            format_func=safe_label,
        )
        fig = px.histogram(
            chart_data,
            x=selected_hist,
            color="Risk Label",
            nbins=24,
            marginal="box",
            opacity=0.78,
            barmode="overlay",
            title=f"{safe_label(selected_hist)} Distribution",
            color_discrete_sequence=get_palette(theme_name),
        )
        st.plotly_chart(standard_layout(fig, theme_name), use_container_width=True)

    section_title("Category Analysis")
    c3, c4 = st.columns(2)
    with c3:
        selected_category = st.selectbox("Clinical Category", categorical_features, format_func=safe_label)
        category_df = (
            chart_data.groupby([selected_category, "Risk Label"])
            .size()
            .reset_index(name="Records")
            .sort_values(selected_category)
        )
        category_df[selected_category] = category_df[selected_category].astype(str)
        fig = px.bar(
            category_df,
            x=selected_category,
            y="Records",
            color="Risk Label",
            barmode="group",
            title=f"{safe_label(selected_category)} by Risk Class",
            color_discrete_sequence=get_palette(theme_name),
        )
        fig.update_xaxes(title=safe_label(selected_category))
        st.plotly_chart(standard_layout(fig, theme_name), use_container_width=True)
    with c4:
        category_share = chart_data.groupby(selected_category)[TARGET_COLUMN].mean().reset_index()
        category_share[selected_category] = category_share[selected_category].astype(str)
        fig = px.bar(
            category_share,
            x=selected_category,
            y=TARGET_COLUMN,
            title=f"Risk Rate by {safe_label(selected_category)}",
            color=TARGET_COLUMN,
            color_continuous_scale="Tealrose",
            text=category_share[TARGET_COLUMN].map(lambda value: f"{value:.1%}"),
        )
        fig.update_yaxes(tickformat=".0%", range=[0, 1], title="Risk Rate")
        fig.update_coloraxes(showscale=False)
        fig.update_xaxes(title=safe_label(selected_category))
        st.plotly_chart(standard_layout(fig, theme_name), use_container_width=True)

    section_title("Relationship Explorer")
    c5, c6 = st.columns(2)
    with c5:
        fig = px.scatter(
            chart_data,
            x="age",
            y="thalach",
            color="Risk Label",
            size="chol",
            hover_data=["trestbps", "oldpeak", "cp"],
            title="Age vs Maximum Heart Rate",
            color_discrete_sequence=get_palette(theme_name),
        )
        st.plotly_chart(standard_layout(fig, theme_name), use_container_width=True)
    with c6:
        selected_box = st.selectbox(
            "Distribution Comparison",
            ["chol", "trestbps", "thalach", "oldpeak"],
            format_func=safe_label,
        )
        fig = px.box(
            chart_data,
            x="Risk Label",
            y=selected_box,
            color="Risk Label",
            points="all",
            title=f"{safe_label(selected_box)} by Risk Class",
            color_discrete_sequence=get_palette(theme_name),
        )
        st.plotly_chart(standard_layout(fig, theme_name), use_container_width=True)

    section_title("Correlation Heatmap")
    corr = data[FEATURE_ORDER + [TARGET_COLUMN]].corr(numeric_only=True)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Feature Correlation Matrix",
    )
    fig.update_xaxes(tickangle=35)
    st.plotly_chart(standard_layout(fig, theme_name, height=620), use_container_width=True)

    section_title("Patient Index Trends")
    trend_df = data[["age", "chol", "trestbps", "thalach", TARGET_COLUMN]].reset_index(names="Patient Index")
    trend_choice = st.multiselect(
        "Trend Metrics",
        ["age", "chol", "trestbps", "thalach"],
        default=["age", "chol", "thalach"],
        format_func=safe_label,
    )
    if trend_choice:
        fig = px.line(
            trend_df,
            x="Patient Index",
            y=trend_choice,
            title="Record-Level Clinical Trend View",
            color_discrete_sequence=get_palette(theme_name),
        )
        st.plotly_chart(standard_layout(fig, theme_name), use_container_width=True)


def calculate_outliers(data: pd.DataFrame) -> pd.DataFrame:
    records = []
    for column in FEATURE_ORDER:
        series = data[column]
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((series < lower) | (series > upper)).sum())
        records.append(
            {
                "Feature": safe_label(column),
                "Lower Bound": round(float(lower), 3),
                "Upper Bound": round(float(upper), 3),
                "Outlier Count": count,
                "Outlier Share": count / len(data),
            }
        )
    return pd.DataFrame(records)


def page_data_insights(data: pd.DataFrame, theme_name: str) -> None:
    st.title("Data Insights")
    st.caption("Dataset quality, structure, summary statistics, and outlier profile.")

    missing_total = int(data.isna().sum().sum())
    duplicate_total = int(data.duplicated().sum())
    numeric_count = int(data.select_dtypes(include=np.number).shape[1])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_card("Rows", f"{data.shape[0]:,}", "Dataset observations")
    with c2:
        render_card("Columns", f"{data.shape[1]:,}", "Features plus target")
    with c3:
        render_card("Missing Values", f"{missing_total:,}", "Across all columns")
    with c4:
        render_card("Duplicates", f"{duplicate_total:,}", "Exact duplicate records")

    section_title("Dataset Preview")
    st.dataframe(data.head(25), use_container_width=True)

    section_title("Column Health")
    profile = pd.DataFrame(
        {
            "Column": data.columns,
            "Label": [safe_label(column) for column in data.columns],
            "Data Type": [str(data[column].dtype) for column in data.columns],
            "Missing": [int(data[column].isna().sum()) for column in data.columns],
            "Unique Values": [int(data[column].nunique()) for column in data.columns],
        }
    )
    st.dataframe(profile, use_container_width=True, hide_index=True)

    section_title("Statistical Summary")
    st.dataframe(data.describe().T.round(3), use_container_width=True)

    section_title("Missing Values and Duplicate Records")
    c5, c6 = st.columns(2)
    with c5:
        missing_df = data.isna().sum().reset_index()
        missing_df.columns = ["Column", "Missing Values"]
        fig = px.bar(
            missing_df,
            x="Column",
            y="Missing Values",
            title="Missing Values by Column",
            color="Missing Values",
            color_continuous_scale="Teal",
        )
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(standard_layout(fig, theme_name), use_container_width=True)
    with c6:
        balance = data[TARGET_COLUMN].value_counts().rename(index={0: "No Risk", 1: "Risk Detected"}).reset_index()
        balance.columns = ["Target", "Records"]
        fig = px.bar(
            balance,
            x="Target",
            y="Records",
            color="Target",
            title="Class Balance",
            color_discrete_sequence=get_palette(theme_name),
            text="Records",
        )
        st.plotly_chart(standard_layout(fig, theme_name), use_container_width=True)

    section_title("Outlier Analysis")
    outliers = calculate_outliers(data)
    st.dataframe(
        outliers.style.format({"Outlier Share": "{:.1%}", "Lower Bound": "{:.2f}", "Upper Bound": "{:.2f}"}),
        use_container_width=True,
        hide_index=True,
    )
    fig = px.bar(
        outliers.sort_values("Outlier Count", ascending=False),
        x="Feature",
        y="Outlier Count",
        color="Outlier Count",
        title="IQR Outlier Counts",
        color_continuous_scale="Tealrose",
    )
    fig.update_coloraxes(showscale=False)
    st.plotly_chart(standard_layout(fig, theme_name), use_container_width=True)

    st.caption(f"Numeric columns detected: {numeric_count}. Target column: {TARGET_COLUMN}.")


def compute_performance(data: pd.DataFrame, model) -> dict:
    features = get_model_features(model)
    x = data[features]
    y = data[TARGET_COLUMN]
    _, x_test, _, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    y_pred = model.predict(x_test)

    probabilities = None
    risk_scores = None
    roc_auc = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x_test)
        classes = list(getattr(model, "classes_", [0, 1]))
        risk_index = classes.index(1) if 1 in classes else int(np.argmax(np.mean(probabilities, axis=0)))
        risk_scores = probabilities[:, risk_index]
        roc_auc = roc_auc_score(y_test, risk_scores)

    return {
        "x_test": x_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc,
        "risk_scores": risk_scores,
        "confusion": confusion_matrix(y_test, y_pred),
    }


def page_model_performance(data: pd.DataFrame, model, model_error: str | None, theme_name: str) -> None:
    st.title("Model Performance")
    st.caption("Evaluation uses the notebook split: test_size=0.2 and random_state=42.")

    if model is None:
        st.error(f"Model performance is unavailable because the model could not be loaded. {model_error or ''}")
        return

    try:
        performance = compute_performance(data, model)
    except Exception as exc:
        st.error(f"Could not compute model performance: {exc}")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_card("Accuracy", f"{performance['accuracy']:.2%}", "Overall correctness")
    with c2:
        render_card("Precision", f"{performance['precision']:.2%}", "Positive prediction quality")
    with c3:
        render_card("Recall", f"{performance['recall']:.2%}", "Detected positive cases")
    with c4:
        render_card("F1 Score", f"{performance['f1']:.2%}", "Precision and recall balance")
    with c5:
        auc_value = "N/A" if performance["roc_auc"] is None else f"{performance['roc_auc']:.2%}"
        render_card("ROC AUC", auc_value, "Probability ranking quality")

    section_title("Performance Visuals")
    c6, c7 = st.columns(2)
    with c6:
        cm = performance["confusion"]
        fig = px.imshow(
            cm,
            text_auto=True,
            labels=dict(x="Predicted", y="Actual", color="Records"),
            x=["No Risk", "Risk Detected"],
            y=["No Risk", "Risk Detected"],
            title="Confusion Matrix",
            color_continuous_scale="Tealrose",
        )
        st.plotly_chart(standard_layout(fig, theme_name), use_container_width=True)

    with c7:
        if performance["risk_scores"] is not None:
            fpr, tpr, _ = roc_curve(performance["y_test"], performance["risk_scores"])
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(x=fpr, y=tpr, mode="lines", name="Decision Tree ROC", line=dict(width=3))
            )
            fig.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline", line=dict(dash="dash"))
            )
            fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
            st.plotly_chart(standard_layout(fig, theme_name), use_container_width=True)
        else:
            render_feature_card("ROC Curve", "Model does not expose class probabilities, so ROC analysis is unavailable.")

    section_title("Feature Importance")
    if hasattr(model, "feature_importances_"):
        importances = pd.DataFrame(
            {
                "Feature": [safe_label(feature) for feature in get_model_features(model)],
                "Importance": model.feature_importances_,
            }
        ).sort_values("Importance", ascending=True)
        fig = px.bar(
            importances,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Decision Tree Feature Importance",
            color="Importance",
            color_continuous_scale="Tealrose",
        )
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(standard_layout(fig, theme_name, height=520), use_container_width=True)
        st.dataframe(importances.sort_values("Importance", ascending=False), use_container_width=True, hide_index=True)
    else:
        st.info("Feature importance is not available for this model object.")

    with st.expander("Evaluation Sample"):
        preview = performance["x_test"].copy()
        preview["Actual"] = performance["y_test"].values
        preview["Predicted"] = performance["y_pred"]
        st.dataframe(preview.head(30), use_container_width=True)


def page_about(data: pd.DataFrame, model, model_error: str | None) -> None:
    st.title("About Project")
    st.caption("Project documentation, artifact details, and deployment notes.")

    section_title("Project Overview")
    st.markdown(
        """
        The Heart Disease Prediction System is an enterprise-style Streamlit application built around a trained
        Decision Tree Classifier. It turns the original dataset, notebook, and optimized pickle artifact into a
        deployable healthcare analytics product with inference, exploration, quality checks, and model monitoring.
        """
    )

    section_title("Artifacts")
    artifacts = pd.DataFrame(
        [
            {"Artifact": "app.py", "Purpose": "Streamlit application entry point", "Status": "Generated"},
            {"Artifact": "requirements.txt", "Purpose": "Deployment dependencies", "Status": "Generated"},
            {"Artifact": "README.md", "Purpose": "Setup and usage documentation", "Status": "Generated"},
            {"Artifact": DATA_PATH.name, "Purpose": "Heart disease dataset", "Status": "Included"},
            {"Artifact": MODEL_PATH.name, "Purpose": "Optimized Decision Tree model", "Status": "Included"},
            {"Artifact": NOTEBOOK_PATH.name, "Purpose": "Original training notebook", "Status": "Included"},
        ]
    )
    st.dataframe(artifacts, use_container_width=True, hide_index=True)

    section_title("Feature Definitions")
    feature_rows = []
    for feature in FEATURE_ORDER:
        config = FEATURES[feature]
        if config["kind"] == "select":
            encoding = "; ".join(f"{key}={value}" for key, value in config["options"].items())
        else:
            encoding = f"{config['min']} to {config['max']} {config.get('unit', '')}".strip()
        feature_rows.append(
            {
                "Feature": feature,
                "Label": config["label"],
                "Input Type": config["kind"],
                "Encoding or Range": encoding,
            }
        )
    st.dataframe(pd.DataFrame(feature_rows), use_container_width=True, hide_index=True)

    section_title("Model Notes")
    if model is not None:
        model_info = {
            "Model Type": type(model).__name__,
            "Features": len(get_model_features(model)),
            "Classes": ", ".join(map(str, getattr(model, "classes_", []))),
            "Criterion": getattr(model, "criterion", "N/A"),
            "Max Depth": getattr(model, "max_depth", "N/A"),
        }
        info_cols = st.columns(len(model_info))
        for col, (key, value) in zip(info_cols, model_info.items()):
            with col:
                render_card(key, str(value), "")
    else:
        st.warning(f"Model metadata is unavailable: {model_error}")

    section_title("Deployment")
    st.code("streamlit run app.py", language="bash")
    st.markdown(
        """
        Install dependencies from `requirements.txt`, keep the dataset and pickle in the same folder as `app.py`,
        then launch the Streamlit server.
        """
    )

    section_title("Healthcare Disclaimer")
    st.warning(
        "This application is for educational and decision-support use only. It is not a medical device, diagnostic system, or substitute for qualified clinical judgment."
    )


def main() -> None:
    init_session_state()
    page, selected_theme = render_sidebar(st.session_state.theme)
    st.session_state.theme = selected_theme
    apply_theme(selected_theme)

    try:
        data = load_dataset()
    except Exception as exc:
        st.error(f"Dataset could not be loaded: {exc}")
        st.stop()

    model = None
    model_error = None
    try:
        model = load_model()
    except Exception as exc:
        model_error = str(exc)

    if page == "Home":
        page_home(data, model, model_error, selected_theme)
    elif page == "Prediction":
        page_prediction(data, model, model_error, selected_theme)
    elif page == "Analytics Dashboard":
        page_analytics(data, selected_theme)
    elif page == "Data Insights":
        page_data_insights(data, selected_theme)
    elif page == "Model Performance":
        page_model_performance(data, model, model_error, selected_theme)
    elif page == "About Project":
        page_about(data, model, model_error)


if __name__ == "__main__":
    main()
