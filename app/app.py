
import sys
import base64
import json
import sqlite3
import hashlib
import hmac
import secrets
import re
from pathlib import Path
from textwrap import dedent

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. PROJECT SETUP
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_data, split_data
from src.noise import add_gaussian, add_missing, corrupt_categories

st.set_page_config(
    page_title="XAI-Guard",
    page_icon="🛡️",
    layout="wide"
)

# --------------------------------------------------
# 2. LIGHT, ACCESSIBLE THEME + INDIVIDUAL ACCOUNTS
# --------------------------------------------------

st.markdown(
    """
    <style>
    .stApp { background: #fff7f0; color: #20242b; }
    [data-testid="stSidebar"] { background: #ffefe4; }
    [data-testid="stHeader"] { background: rgba(255,247,240,0.9); }
    h1, h2, h3, p, label, .stMarkdown { color: #20242b; }
    div.stButton > button, div.stFormSubmitButton > button {
        background: #087e8b; color: white; border: 0; border-radius: 9px;
        font-weight: 600;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        background: #06636d; color: white; border: 0;
    }
    </style>
    """,
    unsafe_allow_html=True
)

AUTH_DB = ROOT / "data" / "users.db"
AUTH_DB.parent.mkdir(parents=True, exist_ok=True)
HEART_IMAGE = ROOT / "assets" / "heart_xai_guard.png"


def init_auth_db():
    with sqlite3.connect(AUTH_DB) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"),
        bytes.fromhex(salt), 310000
    ).hex()


def create_account(email, password):
    salt = secrets.token_hex(16)
    password_hash = hash_password(password, salt)
    try:
        with sqlite3.connect(AUTH_DB) as connection:
            connection.execute(
                "INSERT INTO users (email, password_hash, salt) VALUES (?, ?, ?)",
                (email, password_hash, salt)
            )
        return True
    except sqlite3.IntegrityError:
        return False


def verify_account(email, password):
    with sqlite3.connect(AUTH_DB) as connection:
        user = connection.execute(
            "SELECT password_hash, salt FROM users WHERE email = ?",
            (email,)
        ).fetchone()
    if user is None:
        return False
    return hmac.compare_digest(hash_password(password, user[1]), user[0])


init_auth_db()

if not st.session_state.get("authenticated", False):
    # Use the medical lab image as a true page background. The form controls
    # remain native Streamlit widgets so login and signup are functional.
    LOGIN_BG = ROOT / "assets" / "login_medical_background.jpg"
    if LOGIN_BG.exists():
        encoded_bg = base64.b64encode(LOGIN_BG.read_bytes()).decode("utf-8")
        bg_css = f"url(data:image/jpeg;base64,{encoded_bg})"
    else:
        bg_css = "linear-gradient(135deg, #fce5d9, #fff7f0)"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: linear-gradient(rgba(255,247,240,.14), rgba(255,247,240,.14)), {bg_css};
            background-size: cover;
            background-position: center center;
            background-attachment: fixed;
        }}
        [data-testid="stHeader"] {{ background: rgba(255,255,255,0); }}
        .block-container {{ max-width: 1180px; padding-top: 2.2rem; padding-bottom: 2rem; }}
        .login-brand {{ text-align:center; margin: 0 auto 1.1rem auto; color:#20242b; }}
        .login-brand .shield {{ font-size: 2.4rem; line-height:1.2; }}
        .login-brand h1 {{ color:#20242b; font-size:2.35rem; margin:.15rem 0 .25rem 0; }}
        .login-brand p {{ color:#4f5962; font-size:1rem; margin:0; }}
        [data-testid="stForm"] {{
            background: rgba(255,255,255,.91);
            border: 1px solid rgba(255,255,255,.95);
            border-radius: 20px;
            padding: 1.35rem 1.45rem 1.1rem 1.45rem;
            box-shadow: 0 12px 36px rgba(92,55,43,.16);
            backdrop-filter: blur(10px);
        }}
        [data-testid="stTextInput"] label {{ color:#27323a !important; font-weight:600; }}
        [data-testid="stTextInput"] input {{
            background:#fff !important; color:#20242b !important;
            border:1px solid #d7dce0 !important; border-radius:10px !important;
        }}
        div.stButton > button, div.stFormSubmitButton > button {{
            background:#ff9b83 !important; color:#20242b !important;
            border:0 !important; border-radius:10px !important;
            font-weight:700; min-height:2.8rem;
        }}
        div.stButton > button:hover, div.stFormSubmitButton > button:hover {{
            background:#f1846b !important; color:#20242b !important;
        }}
        [data-testid="stRadio"] label {{ color:#27323a !important; }}
        .login-foot {{ text-align:center; color:#46515a; font-size:.82rem; margin-top:1rem; }}
        @media (max-width: 700px) {{
            .block-container {{ padding: 1rem .7rem; }}
            .login-brand h1 {{ font-size:1.9rem; }}
            [data-testid="stForm"] {{ padding:1rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

    spacer_left, center, spacer_right = st.columns([1, 1.18, 1])
    with center:
        st.markdown(
            """
            <div class="login-brand">
              <div class="shield">🛡️</div>
              <h1>XAI-Guard</h1>
              <p>Welcome to your Explainable AI workspace</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        auth_choice = st.radio(
            "Account access",
            ["Login", "Create an account"],
            horizontal=True,
            label_visibility="collapsed",
            key="auth_choice"
        )

        if auth_choice == "Login":
            st.markdown("### Login to your account")
            with st.form("login_form", clear_on_submit=False):
                login_email = st.text_input("Email address", placeholder="Enter your email").strip().lower()
                login_password = st.text_input("Password", type="password", placeholder="Enter your password")
                login_submit = st.form_submit_button("Login", width="stretch")
            if login_submit:
                if verify_account(login_email, login_password):
                    st.session_state["authenticated"] = True
                    st.session_state["user_email"] = login_email
                    st.rerun()
                else:
                    st.error("Email or password is incorrect. If you are new, create an account first.")
        else:
            st.markdown("### Create your account")
            with st.form("signup_form", clear_on_submit=False):
                signup_email = st.text_input("Email address", placeholder="Enter your email", key="signup_email").strip().lower()
                signup_password = st.text_input("Password", type="password", placeholder="At least 8 characters", key="signup_password")
                confirm_password = st.text_input("Confirm password", type="password", placeholder="Re-enter your password")
                signup_submit = st.form_submit_button("Create account", width="stretch")
            if signup_submit:
                if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", signup_email):
                    st.error("Enter a valid email address.")
                elif len(signup_password) < 8:
                    st.error("Use a password with at least 8 characters.")
                elif signup_password != confirm_password:
                    st.error("The passwords do not match.")
                elif create_account(signup_email, signup_password):
                    st.session_state["authenticated"] = True
                    st.session_state["user_email"] = signup_email
                    st.success("Account created. You are now logged in.")
                    st.rerun()
                else:
                    st.error("An account with this email already exists. Please log in.")

        st.markdown(
            '<div class="login-foot">XAI-Guard · Educational AI Research Project<br>Not intended for medical diagnosis or treatment.</div>',
            unsafe_allow_html=True
        )

    st.stop()





# --------------------------------------------------
# XAI-GUARD HOMEPAGE - CLEAN DASHBOARD DESIGN
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(120deg, #eef5ff, #fff1f7);
    color: #14234b;
}
[data-testid="stSidebar"] {
    background: #e8f0ff;
}
[data-testid="stHeader"] {
    background: rgba(238, 245, 255, 0.85);
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.xai-hero {
    background: linear-gradient(110deg, #dceaff, #ffddec);
    border: 1px solid #d5e1ff;
    border-radius: 22px;
    padding: 30px;
    min-height: 245px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.xai-title {
    color: #101d50;
    font-size: 42px;
    line-height: 1.15;
    font-weight: 800;
    margin-bottom: 18px;
}
.xai-subtitle {
    color: #26365f;
    font-size: 21px;
    line-height: 1.45;
    font-weight: 600;
}
.xai-card {
    background: rgba(255,255,255,.94);
    border: 1px solid #dce5ff;
    border-radius: 19px;
    padding: 20px;
    min-height: 125px;
    box-shadow: 0 4px 14px rgba(50, 75, 130, .05);
}
.xai-card-label {
    color: #35446b;
    font-size: 15px;
    font-weight: 600;
}
.xai-card-value {
    color: #101d50;
    font-size: 30px;
    line-height: 1.3;
    font-weight: 800;
    margin-top: 8px;
}
.xai-section-title {
    color: #101d50;
    font-size: 27px;
    font-weight: 750;
    padding: 5px 0 12px 0;
}
</style>
""", unsafe_allow_html=True)


def get_test_accuracy():
    """Read the evaluated test accuracy from the project's evidence CSV."""
    metrics_path = ROOT / "results" / "tables" / "final_test_metrics.csv"

    if not metrics_path.exists():
        return None

    try:
        metrics_df = pd.read_csv(metrics_path)
        if metrics_df.empty:
            return None

        # Case 1: accuracy is stored as a column, e.g. Accuracy or test_accuracy.
        for column in metrics_df.columns:
            normalized = re.sub(r"[^a-z]", "", str(column).lower())
            if normalized in {"accuracy", "testaccuracy", "accuracyscore"}:
                value = pd.to_numeric(metrics_df[column], errors="coerce").dropna()
                if not value.empty:
                    return float(value.iloc[0])

        # Case 2: metrics are stored as rows, e.g. Metric, Value.
        metric_column = next(
            (c for c in metrics_df.columns
             if str(c).strip().lower() in {"metric", "measure", "name"}),
            None
        )
        value_column = next(
            (c for c in metrics_df.columns
             if str(c).strip().lower() in {"value", "score", "result"}),
            None
        )
        if metric_column is not None and value_column is not None:
            labels = metrics_df[metric_column].astype(str).str.lower()
            matches = metrics_df[labels.str.contains("accuracy", na=False)]
            if not matches.empty:
                value = pd.to_numeric(matches.iloc[0][value_column], errors="coerce")
                if pd.notna(value):
                    return float(value)

    except Exception:
        return None

    return None


# HERO BANNER
hero_left, hero_right = st.columns([1.15, 1], gap="medium")

with hero_left:
    st.markdown("""
    <div class="xai-hero">
        <div class="xai-title">🛡️ XAI-Guard</div>
        <div class="xai-subtitle">
            Noise-Resilient and Interpretable<br>
            Machine Learning
        </div>
    </div>
    """, unsafe_allow_html=True)

with hero_right:
    if HEART_IMAGE.exists():
        st.image(str(HEART_IMAGE), width="stretch")
    else:
        st.info("Add heart_xai_guard.png to the assets folder.")

st.write("")

# METRIC CARDS
model_accuracy = get_test_accuracy()
if model_accuracy is None:
    accuracy_display = "Not available"
elif abs(model_accuracy) <= 1:
    accuracy_display = f"{model_accuracy * 100:.1f}%"
else:
    accuracy_display = f"{model_accuracy:.1f}%"

metric1, metric2, metric3 = st.columns(3, gap="medium")

with metric1:
    st.markdown(f"""
    <div class="xai-card">
        <div class="xai-card-label">❤️ Model Accuracy</div>
        <div class="xai-card-value">{accuracy_display}</div>
    </div>
    """, unsafe_allow_html=True)

with metric2:
    st.markdown("""
    <div class="xai-card">
        <div class="xai-card-label">🧪 No. of Models</div>
        <div class="xai-card-value">1</div>
    </div>
    """, unsafe_allow_html=True)

with metric3:
    st.markdown("""
    <div class="xai-card">
        <div class="xai-card-label">🛡️ Robust & Explainable</div>
        <div class="xai-card-value">AI</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")
# --------------------------------------------------
# 2. FEATURE LABELS
# --------------------------------------------------

NICE = {
    "age": "Age",
    "trestbps": "Resting blood pressure",
    "chol": "Cholesterol",
    "thalach": "Maximum heart rate",
    "oldpeak": "ST depression",
    "sex": "Sex",
    "cp": "Chest pain type",
    "fbs": "Fasting blood sugar",
    "restecg": "Resting ECG",
    "exang": "Exercise-induced angina",
    "slope": "ST slope",
    "ca": "Major vessels",
    "thal": "Thalassemia test"
}

LABELS = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {
        1: "Typical angina",
        2: "Atypical angina",
        3: "Non-anginal pain",
        4: "Asymptomatic"
    },
    "fbs": {0: "No", 1: "Yes"},
    "restecg": {
        0: "Normal",
        1: "ST-T abnormality",
        2: "LV hypertrophy"
    },
    "exang": {0: "No", 1: "Yes"},
    "slope": {
        1: "Upsloping",
        2: "Flat",
        3: "Downsloping"
    },
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
    "thal": {
        3: "Normal",
        6: "Fixed defect",
        7: "Reversible defect"
    }
}

PLAUSIBLE = {
    "age": (18, 110),
    "trestbps": (70, 260),
    "chol": (80, 700),
    "thalach": (50, 230),
    "oldpeak": (0.0, 10.0)
}

STEPS = {
    "age": 1.0,
    "trestbps": 1.0,
    "chol": 1.0,
    "thalach": 1.0,
    "oldpeak": 0.1
}

# --------------------------------------------------
# 3. LOAD MODEL AND SHAP EXPLAINER
# --------------------------------------------------

@st.cache_resource
def load_model():

    pipe = joblib.load(
        ROOT / "models" / "xai_guard_pipeline.joblib"
    )

    meta = json.loads(
        (ROOT / "models" / "metadata.json").read_text()
    )

    X_train, X_val, *_ = split_data(load_data())
    X_background = pd.concat(
        [X_train, X_val],
        ignore_index=True
    )

    pre = pipe.named_steps["pre"]
    Z_background = pre.transform(X_background)

    if hasattr(Z_background, "toarray"):
        Z_background = Z_background.toarray()

    explainer = shap.LinearExplainer(
        pipe.named_steps["clf"],
        Z_background
    )

    names = [
        name.split("__", 1)[1]
        for name in pre.get_feature_names_out()
    ]

    expected = np.asarray(
        explainer.expected_value
    ).reshape(-1)

    base = float(expected[0])

    context = {
        "std": X_background[meta["numeric"]].std(),
        "valid": {
            c: np.sort(X_background[c].dropna().unique())
            for c in meta["categorical"]
        }
    }

    return pipe, meta, explainer, names, base, context


def transform(pipe, X):

    Z = pipe.named_steps["pre"].transform(X)

    if hasattr(Z, "toarray"):
        Z = Z.toarray()

    return np.asarray(Z)


def explain(pipe, explainer, X):

    Z = transform(pipe, X)
    values = np.asarray(explainer.shap_values(Z))

    if values.ndim == 3:
        values = values[:, :, 1]

    return Z, values


# --------------------------------------------------
# 4. WATERFALL EXPLANATION
# --------------------------------------------------

def show_waterfall(values, base, data, names):

    explanation = shap.Explanation(
        values=np.asarray(values).reshape(-1),
        base_values=base,
        data=np.asarray(data).reshape(-1),
        feature_names=names
    )

    shap.plots.waterfall(
        explanation,
        max_display=10,
        show=False
    )

    fig = plt.gcf()
    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------
# 5. EVIDENCE DISPLAY
# --------------------------------------------------



def show_csv(filename):
    path = ROOT / "results" / "tables" / filename

    if not path.exists():
        st.info(f"{filename} not found.")
        return

    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
        st.dataframe(df, width="stretch")

    except UnicodeDecodeError:
        st.error(
            f"{filename} is not a valid UTF-8 CSV file. "
            "Please check that the correct CSV file is being loaded."
        )

    except Exception as e:
        st.error(f"Could not read {filename}: {e}")


def show_image(filename):
    """Display an image from the results/figures folder."""
    path = ROOT / "results" / "figures" / filename

    if not path.exists():
        st.info(f"{filename} not found.")
        return

    try:
        st.image(str(path), width="stretch")

    except Exception as e:
        st.error(f"Could not display {filename}: {e}")




# --------------------------------------------------
# 6. LOAD APPLICATION
# -------------------------------------------------

try:
    pipe, meta, explainer, names, base, context = load_model()

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()

columns = meta["numeric"] + meta["categorical"]

# --------------------------------------------------
# 7. USER INPUT
# --------------------------------------------------

st.sidebar.success(f"Logged in: {st.session_state.get('user_email', '')}")
if st.sidebar.button("Log out", width="stretch"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()

st.sidebar.header("Input Features")
st.sidebar.caption("Use example values for demonstration.")

with st.sidebar.form("input_form"):

    row = {}

    st.sidebar.subheader("Numeric Features")

    for c in meta["numeric"]:

        low, high = PLAUSIBLE[c]

        default = float(np.clip(
            np.mean(meta["numeric_ranges"][c]),
            low,
            high
        ))

        value = st.number_input(
            NICE[c],
            min_value=float(low),
            max_value=float(high),
            value=default,
            step=STEPS[c]
        )

        missing = st.checkbox(
            f"{NICE[c]} unavailable",
            key=f"missing_{c}"
        )

        row[c] = np.nan if missing else value

    st.sidebar.subheader("Categorical Features")

    for c in meta["categorical"]:

        options = ["Unknown"] + meta["categorical_values"][c]

        choice = st.selectbox(
            NICE[c],
            options,
            format_func=lambda v, c=c: (
                v if v == "Unknown"
                else LABELS[c].get(int(v), str(v))
            )
        )

        row[c] = np.nan if choice == "Unknown" else float(choice)

    submitted = st.form_submit_button("Run Model")

if submitted:
    st.session_state["input_row"] = row

# --------------------------------------------------
# 8. NAVIGATION
# --------------------------------------------------

predict_tab, noise_tab, evidence_tab, about_tab = st.tabs([
    "Predict & Explain",
    "Noise Lab",
    "Evidence",
    "About"
])

has_input = "input_row" in st.session_state

if has_input:
    X = pd.DataFrame(
        [st.session_state["input_row"]]
    )[columns]

# --------------------------------------------------
# 9. PREDICTION AND SHAP
# --------------------------------------------------

with predict_tab:

    st.header("Prediction and Explanation")

    if not has_input:

        st.info("Enter example features in the sidebar and click Run Model.")

    else:

        try:

            score = float(pipe.predict_proba(X)[0, 1])

            col1, col2 = st.columns(2)

            col1.metric("Prediction Score", f"{score:.1%}")

            prediction = 1 if score >= 0.5 else 0

            col2.metric("Predicted Class", prediction)

            st.caption(
                "The score is not verified as a calibrated probability "
                "and is not a personal estimate of disease likelihood."
            )

            st.subheader("SHAP Waterfall Explanation")

            Z, values = explain(pipe, explainer, X)

            show_waterfall(
                values[0],
                base,
                Z[0],
                names
            )

            st.caption(
                "SHAP explains how features contribute to the model's "
                "output. It does not establish causation. The waterfall "
                "is in log-odds for the binary Logistic Regression model."
            )

        except Exception as error:
            st.error(f"Prediction error: {error}")


# --------------------------------------------------
# 10. NOISE LAB
# --------------------------------------------------

with noise_tab:

    st.header("Prediction Stability Analysis")

    if not has_input:

        st.info("Enter example features first.")

    else:

        noise_type = st.selectbox(
            "Select Noise Type",
            ["Missing Values", "Measurement Jitter", "Category Errors"]
        )

        settings = {
            "Missing Values": (0.0, 0.6, 0.2, 0.05),
            "Measurement Jitter": (0.0, 1.5, 0.5, 0.05),
            "Category Errors": (0.0, 0.5, 0.2, 0.05)
        }

        minimum, maximum, default, step = settings[noise_type]

        level = st.slider(
            "Noise Level",
            minimum,
            maximum,
            default,
            step
        )

        n = st.slider(
            "Number of noisy copies",
            50,
            500,
            200,
            50
        )

        rng = np.random.default_rng(42)

        X_repeat = pd.concat(
            [X] * n,
            ignore_index=True
        )

        if noise_type == "Missing Values":

            X_noisy = add_missing(X_repeat, level, rng)

        elif noise_type == "Measurement Jitter":

            X_noisy = add_gaussian(
                X_repeat,
                level,
                context["std"],
                rng
            )

        else:

            X_noisy = corrupt_categories(
                X_repeat,
                level,
                context["valid"],
                rng
            )

        clean_score = float(pipe.predict_proba(X)[0, 1])

        noisy_scores = pipe.predict_proba(X_noisy)[:, 1]

        clean_class = clean_score >= 0.5

        flips = np.mean(
            (noisy_scores >= 0.5) != clean_class
        )

        if flips < 0.05:
            stability = "Stable"
        elif flips < 0.20:
            stability = "Sensitive"
        else:
            stability = "Fragile"

        st.metric("Prediction Stability Indicator", stability)
        st.metric("Prediction Flip Rate", f"{flips:.1%}")
        st.metric("Clean Model Score", f"{clean_score:.3f}")
        st.metric("Mean Noisy Score", f"{noisy_scores.mean():.3f}")

        fig, ax = plt.subplots()

        ax.hist(noisy_scores, bins=20, range=(0, 1))
        ax.axvline(clean_score, linestyle="--", label="Clean score")
        ax.axvline(0.5, linestyle=":", label="Threshold")

        ax.set_xlabel("Model Score")
        ax.set_ylabel("Number of Copies")
        ax.legend()

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Synthetic stress test using random seed 42. "
            "Stability thresholds are project heuristics, "
            "not clinically validated measures."
        )

# --------------------------------------------------
# 11. EXPERIMENTAL EVIDENCE
# --------------------------------------------------

with evidence_tab:

    st.header("Experimental Evidence")

    st.subheader("Baseline Model Comparison (Cross-Validation)")
    st.caption("Mean accuracy and standard deviation across validation folds.")
    show_csv("baseline_cv.csv")

    st.subheader("Noise Experiment")
    show_csv("noise_exp1.csv")
    show_image("noise_exp1.png")

    st.subheader("Robustness Experiment")
    show_csv("robust_exp2.csv")

    st.subheader("Explanation Stability")
    show_csv("explanation_stability.csv")

    st.subheader("Final Test Results")
    show_csv("final_test_metrics.csv")
    show_image("final_test_eval.png")

    st.subheader("Global SHAP Explanation")
    show_image("shap_summary_LogisticRegression.png")



# --------------------------------------------------
# 12. ABOUT PROJECT
# --------------------------------------------------

with about_tab:

    st.header("About XAI-Guard")

    st.write(
        "XAI-Guard is an explainable and noise-resilient "
        "machine learning project for heart disease risk prediction. "
        "It uses clinical data to generate predictions and SHAP "
        "explanations, while studying model stability under noisy inputs."
    )

    # METHODOLOGY
    st.subheader("Methodology")

    st.write(
        "The project follows these eight steps to develop, "
        "evaluate, explain, and deploy the prediction system."
    )

    METHODOLOGY_IMAGE = ROOT / "assets" / "methodology.png"

    if METHODOLOGY_IMAGE.exists():
        st.image(str(METHODOLOGY_IMAGE), width="stretch")
        st.caption("Eight-step workflow of the XAI-Guard project.")
    else:
        st.warning(
            "Methodology image not found. "
            "Please add methodology.png to the assets folder."
        )

    # TECHNOLOGIES
    st.subheader("Technologies Used")

    st.markdown("""
    - **Programming:** Python
    - **Data Processing:** Pandas, NumPy
    - **Machine Learning:** Scikit-learn
    - **Explainable AI:** SHAP
    - **Visualization:** Matplotlib
    - **Web Application:** Streamlit
    - **Testing:** Pytest
    """)

    # LIMITATIONS
    st.subheader("Limitations")

    st.write(
        "This project uses a limited, single-source heart disease "
        "dataset and simulated noise experiments. It has not been "
        "externally or clinically validated. Predictions are for "
        "educational and research purposes only and must not be "
        "used as a medical diagnosis."
    )

    # CONCLUSION
    st.subheader("Conclusion")

    st.write(
        "XAI-Guard combines machine learning, noise testing, "
        "and explainable AI to provide understandable heart disease "
        "risk predictions and study model robustness."
    )

# --------------------------------------------------
# 13. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "XAI-Guard is an educational research prototype, not a medical diagnostic tool."
)
