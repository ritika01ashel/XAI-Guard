
import sys
import json
from pathlib import Path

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

st.title("🛡️ XAI-Guard")
st.subheader("Noise-Resilient and Interpretable Machine Learning")
st.warning(
    "Educational research prototype only. "
    "Not intended for medical diagnosis or treatment."
)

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

    if path.exists():
        st.dataframe(
            pd.read_csv(path),
            use_container_width=True
        )
    else:
        st.info(f"{filename} not found.")


def show_image(filename):

    path = ROOT / "results" / "figures" / filename

    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.info(f"{filename} not found.")


# --------------------------------------------------
# 6. LOAD APPLICATION
# --------------------------------------------------

try:
    pipe, meta, explainer, names, base, context = load_model()

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()

columns = meta["numeric"] + meta["categorical"]

# --------------------------------------------------
# 7. USER INPUT
# --------------------------------------------------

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

            col1.metric("Model Score", f"{score:.3f}")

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

    st.subheader("Baseline Model Comparison")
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

    st.subheader("Problem Statement")

    st.write(
        "Machine-learning models can be difficult to interpret "
        "and may behave differently when input data contains "
        "missing or noisy values. XAI-Guard investigates "
        "explainability and robustness."
    )

    st.subheader("Methodology")

    st.write(
        "UCI Cleveland Dataset → Preprocessing → Logistic Regression "
        "→ SHAP Explainability → Noise Experiments → Evaluation"
    )

    st.subheader("Technologies")

    st.write(
        "Python, Pandas, NumPy, Scikit-learn, SHAP, Matplotlib "
        "and Streamlit."
    )

    st.subheader("Limitations")

    st.write(
        "Small single-source dataset, no external validation, "
        "uncalibrated scores and no established clinical validity. "
        "This project is an educational research prototype."
    )

# --------------------------------------------------
# 13. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "XAI-Guard | Explainable AI Research Project | Educational Prototype"
)
