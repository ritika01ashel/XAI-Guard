import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import shap
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_data, split_data

st.set_page_config(page_title="XAI-Guard", layout="centered")

NICE = {"age": "Age (years)", "trestbps": "Resting blood pressure (mm Hg)",
        "chol": "Cholesterol (mg/dl)", "thalach": "Maximum heart rate",
        "oldpeak": "ST depression (oldpeak)", "sex": "Sex",
        "cp": "Chest pain type", "fbs": "Fasting blood sugar > 120",
        "restecg": "Resting ECG", "exang": "Exercise-induced angina",
        "slope": "ST slope", "ca": "Major vessels (0-3)",
        "thal": "Thalassemia test"}
LABELS = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {1: "Typical angina", 2: "Atypical angina",
           3: "Non-anginal pain", 4: "Asymptomatic"},
    "fbs": {0: "No", 1: "Yes"},
    "restecg": {0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"},
    "exang": {0: "No", 1: "Yes"},
    "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
    "thal": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
}
PLAUSIBLE = {"age": (18, 110), "trestbps": (70, 260), "chol": (80, 700),
             "thalach": (50, 230), "oldpeak": (0.0, 10.0)}


@st.cache_resource
def load_everything():
    pipe = joblib.load(ROOT / "models" / "xai_guard_pipeline.joblib")
    meta = json.loads((ROOT / "models" / "metadata.json").read_text())
    X_tr, X_va, *_ = split_data(load_data())
    X_dev = pd.concat([X_tr, X_va])
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    expl = shap.LinearExplainer(clf, pre.transform(X_dev))
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    return pipe, meta, expl, names


st.title("XAI-Guard")
st.caption("Noise-resilient and interpretable heart disease risk prototype")
st.warning("Educational research prototype. NOT a medical device and NOT a "
           "diagnosis. It gives no treatment advice. Consult a clinician "
           "for any health concern.")

try:
    pipe, meta, expl, names = load_everything()
except Exception as e:
    st.error(f"Could not load the model. Run `python -m src.phase6_final` "
             f"first. Details: {e}")
    st.stop()

st.subheader("Patient features")
st.write("Tick **Not available** to leave a value blank; the model fills "
         "it in using values learned from training data.")

row = {}
with st.form("patient"):
    for c in meta["numeric"]:
        lo, hi = meta["numeric_ranges"][c]
        p_lo, p_hi = PLAUSIBLE[c]
        c1, c2 = st.columns([3, 1])
        val = c1.number_input(NICE[c], min_value=float(p_lo),
                              max_value=float(p_hi),
                              value=float(round((lo + hi) / 2, 1)))
        missing = c2.checkbox("Not available", key="na_" + c)
        row[c] = np.nan if missing else val
    for c in meta["categorical"]:
        options = ["Unknown"] + meta["categorical_values"][c]
        choice = st.selectbox(
            NICE[c], options,
            format_func=lambda v, c=c: v if v == "Unknown"
            else LABELS[c].get(int(v), str(v)))
        row[c] = np.nan if choice == "Unknown" else float(choice)
    go = st.form_submit_button("Run model")

if go:
    try:
        X = pd.DataFrame([row])[meta["numeric"] + meta["categorical"]]
        n_missing = int(X.isna().sum(axis=1).iloc[0])
        for c in meta["numeric"]:
            lo, hi = meta["numeric_ranges"][c]
            v = X[c].iloc[0]
            if not np.isnan(v) and not (lo <= v <= hi):
                st.warning(f"{NICE[c]} = {v} is outside the training range "
                           f"({lo:g} to {hi:g}); the model is extrapolating.")
        if n_missing >= 4:
            st.warning(f"{n_missing} values are missing; the output is "
                       "less reliable.")

        score = float(pipe.predict_proba(X)[0, 1])
        st.subheader("Model output")
        st.metric("Model score (0 to 1)", f"{score:.2f}")
        st.write("The model leans toward a "
                 + ("**higher-risk pattern**" if score >= 0.5
                    else "**lower-risk pattern**")
                 + " (default threshold 0.5). This score has not been "
                   "verified as a calibrated probability, so do not read "
                   "it as a percentage chance of disease.")

        pre = pipe.named_steps["pre"]
        Z = pre.transform(X)
        sv = np.asarray(expl.shap_values(Z))
        sv = sv[0] if sv.ndim == 2 else sv
        base = float(np.ravel(expl.expected_value)[0])
        exp = shap.Explanation(values=sv, base_values=base,
                               data=Z[0], feature_names=names)
        st.subheader("Why this score? (SHAP waterfall)")
        shap.plots.waterfall(exp, max_display=10, show=False)
        st.pyplot(plt.gcf())
        plt.close("all")
        st.caption("Red bars push the score up, blue bars push it down "
                   "(log-odds units). This shows what the model used, not "
                   "what causes disease.")
    except Exception as e:
        st.error(f"Something went wrong while running the model: {e}")

with st.expander("Limitations"):
    st.write("Trained on 303 patients from the UCI Cleveland dataset. Not "
             "clinically validated. Accuracy drops with heavily missing or "
             "corrupted inputs (about 0.04 to 0.05 AUC in our tests).")