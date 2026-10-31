# XAI-Guard: Noise-Resilient and Interpretable ML for Heart Disease Detection

Educational research prototype. **Not a medical device. Not clinically validated.**

## What it does
- Predicts heart disease presence from the UCI Heart Disease (Cleveland) dataset (303 patients, 13 features).
- Tests how performance degrades under simulated noise (Gaussian jitter, missing values, category corruption).
- Explains predictions with SHAP (global summary and per-patient waterfall).
- Provides a Streamlit app.

## Setup (Windows PowerShell)
```
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run order (from the project root)
```
python src\download_data.py
python -m src.phase3_cv
python -m src.phase4_noise
python -m src.phase4b_robust
python -m src.phase5_shap_global
python -m src.phase5_waterfall
python -m src.phase5b_stability
python -m src.phase6_final
streamlit run app\app.py
python -m pytest tests -v
```

## Key results (from our runs)
- Cross-validated ROC-AUC (5-fold x 3 repeats): Logistic Regression 0.886, Random Forest 0.887, SVM 0.873.
- Under 40% missing values, AUC drops about 0.04 to 0.05.
- Noise augmentation and robust scaling did not reliably help (differences within fold-to-fold spread).
- Final test set (61 patients, used once): Logistic Regression ROC-AUC 0.966 (95% CI 0.924 to 0.995). Wide interval because the test set is small.

## Limitations
Small dataset, single source, no external validation, uncalibrated scores, SHAP shows model behavior and not causation.

## Dataset
UCI Heart Disease dataset (Cleveland subset), fetched with `ucimlrepo`. Check the UCI repository page for current license and citation terms.