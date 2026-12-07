# XAI-Guard: Noise-Resilient and Interpretable Machine Learning for Heart Disease Detection

**XAI-Guard** is an educational machine learning research project that predicts heart disease presence using the UCI Heart Disease (Cleveland) dataset. It studies model performance under simulated noisy inputs and uses Explainable AI (SHAP) to make predictions more understandable.

> **Disclaimer:** This is an educational research prototype. It is not a medical device, has not been clinically validated, and must not be used for medical diagnosis.

## 1. What the Project Does

- Predicts heart disease presence using 13 input features.
- Compares machine learning models.
- Tests model robustness under simulated noise.
- Studies missing values, measurement noise, and categorical errors.
- Explains predictions using SHAP global summaries and individual waterfall plots.
- Provides an interactive Streamlit web application.

## 2. Project Methodology

The project follows an eight-step workflow:

1. **Dataset Collection:** UCI Heart Disease (Cleveland) dataset containing 303 records and 13 features.
2. **Data Preparation:** Binary target preparation and stratified training, validation, and test splitting.
3. **Preprocessing:** Missing-value handling, numerical feature scaling, and categorical encoding.
4. **Model Development:** Comparison of Logistic Regression, Decision Tree, Random Forest, SVM, and Gradient Boosting.
5. **Noise Testing:** Evaluation using Gaussian noise, missing values, and categorical errors.
6. **Explainable AI:** SHAP-based global feature importance and individual prediction explanations.
7. **Final Evaluation:** Evaluation of the selected Logistic Regression model on the held-out test set.
8. **Streamlit Deployment:** Development of an interactive application for prediction, explanation, and noise experiments.

### Eight-Step Methodology Diagram

![XAI-Guard Methodology](app/assets/methodology.png)

## 3. Technologies Used

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Visualization | Matplotlib |
| Web Application | Streamlit |
| Database | SQLite |
| Testing | Pytest |

## 4. Key Experimental Results

### Cross-Validation Results

Repeated stratified 5-fold cross-validation (5 folds × 3 repeats):

| Model | ROC-AUC |
|---|---:|
| Logistic Regression | 0.886 |
| Random Forest | 0.887 |
| SVM | 0.873 |

### Noise Experiment

- Under 40% missing values, ROC-AUC decreased by approximately 0.04–0.05.
- Noise augmentation and robust scaling did not reliably improve performance; differences were within fold-to-fold variation.

### Final Test Results

The selected Logistic Regression model was evaluated on a held-out test set of 61 records.

| Metric | Result |
|---|---:|
| Accuracy | 88.5% |
| Precision | 83.9% |
| Recall | 92.9% |
| Specificity | 84.8% |
| F1-score | 88.1% |
| ROC-AUC | 0.966 |

95% confidence interval for ROC-AUC: 0.924–0.995.

**Note:** Cross-validation results and final test results represent different evaluation procedures. Accuracy and ROC-AUC are different metrics.

## 5. Limitations

- Small dataset from a single source.
- No external validation.
- Simulated noise experiments may not represent all real-world data conditions.
- Prediction scores are not clinically calibrated.
- SHAP explains model behaviour, not causation.

## 6. Dataset

The project uses the **UCI Heart Disease dataset (Cleveland subset)**.

- Records: 303
- Features: 13
- Target: Binary classification

The dataset is fetched using `ucimlrepo`. Refer to the UCI repository for dataset citation and licensing information.

## 7. Installation and Setup

### Requirements

- Python 3.12
- Git
- Required packages listed in `requirements.txt`

### Windows PowerShell

Create a virtual environment:

```powershell
py -3.12 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## 8. Project Execution

Run the following commands from the project root directory:

```bash
python src/download_data.py
python -m src.phase3_cv
python -m src.phase4_noise
python -m src.phase4b_robust
python -m src.phase5_shap_global
python -m src.phase5_waterfall
python -m src.phase5b_stability
python -m src.phase6_final
```

Start the Streamlit application:

```bash
streamlit run app/app.py
```

## 9. Run Tests

Execute:

```bash
python -m pytest tests -v
```

## 10. Application Features

The Streamlit application contains:

- **Predict & Explain:** Generates predictions and displays SHAP explanations.
- **Noise Lab:** Studies the effect of simulated noise on model predictions.
- **Evidence:** Displays experimental results and evaluation metrics.
- **About:** Describes the project, methodology, technologies, and limitations.

## Conclusion

XAI-Guard combines machine learning, robustness experiments, and Explainable AI to study heart disease prediction and model behaviour under noisy input conditions.

**Project Type:** Educational Research Prototype  
**Application:** Streamlit  
**Model:** Logistic Regression