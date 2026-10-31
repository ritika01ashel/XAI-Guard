import json, platform
import numpy as np
import pandas as pd
import joblib, sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             roc_curve, ConfusionMatrixDisplay)
from src.config import ROOT, SEED, NUMERIC, CATEGORICAL
from src.data import load_data, split_data
from src.preprocessing import build_preprocessor
from src.models import get_models

df = load_data()
X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(df)
X_dev = pd.concat([X_tr, X_va]); y_dev = pd.concat([y_tr, y_va])

pipe = Pipeline([("pre", build_preprocessor()),
                 ("clf", get_models()["LogisticRegression"])]).fit(X_dev, y_dev)
pred = pipe.predict(X_te)
proba = pipe.predict_proba(X_te)[:, 1]
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
m = {"accuracy": accuracy_score(y_te, pred),
     "precision": precision_score(y_te, pred),
     "recall": recall_score(y_te, pred),
     "specificity": tn / (tn + fp),
     "f1": f1_score(y_te, pred),
     "roc_auc": roc_auc_score(y_te, proba)}

# bootstrap 95% intervals (test set is small, so uncertainty matters)
rng = np.random.default_rng(SEED)
yt = y_te.to_numpy(); accs, aucs = [], []
for _ in range(1000):
    idx = rng.integers(0, len(yt), len(yt))
    if len(set(yt[idx])) < 2:
        continue
    accs.append(accuracy_score(yt[idx], pred[idx]))
    aucs.append(roc_auc_score(yt[idx], proba[idx]))
for k, v in m.items():
    print(f"{k}: {v:.3f}")
print("Accuracy 95% CI:", np.percentile(accs, [2.5, 97.5]).round(3))
print("ROC-AUC 95% CI:", np.percentile(aucs, [2.5, 97.5]).round(3))
print("Confusion matrix [[TN FP] [FN TP]]:", [[tn, fp], [fn, tp]])
pd.DataFrame([m]).round(3).to_csv(
    ROOT / "results" / "tables" / "final_test_metrics.csv", index=False)

# figures: ROC, confusion matrix, calibration
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
fpr, tpr, _ = roc_curve(y_te, proba)
ax[0].plot(fpr, tpr); ax[0].plot([0, 1], [0, 1], "--")
ax[0].set_title(f"ROC (AUC {m['roc_auc']:.3f})")
ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax[1], colorbar=False)
ax[1].set_title("Confusion matrix")
pt, pp = calibration_curve(y_te, proba, n_bins=5)
ax[2].plot(pp, pt, marker="o"); ax[2].plot([0, 1], [0, 1], "--")
ax[2].set_title("Calibration (5 bins, small n)")
ax[2].set_xlabel("Mean predicted score"); ax[2].set_ylabel("Observed fraction")
plt.tight_layout()
plt.savefig(ROOT / "results" / "figures" / "final_test_eval.png", dpi=150)

# save pipeline + metadata, reload and verify
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(pipe, ROOT / "models" / "xai_guard_pipeline.joblib")
meta = {"model": "LogisticRegression", "seed": SEED,
        "numeric": NUMERIC, "categorical": CATEGORICAL,
        "numeric_ranges": {c: [float(X_dev[c].min()), float(X_dev[c].max())]
                           for c in NUMERIC},
        "categorical_values": {c: [float(v) for v in
                               sorted(X_dev[c].dropna().unique())]
                               for c in CATEGORICAL},
        "versions": {"python": platform.python_version(),
                     "sklearn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "note": "Educational prototype. Not clinically validated."}
(ROOT / "models" / "metadata.json").write_text(json.dumps(meta, indent=2))

re = joblib.load(ROOT / "models" / "xai_guard_pipeline.joblib")
print("Reload gives identical predictions:",
      bool(np.allclose(re.predict_proba(X_te)[:, 1], proba)))
print("Saved model, metadata, figure.")