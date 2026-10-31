import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from src.config import ROOT
from src.data import load_data, split_data
from src.preprocessing import build_preprocessor
from src.models import get_models

df = load_data()
X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(df)

rows = []
for name, clf in get_models().items():
    pipe = Pipeline([("pre", build_preprocessor()), ("clf", clf)])
    pipe.fit(X_tr, y_tr)                      # train only
    pred = pipe.predict(X_va)                 # validation only
    proba = pipe.predict_proba(X_va)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_va, pred).ravel()
    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_va, pred),
        "precision": precision_score(y_va, pred),
        "recall": recall_score(y_va, pred),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y_va, pred),
        "roc_auc": roc_auc_score(y_va, proba),
    })

res = pd.DataFrame(rows).round(3)
print(res.to_string(index=False))

out = ROOT / "results" / "tables" / "baseline_validation.csv"
res.to_csv(out, index=False)
print("Saved:", out)