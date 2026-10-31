import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from src.config import ROOT, SEED
from src.data import load_data, split_data
from src.preprocessing import build_preprocessor
from src.models import get_models

df = load_data()
X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(df)
X_dev = pd.concat([X_tr, X_va])
y_dev = pd.concat([y_tr, y_va])

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
scoring = {
    "accuracy": "accuracy",
    "recall": "recall",
    "specificity": make_scorer(recall_score, pos_label=0),
    "f1": "f1",
    "roc_auc": "roc_auc",
}

rows = []
for name, clf in get_models().items():
    pipe = Pipeline([("pre", build_preprocessor()), ("clf", clf)])
    s = cross_validate(pipe, X_dev, y_dev, cv=cv, scoring=scoring)
    row = {"model": name}
    for k in scoring:
        v = s[f"test_{k}"]
        row[k] = f"{v.mean():.3f} +/- {v.std():.3f}"
    rows.append(row)

res = pd.DataFrame(rows)
print(res.to_string(index=False))
out = ROOT / "results" / "tables" / "baseline_cv.csv"
res.to_csv(out, index=False)
print("Saved:", out)