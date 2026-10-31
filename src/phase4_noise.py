import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from src.config import ROOT, SEED, NUMERIC, CATEGORICAL
from src.data import load_data, split_data
from src.preprocessing import build_preprocessor
from src.models import get_models
from src.noise import add_gaussian, add_missing, corrupt_categories

KEEP = ["LogisticRegression", "RandomForest", "SVM"]
SETTINGS = ([("clean", 0.0)]
            + [("gaussian", v) for v in (0.1, 0.25, 0.5, 1.0)]
            + [("missing", v) for v in (0.05, 0.1, 0.2, 0.4)]
            + [("category", v) for v in (0.05, 0.1, 0.2)])

df = load_data()
X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(df)
X_dev = pd.concat([X_tr, X_va])
y_dev = pd.concat([y_tr, y_va])
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
models = {k: v for k, v in get_models().items() if k in KEEP}

records = []
for fold, (a, b) in enumerate(cv.split(X_dev, y_dev)):
    Xa, Xb = X_dev.iloc[a], X_dev.iloc[b]
    ya, yb = y_dev.iloc[a], y_dev.iloc[b]
    ref_std = Xa[NUMERIC].std()
    valid = {c: np.sort(Xa[c].dropna().unique()) for c in CATEGORICAL}
    fitted = {n: Pipeline([("pre", build_preprocessor()),
                           ("clf", clone(m))]).fit(Xa, ya)
              for n, m in models.items()}
    for si, (kind, level) in enumerate(SETTINGS):
        rng = np.random.default_rng(SEED + 1000 * fold + si)
        if kind == "gaussian":
            Xn = add_gaussian(Xb, level, ref_std, rng)
        elif kind == "missing":
            Xn = add_missing(Xb, level, rng)
        elif kind == "category":
            Xn = corrupt_categories(Xb, level, valid, rng)
        else:
            Xn = Xb
        for name, pipe in fitted.items():
            records.append({
                "model": name, "noise": kind, "level": level, "fold": fold,
                "accuracy": accuracy_score(yb, pipe.predict(Xn)),
                "roc_auc": roc_auc_score(yb, pipe.predict_proba(Xn)[:, 1]),
            })

rec = pd.DataFrame(records)
agg = (rec.groupby(["noise", "level", "model"])[["accuracy", "roc_auc"]]
          .agg(["mean", "std"]).round(3))
agg.to_csv(ROOT / "results" / "tables" / "noise_exp1.csv")
print(rec.pivot_table(index=["noise", "level"], columns="model",
                      values="roc_auc").round(3))

clean = rec[rec.noise == "clean"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, kind in zip(axes, ["gaussian", "missing", "category"]):
    sub = pd.concat([clean, rec[rec.noise == kind]])
    for name in KEEP:
        g = sub[sub.model == name].groupby("level")["roc_auc"].agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o",
                    capsize=3, label=name)
    ax.set_title(kind); ax.set_xlabel("noise level"); ax.grid(alpha=0.3)
axes[0].set_ylabel("ROC-AUC (mean +/- std)"); axes[0].legend()
plt.tight_layout()
plt.savefig(ROOT / "results" / "figures" / "noise_exp1.png", dpi=150)
print("Saved table and figure.")