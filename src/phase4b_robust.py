import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from src.config import ROOT, SEED, NUMERIC, CATEGORICAL
from src.data import load_data, split_data
from src.preprocessing import build_preprocessor
from src.models import get_models
from src.noise import add_gaussian, add_missing, corrupt_categories

KEEP = ["LogisticRegression", "RandomForest", "SVM"]
VARIANTS = {"baseline": ("standard", False), "robust_scaler": ("robust", False),
            "augmented": ("standard", True), "robust_aug": ("robust", True)}
SETTINGS = [("clean", 0.0), ("gaussian", 1.0), ("missing", 0.2),
            ("missing", 0.4), ("category", 0.1), ("category", 0.2)]

df = load_data()
X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(df)
X_dev = pd.concat([X_tr, X_va]); y_dev = pd.concat([y_tr, y_va])
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
models = {k: v for k, v in get_models().items() if k in KEEP}


def make_noisy(X, kind, level, ref_std, valid, rng):
    if kind == "gaussian": return add_gaussian(X, level, ref_std, rng)
    if kind == "missing": return add_missing(X, level, rng)
    if kind == "category": return corrupt_categories(X, level, valid, rng)
    return X


recs = []
for fold, (a, b) in enumerate(cv.split(X_dev, y_dev)):
    Xa, Xb = X_dev.iloc[a], X_dev.iloc[b]
    ya, yb = y_dev.iloc[a], y_dev.iloc[b]
    ref_std = Xa[NUMERIC].std()
    valid = {c: np.sort(Xa[c].dropna().unique()) for c in CATEGORICAL}

    # augmented training set: clean + 2 noisy copies (train fold only)
    rng_aug = np.random.default_rng(SEED + 5000 + fold)
    c1 = add_missing(Xa, 0.2, rng_aug)
    c2 = corrupt_categories(add_gaussian(Xa, 0.5, ref_std, rng_aug),
                            0.1, valid, rng_aug)
    Xaug = pd.concat([Xa, c1, c2]); yaug = pd.concat([ya, ya, ya])

    # noisy test sets, made once so every model/variant sees the same ones
    tests = {}
    for si, (kind, level) in enumerate(SETTINGS):
        rng = np.random.default_rng(SEED + 1000 * fold + si)
        tests[f"{kind}_{level}"] = make_noisy(Xb, kind, level,
                                              ref_std, valid, rng)

    for mname, m in models.items():
        for vname, (scaler, aug) in VARIANTS.items():
            pipe = Pipeline([("pre", build_preprocessor(scaler)),
                             ("clf", clone(m))])
            Xf, yf = (Xaug, yaug) if aug else (Xa, ya)
            pipe.fit(Xf, yf)
            for label, Xn in tests.items():
                auc = roc_auc_score(yb, pipe.predict_proba(Xn)[:, 1])
                recs.append({"model": mname, "variant": vname,
                             "setting": label, "fold": fold, "auc": auc})

rec = pd.DataFrame(recs)
wide = rec.pivot_table(index=["model", "setting", "fold"],
                       columns="variant", values="auc")
for v in ["robust_scaler", "augmented", "robust_aug"]:
    wide[v + "_diff"] = wide[v] - wide["baseline"]

mean = wide.groupby(["model", "setting"]).mean().round(3)
std = wide.groupby(["model", "setting"])["augmented_diff"].std().round(3)
mean["aug_diff_std"] = std
cols = ["baseline", "robust_scaler", "augmented", "robust_aug"]
print("MEAN AUC:\n", mean[cols].to_string())
print("\nPAIRED DIFFERENCE vs baseline (mean):\n",
      mean[["robust_scaler_diff", "augmented_diff",
            "robust_aug_diff", "aug_diff_std"]].to_string())
mean.to_csv(ROOT / "results" / "tables" / "robust_exp2.csv")
print("Saved.")