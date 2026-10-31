import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from scipy.stats import spearmanr
from sklearn.pipeline import Pipeline
from src.config import ROOT, SEED, NUMERIC, CATEGORICAL
from src.data import load_data, split_data
from src.preprocessing import build_preprocessor
from src.models import get_models
from src.noise import add_gaussian, add_missing, corrupt_categories

SETTINGS = [("missing", 0.2), ("category", 0.2), ("gaussian", 1.0)]
N_DRAWS = 10
PATIENT = 62   # row label in X_te

df = load_data()
X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(df)
X_dev = pd.concat([X_tr, X_va]); y_dev = pd.concat([y_tr, y_va])
ref_std = X_dev[NUMERIC].std()
valid = {c: np.sort(X_dev[c].dropna().unique()) for c in CATEGORICAL}


def disease_values(sv):
    if isinstance(sv, list):
        sv = np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


def make_noisy(X, kind, level, rng):
    if kind == "missing":
        return add_missing(X, level, rng)
    if kind == "category":
        return corrupt_categories(X, level, valid, rng)
    return add_gaussian(X, level, ref_std, rng)


def topk(v, k=5):
    return set(np.argsort(-np.abs(v))[:k])


def save_waterfall(sv_row, base, z_row, names, path):
    exp = shap.Explanation(values=sv_row, base_values=base,
                           data=z_row, feature_names=names)
    shap.plots.waterfall(exp, max_display=10, show=False)
    fig = plt.gcf()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


rows = []
i = X_te.index.get_loc(PATIENT)
for name in ["LogisticRegression", "RandomForest"]:
    pipe = Pipeline([("pre", build_preprocessor()),
                     ("clf", get_models()[name])]).fit(X_dev, y_dev)
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    Z_dev, Z_te = pre.transform(X_dev), pre.transform(X_te)
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    if name == "LogisticRegression":
        expl = shap.LinearExplainer(clf, Z_dev)
        base = float(np.ravel(expl.expected_value)[0])
    else:
        expl = shap.TreeExplainer(clf)
        ev = np.ravel(expl.expected_value)
        base = float(ev[1] if len(ev) > 1 else ev[0])
    sv = disease_values(expl.shap_values(Z_te))
    pred = pipe.predict(X_te)

    # waterfall pair for one patient (missing 20%, first draw)
    rng = np.random.default_rng(SEED + 7000)
    Xn = make_noisy(X_te, "missing", 0.2, rng)
    Zn = pre.transform(Xn)
    svn = disease_values(expl.shap_values(Zn))
    a, b = X_te.iloc[i], Xn.iloc[i]
    changed = [c for c in X_te.columns
               if not (pd.isna(a[c]) and pd.isna(b[c])) and a[c] != b[c]]
    print(f"{name}: patient {PATIENT} raw features changed: {changed}")
    save_waterfall(sv[i], base, Z_te[i], names,
                   ROOT / "results" / "figures" / f"stab_{name}_clean.png")
    save_waterfall(svn[i], base, Zn[i], names,
                   ROOT / "results" / "figures" / f"stab_{name}_noisy.png")

    for kind, level in SETTINGS:
        sp, ov, ov_same, flips = [], [], [], []
        for d in range(N_DRAWS):
            rng = np.random.default_rng(SEED + 7000 + d)
            Xn = make_noisy(X_te, kind, level, rng)
            Zn = pre.transform(Xn)
            svn = disease_values(expl.shap_values(Zn))
            same = pipe.predict(Xn) == pred
            flips.append(1 - same.mean())
            for j in range(len(sv)):
                sp.append(spearmanr(sv[j], svn[j])[0])
                o = len(topk(sv[j]) & topk(svn[j])) / 5
                ov.append(o)
                if same[j]:
                    ov_same.append(o)
        rows.append({"model": name, "noise": f"{kind}_{level}",
                     "spearman": np.nanmean(sp), "top5_overlap": np.mean(ov),
                     "top5_overlap_if_pred_unchanged": np.mean(ov_same),
                     "flip_rate": np.mean(flips)})

res = pd.DataFrame(rows).round(3)
print(res.to_string(index=False))
res.to_csv(ROOT / "results" / "tables" / "explanation_stability.csv",
           index=False)
print("Saved.")