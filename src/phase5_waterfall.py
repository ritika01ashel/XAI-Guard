import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.pipeline import Pipeline
from src.config import ROOT
from src.data import load_data, split_data
from src.preprocessing import build_preprocessor
from src.models import get_models

df = load_data()
X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(df)
X_dev = pd.concat([X_tr, X_va])
y_dev = pd.concat([y_tr, y_va])


def disease_values(sv):
    if isinstance(sv, list):
        sv = np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


for name in ["LogisticRegression", "RandomForest"]:
    pipe = Pipeline([("pre", build_preprocessor()),
                     ("clf", get_models()[name])]).fit(X_dev, y_dev)
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    Z_dev, Z_te = pre.transform(X_dev), pre.transform(X_te)
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]

    if name == "LogisticRegression":
        expl = shap.LinearExplainer(clf, Z_dev)
        base = float(np.ravel(expl.expected_value)[0])
        unit = "log-odds"
    else:
        expl = shap.TreeExplainer(clf)
        ev = np.ravel(expl.expected_value)
        base = float(ev[1] if len(ev) > 1 else ev[0])
        unit = "probability"
    sv = disease_values(expl.shap_values(Z_te))

    # pick 3 test patients by predicted risk: highest, middle, lowest
    proba = pipe.predict_proba(X_te)[:, 1]
    order = np.argsort(proba)
    picks = {"low": order[0], "mid": order[len(order) // 2],
             "high": order[-1]}

    for tag, i in picks.items():
        exp = shap.Explanation(values=sv[i], base_values=base,
                               data=Z_te[i], feature_names=names)
        shap.plots.waterfall(exp, max_display=10, show=False)
        fig = plt.gcf()
        fig.savefig(ROOT / "results" / "figures"
                    / f"waterfall_{name}_{tag}.png",
                    dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"{name} [{tag}] test row {X_te.index[i]}: "
              f"predicted score {proba[i]:.3f}, "
              f"true label {y_te.iloc[i]}, units: {unit}")

print("Saved waterfall figures.")