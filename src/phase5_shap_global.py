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
        sv = disease_values(expl.shap_values(Z_te))
        recon = expl.expected_value + sv.sum(axis=1)
        diff = np.abs(recon - clf.decision_function(Z_te)).max()
        print("LogReg check, max |SHAP sum - model output|:", round(diff, 8))
    else:
        expl = shap.TreeExplainer(clf)
        sv = disease_values(expl.shap_values(Z_te))

    imp = pd.Series(np.abs(sv).mean(axis=0), index=names)
    print(f"\n{name}: top 10 features by mean |SHAP|")
    print(imp.sort_values(ascending=False).head(10).round(3).to_string())

    shap.summary_plot(sv, Z_te, feature_names=names, show=False)
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "figures" / f"shap_summary_{name}.png",
                dpi=150)
    plt.close()

print("\nSaved SHAP figures.")