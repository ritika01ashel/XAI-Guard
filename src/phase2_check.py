import numpy as np
from src.data import load_data, split_data
from src.preprocessing import build_preprocessor

df = load_data()
X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(df)
print("Train/Val/Test:", len(X_tr), len(X_va), len(X_te))
print("Disease rate:", round(y_tr.mean(), 3),
      round(y_va.mean(), 3), round(y_te.mean(), 3))
print("Index overlap:", len(set(X_tr.index) & set(X_te.index)),
      len(set(X_tr.index) & set(X_va.index)),
      len(set(X_va.index) & set(X_te.index)))

pre = build_preprocessor()
Z_tr = pre.fit_transform(X_tr)   # fit on TRAIN only
Z_te = pre.transform(X_te)       # reuse, never refit
print("Transformed shapes:", Z_tr.shape, Z_te.shape)
print("NaNs left:", int(np.isnan(Z_tr).sum()), int(np.isnan(Z_te).sum()))