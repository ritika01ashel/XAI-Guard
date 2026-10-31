import numpy as np
from src.config import NUMERIC, CATEGORICAL


def add_gaussian(X, level, ref_std, rng):
    Xn = X.copy()
    for c in NUMERIC:
        noisy = Xn[c] + rng.normal(0, level * ref_std[c], size=len(Xn))
        Xn[c] = noisy.clip(lower=0)   # no negative measurements
    return Xn


def add_missing(X, rate, rng):
    Xn = X.astype(float)
    mask = rng.random(Xn.shape) < rate
    return Xn.mask(mask)


def corrupt_categories(X, rate, valid, rng):
    Xn = X.copy()
    for c in CATEGORICAL:
        mask = rng.random(len(Xn)) < rate
        if mask.sum() > 0:
            Xn.loc[mask, c] = rng.choice(valid[c], size=int(mask.sum()))
    return Xn