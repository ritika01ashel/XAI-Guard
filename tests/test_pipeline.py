import json
import numpy as np
import pandas as pd
import joblib
import pytest
from src.config import ROOT, NUMERIC, CATEGORICAL, TARGET
from src.data import load_data, split_data
from src.preprocessing import build_preprocessor
from src.noise import add_gaussian, add_missing, corrupt_categories


@pytest.fixture(scope="module")
def splits():
    return split_data(load_data())


def test_data_loads():
    df = load_data()
    assert df.shape[0] == 303
    assert set(NUMERIC + CATEGORICAL + [TARGET]).issubset(df.columns)
    assert set(df[TARGET].unique()) == {0, 1}


def test_split_has_no_overlap(splits):
    X_tr, X_va, X_te, *_ = splits
    assert len(X_tr) + len(X_va) + len(X_te) == 303
    assert not set(X_tr.index) & set(X_te.index)
    assert not set(X_tr.index) & set(X_va.index)
    assert not set(X_va.index) & set(X_te.index)


def test_target_not_in_features(splits):
    X_tr = splits[0]
    assert "num" not in X_tr.columns and TARGET not in X_tr.columns


def test_preprocessor_removes_nans(splits):
    X_tr, _, X_te, *_ = splits
    pre = build_preprocessor().fit(X_tr)
    assert not np.isnan(pre.transform(X_te)).any()


def test_preprocessor_handles_unseen_category(splits):
    X_tr, _, X_te, *_ = splits
    pre = build_preprocessor().fit(X_tr)
    bad = X_te.copy()
    bad["cp"] = 99.0
    assert pre.transform(bad).shape[0] == len(bad)


def test_noise_does_not_change_original(splits):
    X_te = splits[2]
    before = X_te.copy()
    rng = np.random.default_rng(0)
    add_gaussian(X_te, 0.5, X_te[NUMERIC].std(), rng)
    add_missing(X_te, 0.3, rng)
    valid = {c: np.sort(X_te[c].dropna().unique()) for c in CATEGORICAL}
    corrupt_categories(X_te, 0.3, valid, rng)
    pd.testing.assert_frame_equal(X_te, before)


def test_missing_rate_is_close(splits):
    X_te = splits[2]
    out = add_missing(X_te, 0.3, np.random.default_rng(1))
    rate = out.isna().to_numpy().mean()
    assert 0.2 < rate < 0.4


def test_noise_is_reproducible(splits):
    X_te = splits[2]
    a = add_missing(X_te, 0.2, np.random.default_rng(5))
    b = add_missing(X_te, 0.2, np.random.default_rng(5))
    pd.testing.assert_frame_equal(a, b)


def test_category_corruption_uses_valid_values(splits):
    X_tr, _, X_te, *_ = splits
    valid = {c: np.sort(X_tr[c].dropna().unique()) for c in CATEGORICAL}
    out = corrupt_categories(X_te, 0.5, valid, np.random.default_rng(2))
    for c in CATEGORICAL:
        assert out[c].dropna().isin(valid[c]).all()


def test_saved_pipeline_predicts_valid_probabilities(splits):
    X_te = splits[2]
    pipe = joblib.load(ROOT / "models" / "xai_guard_pipeline.joblib")
    p = pipe.predict_proba(X_te)[:, 1]
    assert p.shape == (len(X_te),)
    assert ((p >= 0) & (p <= 1)).all()


def test_pipeline_survives_missing_inputs(splits):
    X_te = splits[2]
    pipe = joblib.load(ROOT / "models" / "xai_guard_pipeline.joblib")
    noisy = add_missing(X_te, 0.4, np.random.default_rng(3))
    p = pipe.predict_proba(noisy)[:, 1]
    assert not np.isnan(p).any()


def test_metadata_matches_schema():
    meta = json.loads((ROOT / "models" / "metadata.json").read_text())
    assert meta["numeric"] == NUMERIC
    assert meta["categorical"] == CATEGORICAL
    assert "versions" in meta and "seed" in meta