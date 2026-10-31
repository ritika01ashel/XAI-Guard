import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import RAW_PATH, SEED, TARGET, NUMERIC, CATEGORICAL


def load_data():
    df = pd.read_csv(RAW_PATH)
    df[TARGET] = (df["num"] > 0).astype(int)
    return df


def split_data(df):
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test