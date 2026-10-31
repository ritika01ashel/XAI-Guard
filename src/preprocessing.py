from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler
from src.config import NUMERIC, CATEGORICAL


def build_preprocessor(scaler="standard"):
    sc = RobustScaler() if scaler == "robust" else StandardScaler()
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", sc)])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore",
                                             sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC),
                              ("cat", cat, CATEGORICAL)])