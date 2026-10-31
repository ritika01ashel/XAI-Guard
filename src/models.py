from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from src.config import SEED


def get_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=SEED),
        "DecisionTree": DecisionTreeClassifier(max_depth=4, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=SEED),
        "SVM": SVC(probability=True, random_state=SEED),
        "GradientBoosting": GradientBoostingClassifier(random_state=SEED),
    }