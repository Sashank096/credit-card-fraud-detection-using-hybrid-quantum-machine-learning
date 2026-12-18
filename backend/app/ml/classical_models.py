from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

def create_model(name: str):
    if name == "logistic_regression":
        return LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    if name == "svm":
        return SVC(kernel="rbf", C=2.0, class_weight="balanced", probability=True, random_state=42)
    raise ValueError(f"Unknown model: {name}")
