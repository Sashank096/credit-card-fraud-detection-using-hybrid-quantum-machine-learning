from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix
)
import time

def evaluate_model(model, X_test, y_test):
    start = time.perf_counter()
    predictions = model.predict(X_test)
    duration_ms = (time.perf_counter() - start) * 1000
    scores = None
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, scores)) if scores is not None else None,
        "pr_auc": float(average_precision_score(y_test, scores)) if scores is not None else None,
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "prediction_duration_ms": duration_ms,
    }
