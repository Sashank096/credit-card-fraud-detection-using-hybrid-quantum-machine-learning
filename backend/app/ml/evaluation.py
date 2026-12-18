import time

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(model, X_test, y_test) -> dict:
    start = time.perf_counter()
    predictions = np.asarray(model.predict(X_test)).reshape(-1).astype(int)
    prediction_duration_ms = (time.perf_counter() - start) * 1000

    scores = None
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(X_test))
        if probabilities.ndim == 2 and probabilities.shape[1] > 1:
            configured_classes = getattr(model, "classes_", None)
            classes = list(configured_classes) if configured_classes is not None else [0, 1]
            if 1 in classes:
                scores = probabilities[:, classes.index(1)]
    elif hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X_test)).reshape(-1)

    labels = np.asarray(y_test).reshape(-1).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "recall": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "f1": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)) if scores is not None else None,
        "pr_auc": float(average_precision_score(labels, scores)) if scores is not None else None,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "prediction_duration_ms": prediction_duration_ms,
    }
