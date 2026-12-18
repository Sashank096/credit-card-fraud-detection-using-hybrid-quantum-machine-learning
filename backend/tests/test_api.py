import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import main
from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolate_backend_state(monkeypatch, tmp_path):
    if main.TRAINING_LOCK.locked():
        pytest.fail("A previous test left a training job running")
    monkeypatch.setattr(main, "DATASET_PATH", tmp_path / "data" / "creditcard.csv")
    monkeypatch.setattr(
        main,
        "SAMPLE_DATASET_PATH",
        tmp_path / "sample_data" / "sample_creditcard_100.csv",
    )
    monkeypatch.setattr(main, "ARTIFACT_DIR", tmp_path / "artifacts")
    with main.STATE_LOCK:
        main.STATE.update(
            {
                "dataset": None,
                "dataset_filename": None,
                "training_status": "idle",
                "training_error": None,
                "model_errors": {},
                "current_model": None,
                "training_started_at": None,
                "training_completed_at": None,
                "results": {},
                "models": {},
                "quantum": {},
                "test_summary": None,
            }
        )


def make_dataset(rows=120, fraud=20):
    rng = np.random.default_rng(7)
    values = rng.normal(size=(rows, 30))
    labels = np.zeros(rows, dtype=int)
    labels[-fraud:] = 1
    values[-fraud:] += 0.75
    columns = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    frame = pd.DataFrame(values, columns=columns)
    frame["Class"] = labels
    return frame


def upload_dataset(frame=None):
    frame = frame if frame is not None else make_dataset()
    return client.post(
        "/api/dataset/upload",
        files={
            "file": (
                "creditcard.csv",
                frame.to_csv(index=False).encode("utf-8"),
                "text/csv",
            )
        },
    )


def wait_for_training(timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = client.get("/api/models/status").json()
        if result["status"] != "running":
            return result
        time.sleep(0.05)
    pytest.fail("Training did not finish before the test timeout")


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_unloaded_dataset_status():
    response = client.get("/api/dataset/status")
    assert response.status_code == 200
    assert response.json()["available"] is False


def test_bundled_sample_is_available_for_training_without_upload(monkeypatch):
    sample_path = (
        Path(__file__).resolve().parents[1]
        / "sample_data"
        / "sample_creditcard_100.csv"
    )
    monkeypatch.setattr(main, "SAMPLE_DATASET_PATH", sample_path)

    dataset_status = client.get("/api/dataset/status")
    assert dataset_status.status_code == 200
    assert dataset_status.json()["available"] is True
    assert dataset_status.json()["filename"] == "sample_creditcard_100.csv"
    assert dataset_status.json()["rows"] == 100
    assert dataset_status.json()["legitimate"] == 90
    assert dataset_status.json()["fraud"] == 10

    response = client.post(
        "/api/models/train",
        json={"models": ["logistic_regression"]},
    )
    assert response.status_code == 202
    assert wait_for_training()["status"] == "completed"


def test_upload_validation_and_summary():
    bad = client.post(
        "/api/dataset/upload",
        files={"file": ("not-csv.txt", b"nope", "text/plain")},
    )
    assert bad.status_code == 400

    invalid = pd.DataFrame({"Amount": [1] * 30, "Class": [0] * 29 + [1]})
    response = upload_dataset(invalid)
    assert response.status_code == 422
    assert client.get("/api/dataset/status").json()["available"] is False

    uploaded = upload_dataset()
    assert uploaded.status_code == 200
    assert uploaded.json()["summary"]["rows"] == 120
    assert uploaded.json()["summary"]["fraud"] == 20
    assert upload_dataset(invalid).status_code == 422
    assert client.get("/api/dataset/status").json()["rows"] == 120
    summary = client.get("/api/dataset/summary")
    assert summary.status_code == 200
    assert len(summary.json()["preview"]) == 10
    assert "Class" in summary.json()["statistics"]


def test_training_comparison_and_prediction_end_to_end():
    frame = make_dataset()
    assert upload_dataset(frame).status_code == 200

    response = client.post(
        "/api/models/train",
        json={
            "models": ["logistic_regression"],
            "quantum": True,
            "quantum_training_samples": 20,
            "quantum_max_iterations": 1,
        },
    )
    assert response.status_code == 202
    status_result = wait_for_training()
    assert status_result["status"] in {"completed", "completed_with_errors"}
    assert "logistic_regression" in status_result["available_models"]
    assert "vqc" in status_result["available_models"]

    results = client.get("/api/models/results").json()
    classical = results["results"]["logistic_regression"]
    quantum = results["results"]["vqc"]
    assert classical["evaluation_samples"] == quantum["evaluation_samples"]
    assert 0 <= classical["recall"] <= 1
    assert len(classical["confusion_matrix"]) == 2
    assert quantum["training_samples"] == 20
    assert 0 <= quantum["roc_auc"] <= 1
    assert 0 <= quantum["pr_auc"] <= 1

    request_features = {
        column: float(frame.iloc[0][column])
        for column in main.FEATURE_COLUMNS
    }
    prediction = client.post(
        "/api/predict",
        json={"model": "logistic_regression", "features": request_features},
    )
    assert prediction.status_code == 200
    assert prediction.json()["prediction"] in {0, 1}
    assert prediction.json()["experimental"] is True

    quantum_prediction = client.post(
        "/api/predict",
        json={"model": "vqc", "features": request_features},
    )
    assert quantum_prediction.status_code == 200
    assert quantum_prediction.json()["prediction"] in {0, 1}

    with main.STATE_LOCK:
        main.STATE["models"] = {}
        main.STATE["results"] = {}
        main.STATE["training_status"] = "idle"
    restored_status = client.get("/api/models/status").json()
    assert "logistic_regression" in restored_status["available_models"]
    restored_prediction = client.post(
        "/api/predict",
        json={"model": "logistic_regression", "features": request_features},
    )
    assert restored_prediction.status_code == 200


def test_prediction_rejects_target_as_input():
    assert upload_dataset().status_code == 200
    assert client.post(
        "/api/models/train",
        json={"models": ["logistic_regression"]},
    ).status_code == 202
    assert wait_for_training()["status"] == "completed"
    features = {column: 0.0 for column in main.FEATURE_COLUMNS}
    features["Class"] = 0.0
    response = client.post(
        "/api/predict",
        json={"model": "logistic_regression", "features": features},
    )
    assert response.status_code == 422


def test_training_request_rejects_unknown_model():
    response = client.post(
        "/api/models/train",
        json={"models": ["made_up_model"]},
    )
    assert response.status_code == 422


def test_quantum_subset_samples_both_classes_reproducibly():
    X = np.arange(400, dtype=float).reshape(100, 4)
    labels = pd.Series([0] * 90 + [1] * 10)
    first_X, first_y = main._sample_quantum_training_set(X, labels, 20)
    second_X, second_y = main._sample_quantum_training_set(X, labels, 20)
    assert set(first_y) == {0, 1}
    assert len(first_y) == 20
    assert np.array_equal(first_X, second_X)
    assert np.array_equal(first_y, second_y)
