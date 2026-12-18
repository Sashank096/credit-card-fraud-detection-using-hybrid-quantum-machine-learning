from __future__ import annotations

import logging
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from app.config import (
    ARTIFACT_DIR,
    DATASET_PATH,
    MAX_UPLOAD_MB,
    SAMPLE_DATASET_PATH,
    SEED,
)
from app.ml.classical_models import create_model
from app.ml.evaluation import evaluate_model
from app.ml.feature_reduction import (
    fit_quantum_reduction,
    transform_quantum_features,
)
from app.ml.preprocessing import (
    FEATURE_COLUMNS,
    dataset_summary,
    dataset_fingerprint,
    split_dataset,
    transform_features,
    validate_dataset,
)
from app.ml.quantum_model import build_vqc
from app.schemas import AVAILABLE_MODELS, DatasetSummary, PredictionRequest, TrainRequest

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("fraud_api")


def _cors_origins() -> list[str]:
    configured = os.getenv("CORS_ORIGINS", "http://localhost:3000")
    return [origin.strip() for origin in configured.split(",") if origin.strip()]


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Dataset, model-training, evaluation, and experimental prediction API.",
    version="1.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

STATE = {
    "dataset": None,
    "dataset_filename": None,
    "dataset_fingerprint": None,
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
STATE_LOCK = threading.RLock()
TRAINING_LOCK = threading.Lock()


def _load_dataset() -> pd.DataFrame | None:
    with STATE_LOCK:
        if STATE["dataset"] is not None:
            return STATE["dataset"]

    dataset_path = (
        DATASET_PATH if DATASET_PATH.is_file() else SAMPLE_DATASET_PATH
    )
    if not dataset_path.is_file():
        return None

    try:
        dataset = pd.read_csv(dataset_path)
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        logger.exception("Could not read the configured dataset")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The dataset file could not be read as a valid CSV.",
        ) from exc

    errors = validate_dataset(dataset)
    if errors:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The dataset file is invalid: " + "; ".join(errors),
        )
    with STATE_LOCK:
        STATE["dataset"] = dataset
        STATE["dataset_filename"] = dataset_path.name
        STATE["dataset_fingerprint"] = dataset_fingerprint(dataset)
    if dataset_path == SAMPLE_DATASET_PATH:
        logger.info(
            "Loaded bundled synthetic sample dataset: %s (%d rows)",
            dataset_path.name,
            len(dataset),
        )
    return dataset


def _save_joblib(value, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}-",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(fd)
    try:
        joblib.dump(value, temporary_name)
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _save_manifest(manifest: dict) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    destination = ARTIFACT_DIR / "manifest.json"
    fd, temporary_name = tempfile.mkstemp(
        prefix=".manifest-",
        suffix=".tmp",
        dir=ARTIFACT_DIR,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as target:
            json.dump(manifest, target, allow_nan=False, separators=(",", ":"))
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _restore_artifacts(dataset: pd.DataFrame) -> None:
    with STATE_LOCK:
        if STATE["results"] or STATE["training_status"] != "idle":
            return
        fingerprint = STATE["dataset_fingerprint"] or dataset_fingerprint(dataset)
    manifest_path = ARTIFACT_DIR / "manifest.json"
    if not manifest_path.is_file():
        return
    try:
        with manifest_path.open("r", encoding="utf-8") as source:
            manifest = json.load(source)
        if manifest.get("dataset_fingerprint") != fingerprint:
            return
        restored_models: dict[str, dict] = {}
        restored_results: dict[str, dict] = {}
        restore_errors: dict[str, str] = {}
        for model_name in manifest.get("models", []):
            if model_name not in AVAILABLE_MODELS:
                logger.warning("Ignoring unknown model id in local artifact manifest")
                continue
            model_path = ARTIFACT_DIR / f"{model_name}.joblib"
            try:
                bundle = joblib.load(model_path)
                if bundle.get("dataset_fingerprint") != fingerprint:
                    continue
                restored_models[model_name] = bundle
                restored_results[model_name] = manifest["results"][model_name]
            except Exception:
                logger.exception("Could not restore saved model %s", model_name)
                restore_errors[model_name] = "Saved model could not be loaded; retrain it."
        with STATE_LOCK:
            STATE["models"] = restored_models
            STATE["results"] = restored_results
            STATE["test_summary"] = manifest.get("test_summary")
            STATE["model_errors"] = {
                **manifest.get("model_errors", {}),
                **restore_errors,
            }
            STATE["quantum"] = manifest.get("quantum", {})
            STATE["training_status"] = (
                "completed_with_errors"
                if STATE["model_errors"]
                else manifest.get("training_status", "completed")
            )
    except (OSError, ValueError, KeyError, TypeError):
        logger.exception("Saved model manifest could not be restored")
        with STATE_LOCK:
            STATE["training_status"] = "completed_with_errors"
            STATE["model_errors"] = {
                "artifacts": "Saved model metadata is invalid; retrain the models."
            }


def _safe_error(exc: Exception) -> str:
    message = str(exc).replace(str(Path.cwd()), "[workspace]")
    return message[:500] or exc.__class__.__name__


def _sample_quantum_training_set(
    X: np.ndarray,
    y: pd.Series,
    requested_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    labels = y.to_numpy(dtype=int)
    classes = np.unique(labels)
    if len(classes) != 2:
        raise ValueError("VQC training requires both legitimate and fraud samples")

    sample_size = min(requested_size, len(labels))
    if sample_size < 2:
        raise ValueError("VQC needs at least one training sample from each class")
    rng = np.random.default_rng(SEED)
    selected: list[int] = []
    class_indices = {label: np.flatnonzero(labels == label) for label in classes}
    positive_count = int(round(sample_size * len(class_indices[1]) / len(labels)))
    positive_count = min(max(positive_count, 1), sample_size - 1)
    negative_count = sample_size - positive_count
    if positive_count > len(class_indices[1]) or negative_count > len(class_indices[0]):
        raise ValueError(
            "The requested VQC subset is too small to represent both classes; "
            "increase the subset size or provide more minority-class samples."
        )
    selected.extend(
        rng.choice(class_indices[0], size=negative_count, replace=False).tolist()
    )
    selected.extend(
        rng.choice(class_indices[1], size=positive_count, replace=False).tolist()
    )
    selected_indices = np.asarray(selected, dtype=int)
    rng.shuffle(selected_indices)
    return X[selected_indices], labels[selected_indices]


def _train(payload: TrainRequest) -> None:
    successful_results: dict[str, dict] = {}
    trained_models: dict[str, dict] = {}
    model_errors: dict[str, str] = {}
    phase = "loading dataset"
    try:
        dataset = _load_dataset()
        if dataset is None:
            raise ValueError("Upload a validated dataset before training")

        phase = "preprocessing"
        X_train, X_test, y_train, y_test, preprocessor = split_dataset(
            dataset,
            test_size=payload.test_size,
            seed=SEED,
        )
        test_summary = {
            "training_samples": len(X_train),
            "test_samples": len(X_test),
            "training_fraud_samples": int(y_train.sum()),
            "test_fraud_samples": int(y_test.sum()),
            "test_size": payload.test_size,
            "seed": SEED,
        }
        with STATE_LOCK:
            fingerprint = STATE["dataset_fingerprint"]
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        _save_joblib(preprocessor, ARTIFACT_DIR / "preprocessor.joblib")

        for model_name in payload.models:
            with STATE_LOCK:
                STATE["current_model"] = model_name
            try:
                phase = f"training {model_name}"
                started = time.perf_counter()
                estimator = create_model(model_name)
                estimator.fit(X_train, y_train)
                training_duration_ms = (time.perf_counter() - started) * 1000
                metrics = evaluate_model(estimator, X_test, y_test)
                metrics.update(
                    {
                        "model": model_name,
                        "training_duration_ms": training_duration_ms,
                        "training_samples": len(X_train),
                        "evaluation_samples": len(X_test),
                        "test_fraud_samples": int(y_test.sum()),
                        "test_size": payload.test_size,
                        "seed": SEED,
                    }
                )
                bundle = {
                    "model": estimator,
                    "preprocessor": preprocessor,
                    "model_name": model_name,
                    "feature_columns": FEATURE_COLUMNS,
                    "dataset_fingerprint": fingerprint,
                }
                _save_joblib(bundle, ARTIFACT_DIR / f"{model_name}.joblib")
                metrics["artifact_saved"] = True
                successful_results[model_name] = metrics
                trained_models[model_name] = bundle
            except Exception as exc:
                logger.exception("Training failed for model %s", model_name)
                model_errors[model_name] = _safe_error(exc)

        if payload.quantum:
            with STATE_LOCK:
                STATE["current_model"] = "vqc"
            try:
                phase = "reducing quantum features"
                feature_names, pca, angle_scaler, quantum_train = fit_quantum_reduction(
                    X_train,
                    y_train,
                    n_features=4,
                    seed=SEED,
                )
                quantum_test = transform_quantum_features(
                    X_test,
                    feature_names,
                    pca,
                    angle_scaler,
                )
                sampled_train, sampled_labels = _sample_quantum_training_set(
                    quantum_train,
                    y_train,
                    payload.quantum_training_samples,
                )
                phase = "constructing VQC"
                classifier, build_error = build_vqc(
                    n_qubits=4,
                    max_iterations=payload.quantum_max_iterations,
                    seed=SEED,
                )
                if build_error:
                    raise RuntimeError(build_error)
                if classifier is None:
                    raise RuntimeError("The VQC could not be initialized")

                with STATE_LOCK:
                    STATE["quantum"] = {
                        "qubits": 4,
                        "feature_map": "ZZFeatureMap",
                        "ansatz": "RealAmplitudes",
                        "optimizer": "COBYLA",
                        "simulator": "Qiskit Aer SamplerV2",
                        "status": "running",
                    }
                phase = "training VQC"
                started = time.perf_counter()
                classifier.fit(sampled_train, sampled_labels)
                training_duration_ms = (time.perf_counter() - started) * 1000
                metrics = evaluate_model(classifier, quantum_test, y_test)
                metrics.update(
                    {
                        "model": "vqc",
                        "training_duration_ms": training_duration_ms,
                        "training_samples": len(sampled_train),
                        "evaluation_samples": len(quantum_test),
                        "test_fraud_samples": int(y_test.sum()),
                        "test_size": payload.test_size,
                        "seed": SEED,
                        "features": feature_names,
                    }
                )
                bundle = {
                    "model": classifier,
                    "preprocessor": preprocessor,
                    "pca": pca,
                    "angle_scaler": angle_scaler,
                    "quantum_feature_names": feature_names,
                    "model_name": "vqc",
                    "feature_columns": FEATURE_COLUMNS,
                    "dataset_fingerprint": fingerprint,
                }
                try:
                    _save_joblib(bundle, ARTIFACT_DIR / "vqc.joblib")
                except Exception:
                    logger.exception("VQC trained but could not be serialized")
                    metrics["artifact_saved"] = False
                else:
                    metrics["artifact_saved"] = True
                successful_results["vqc"] = metrics
                trained_models["vqc"] = bundle
                with STATE_LOCK:
                    STATE["quantum"] = {
                        "qubits": 4,
                        "feature_map": "ZZFeatureMap",
                        "ansatz": "RealAmplitudes",
                        "optimizer": "COBYLA",
                        "simulator": "Qiskit Aer SamplerV2",
                        "training_samples": len(sampled_train),
                        "test_samples": len(quantum_test),
                        "max_iterations": payload.quantum_max_iterations,
                        "features": feature_names,
                        "status": "completed",
                    }
            except Exception as exc:
                logger.exception("VQC training failed")
                model_errors["vqc"] = _safe_error(exc)
                with STATE_LOCK:
                    STATE["quantum"] = {
                        "qubits": 4,
                        "feature_map": "ZZFeatureMap",
                        "ansatz": "RealAmplitudes",
                        "optimizer": "COBYLA",
                        "simulator": "Qiskit Aer SamplerV2",
                        "status": "failed",
                        "error": model_errors["vqc"],
                    }

        with STATE_LOCK:
            STATE["models"] = trained_models
            STATE["results"] = successful_results
            STATE["model_errors"] = model_errors
            STATE["test_summary"] = test_summary
            STATE["training_status"] = (
                "failed"
                if not successful_results
                else "completed_with_errors"
                if model_errors
                else "completed"
            )
            STATE["training_completed_at"] = time.time()
            STATE["current_model"] = None
        try:
            _save_manifest(
                {
                    "dataset_fingerprint": fingerprint,
                    "models": [
                        model_name
                        for model_name, metrics in successful_results.items()
                        if metrics.get("artifact_saved", True)
                    ],
                    "results": successful_results,
                    "model_errors": model_errors,
                    "quantum": STATE["quantum"],
                    "test_summary": test_summary,
                    "training_status": STATE["training_status"],
                }
            )
        except Exception:
            logger.exception("Training completed but model metadata could not be saved")
            with STATE_LOCK:
                STATE["model_errors"]["artifacts"] = (
                    "Models trained, but their results could not be persisted."
                )
                STATE["training_status"] = "completed_with_errors"
    except Exception as exc:
        logger.exception("Training job failed during %s", phase)
        with STATE_LOCK:
            STATE["training_status"] = "failed"
            STATE["training_error"] = f"Training failed during {phase}: {_safe_error(exc)}"
            STATE["training_completed_at"] = time.time()
            STATE["current_model"] = None
    finally:
        TRAINING_LOCK.release()


@app.get("/api/health")
def health():
    with STATE_LOCK:
        return {
            "status": "ok",
            "dataset_loaded": STATE["dataset"] is not None,
            "training_status": STATE["training_status"],
        }


@app.get("/api/dataset/status", response_model=DatasetSummary)
def dataset_status():
    dataset = _load_dataset()
    if dataset is None:
        return DatasetSummary(available=False)
    with STATE_LOCK:
        filename = STATE["dataset_filename"] or DATASET_PATH.name
    return DatasetSummary(**dataset_summary(dataset, filename=filename))


@app.post("/api/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)):
    filename = Path((file.filename or "").replace("\\", "/")).name
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted")
    if not TRAINING_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Dataset cannot be replaced while training is running")

    temporary_path: str | None = None
    try:
        DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_path = tempfile.mkstemp(
            prefix=".dataset-upload-",
            suffix=".csv",
            dir=DATASET_PATH.parent,
        )
        total_bytes = 0
        maximum_bytes = MAX_UPLOAD_MB * 1024 * 1024
        with os.fdopen(fd, "wb") as target:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > maximum_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds the {MAX_UPLOAD_MB} MB upload limit",
                    )
                target.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        try:
            dataset = pd.read_csv(temporary_path)
        except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise HTTPException(status_code=400, detail="Unable to parse uploaded file as CSV") from exc

        errors = validate_dataset(dataset)
        if errors:
            raise HTTPException(
                status_code=422,
                detail="Dataset validation failed: " + "; ".join(errors),
            )

        os.replace(temporary_path, DATASET_PATH)
        temporary_path = None
        with STATE_LOCK:
            STATE["dataset"] = dataset
            STATE["dataset_filename"] = filename
            STATE["dataset_fingerprint"] = dataset_fingerprint(dataset)
            STATE["results"] = {}
            STATE["models"] = {}
            STATE["model_errors"] = {}
            STATE["test_summary"] = None
            STATE["training_error"] = None
            STATE["training_status"] = "idle"
            STATE["quantum"] = {}
        logger.info("Validated dataset uploaded: %s (%d rows)", filename, len(dataset))
        return {
            "uploaded": True,
            "summary": dataset_summary(dataset, filename=filename),
        }
    except HTTPException:
        raise
    except OSError as exc:
        logger.exception("Dataset upload could not be stored")
        raise HTTPException(status_code=500, detail="The validated dataset could not be stored") from exc
    finally:
        await file.close()
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
        TRAINING_LOCK.release()


@app.get("/api/dataset/summary")
def dataset_summary_endpoint():
    dataset = _load_dataset()
    if dataset is None:
        raise HTTPException(status_code=404, detail="No validated dataset is loaded")
    with STATE_LOCK:
        filename = STATE["dataset_filename"] or DATASET_PATH.name
    statistics = dataset.describe(include="number").round(6)
    statistics = statistics.where(pd.notna(statistics), None)
    return {
        "summary": dataset_summary(dataset, filename=filename),
        "preview": dataset.head(10).astype(object).where(pd.notna(dataset.head(10)), None).to_dict(orient="records"),
        "statistics": statistics.to_dict(),
    }


@app.post("/api/models/train", status_code=status.HTTP_202_ACCEPTED)
def start_training(payload: TrainRequest):
    dataset = _load_dataset()
    if dataset is None:
        raise HTTPException(status_code=404, detail="No validated dataset is loaded")
    if not TRAINING_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Training is already running")

    with STATE_LOCK:
        STATE["training_status"] = "running"
        STATE["training_error"] = None
        STATE["model_errors"] = {}
        STATE["current_model"] = "preparing"
        STATE["training_started_at"] = time.time()
        STATE["training_completed_at"] = None
        STATE["results"] = {}
        STATE["models"] = {}
        STATE["test_summary"] = None
        STATE["quantum"] = {}
    try:
        worker = threading.Thread(target=_train, args=(payload,), daemon=True)
        worker.start()
    except RuntimeError as exc:
        TRAINING_LOCK.release()
        with STATE_LOCK:
            STATE["training_status"] = "failed"
            STATE["training_error"] = "Training worker could not be started"
        logger.exception("Could not start training worker")
        raise HTTPException(status_code=503, detail="Training worker could not be started") from exc
    return {"started": True, "status": "running"}


@app.get("/api/models/status")
def model_status():
    dataset = _load_dataset()
    if dataset is not None:
        _restore_artifacts(dataset)
    with STATE_LOCK:
        return {
            "status": STATE["training_status"],
            "error": STATE["training_error"],
            "model_errors": STATE["model_errors"],
            "current_model": STATE["current_model"],
            "started_at": STATE["training_started_at"],
            "completed_at": STATE["training_completed_at"],
            "available_models": list(STATE["results"].keys()),
        }


@app.get("/api/models/results")
def model_results():
    dataset = _load_dataset()
    if dataset is not None:
        _restore_artifacts(dataset)
    with STATE_LOCK:
        if not STATE["results"]:
            raise HTTPException(
                status_code=404,
                detail="No model evaluation results are available",
            )
        return {
            "results": STATE["results"],
            "errors": STATE["model_errors"],
            "test_summary": STATE["test_summary"],
        }


@app.post("/api/predict")
def predict(payload: PredictionRequest):
    dataset = _load_dataset()
    if dataset is not None:
        _restore_artifacts(dataset)
    with STATE_LOCK:
        bundle = STATE["models"].get(payload.model)
    if bundle is None:
        raise HTTPException(status_code=404, detail="Selected model is not trained in this server session")

    missing = [column for column in FEATURE_COLUMNS if column not in payload.features]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required features: {', '.join(missing)}",
        )
    if "Class" in payload.features:
        raise HTTPException(
            status_code=422,
            detail="Class is the target and must not be included as an input feature",
        )
    unknown = sorted(set(payload.features) - set(FEATURE_COLUMNS))
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown feature(s): {', '.join(unknown)}",
        )

    try:
        raw_features = pd.DataFrame(
            [{column: payload.features[column] for column in FEATURE_COLUMNS}],
            columns=FEATURE_COLUMNS,
        )
        transformed = transform_features(raw_features, bundle["preprocessor"])
        model_input = transformed
        if payload.model == "vqc":
            reduced = transform_quantum_features(
                transformed,
                bundle["quantum_feature_names"],
                bundle["pca"],
                bundle["angle_scaler"],
            )
            model_input = reduced

        estimator = bundle["model"]
        prediction = int(np.asarray(estimator.predict(model_input)).reshape(-1)[0])
        score = None
        score_type = None
        if hasattr(estimator, "predict_proba"):
            probabilities = np.asarray(estimator.predict_proba(model_input))
            configured_classes = getattr(estimator, "classes_", None)
            classes = list(configured_classes) if configured_classes is not None else [0, 1]
            if probabilities.ndim == 2 and 1 in classes:
                score = float(probabilities[0, classes.index(1)])
                score_type = "fraud_probability"
        elif hasattr(estimator, "decision_function"):
            decision = np.asarray(estimator.decision_function(model_input)).reshape(-1)
            score = float(decision[0])
            score_type = "decision_function"
        return {
            "prediction": prediction,
            "label": "potential_fraud" if prediction == 1 else "likely_legitimate",
            "score": score,
            "score_type": score_type,
            "experimental": True,
            "warning": "Experimental model output; not a banking authorization decision.",
        }
    except (TypeError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=f"Prediction input is invalid: {_safe_error(exc)}") from exc
    except Exception as exc:
        logger.exception("Prediction failed for model %s", payload.model)
        raise HTTPException(status_code=500, detail="Prediction could not be completed") from exc


@app.get("/api/quantum/info")
def quantum_info():
    with STATE_LOCK:
        info = dict(STATE["quantum"])
    if not info:
        return {
            "qubits": 4,
            "feature_map": "ZZFeatureMap",
            "ansatz": "RealAmplitudes",
            "optimizer": "COBYLA",
            "simulator": "Qiskit Aer SamplerV2",
            "status": "not_trained",
        }
    return info


@app.get("/api/quantum/circuit")
def quantum_circuit():
    try:
        from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap

        feature_map = ZZFeatureMap(4, reps=1, entanglement="linear")
        ansatz = RealAmplitudes(4, reps=2, entanglement="linear")
        circuit = feature_map.compose(ansatz)
    except ImportError as exc:
        logger.exception("Qiskit is unavailable for circuit construction")
        raise HTTPException(status_code=503, detail="Qiskit circuit tools are unavailable") from exc
    return {
        "qubits": 4,
        "depth": circuit.depth(),
        "parameters": circuit.num_parameters,
        "description": str(circuit),
    }
