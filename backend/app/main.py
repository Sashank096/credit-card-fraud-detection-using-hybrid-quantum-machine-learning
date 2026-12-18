import os
import time
import threading
from pathlib import Path

import pandas as pd
import joblib
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import DATASET_PATH, ARTIFACT_DIR, SEED, MAX_UPLOAD_MB
from app.schemas import DatasetSummary, TrainRequest, PredictionRequest
from app.ml.preprocessing import validate_dataset, split_dataset, dataset_summary
from app.ml.classical_models import create_model
from app.ml.evaluation import evaluate_model
from app.ml.feature_reduction import select_quantum_features, transform_quantum_features
from app.ml.quantum_model import build_vqc

app = FastAPI(title="Credit Card Fraud Detection API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE = {
    "dataset": None,
    "training_status": "idle",
    "training_error": None,
    "training_started_at": None,
    "training_completed_at": None,
    "results": {},
    "models": {},
    "quantum": {},
    "scaler": None,
    "pca": None,
    "quantum_feature_names": None,
}

@app.get("/api/health")
def health():
    return {"status": "ok", "dataset_loaded": STATE["dataset"] is not None, "training_status": STATE["training_status"]}

@app.get("/api/dataset/status", response_model=DatasetSummary)
def dataset_status():
    if DATASET_PATH.exists() and STATE["dataset"] is None:
        try:
            STATE["dataset"] = pd.read_csv(DATASET_PATH)
        except Exception:
            STATE["dataset"] = None
    if STATE["dataset"] is None:
        return DatasetSummary(available=False)
    return DatasetSummary(**dataset_summary(STATE["dataset"]))

@app.post("/api/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted")
    content = await file.read()
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB} MB")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    try:
        DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        DATASET_PATH.write_bytes(content)
        df = pd.read_csv(DATASET_PATH)
        errors = validate_dataset(df)
        if errors:
            DATASET_PATH.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail="; ".join(errors))
        STATE["dataset"] = df
        return {"uploaded": True, "summary": dataset_summary(df)}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV: {exc}") from exc

@app.get("/api/dataset/summary")
def dataset_summary_endpoint():
    if STATE["dataset"] is None:
        raise HTTPException(status_code=404, detail="No validated dataset is loaded")
    df = STATE["dataset"]
    numeric = df.describe(include="number").round(6).fillna(0)
    preview = df.head(10).fillna("").to_dict(orient="records")
    return {
        "summary": dataset_summary(df),
        "preview": preview,
        "statistics": numeric.to_dict(),
    }

def run_training(payload: TrainRequest):
    STATE["training_status"] = "running"
    STATE["training_error"] = None
    STATE["training_started_at"] = time.time()
    try:
        df = STATE["dataset"]
        if df is None:
            raise RuntimeError("Upload a validated dataset before training")
        X_train, X_test, y_train, y_test, scaler = split_dataset(df, seed=SEED)
        STATE["scaler"] = scaler
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, ARTIFACT_DIR / "scaler.joblib")
        results = {}
        for name in payload.models:
            start = time.perf_counter()
            model = create_model(name)
            model.fit(X_train, y_train)
            training_ms = (time.perf_counter() - start) * 1000
            metrics = evaluate_model(model, X_test, y_test)
            metrics["training_duration_ms"] = training_ms
            metrics["model"] = name
            metrics["evaluation_samples"] = len(X_test)
            results[name] = metrics
            STATE["models"][name] = model
            joblib.dump(model, ARTIFACT_DIR / f"{name}.joblib")

        if payload.quantum:
            names, pca, Xq_train = select_quantum_features(X_train, y_train, 4)
            STATE["pca"] = pca
            STATE["quantum_feature_names"] = names
            Xq_test = transform_quantum_features(X_test, names, pca)
            train_count = min(payload.quantum_training_samples, len(Xq_train))
            Xq_train = Xq_train[:train_count]
            yq_train = y_train.iloc[:train_count]
            vqc, error = build_vqc(4, payload.quantum_max_iterations)
            if error:
                raise RuntimeError(error)
            start = time.perf_counter()
            vqc.fit(Xq_train, yq_train)
            training_ms = (time.perf_counter() - start) * 1000
            metrics = evaluate_model(vqc, Xq_test, y_test)
            metrics["training_duration_ms"] = training_ms
            metrics["model"] = "vqc"
            metrics["evaluation_samples"] = len(Xq_test)
            metrics["training_samples"] = train_count
            metrics["features"] = names
            results["vqc"] = metrics
            STATE["models"]["vqc"] = vqc
            STATE["quantum"] = {
                "qubits": 4,
                "feature_map": "ZZFeatureMap",
                "ansatz": "RealAmplitudes",
                "optimizer": "COBYLA",
                "simulator": "Qiskit Aer Sampler",
                "training_samples": train_count,
                "test_samples": len(Xq_test),
                "max_iterations": payload.quantum_max_iterations,
                "features": names,
                "status": "completed",
            }

        STATE["results"] = results
        STATE["training_status"] = "completed"
        STATE["training_completed_at"] = time.time()
    except Exception as exc:
        STATE["training_status"] = "failed"
        STATE["training_error"] = str(exc)

@app.post("/api/models/train")
def start_training(payload: TrainRequest):
    if STATE["dataset"] is None:
        raise HTTPException(status_code=404, detail="No validated dataset is loaded")
    if STATE["training_status"] == "running":
        raise HTTPException(status_code=409, detail="Training is already running")
    thread = threading.Thread(target=run_training, args=(payload,), daemon=True)
    thread.start()
    return {"started": True, "status": "running"}

@app.get("/api/models/status")
def model_status():
    return {
        "status": STATE["training_status"],
        "error": STATE["training_error"],
        "started_at": STATE["training_started_at"],
        "completed_at": STATE["training_completed_at"],
        "available_models": list(STATE["results"].keys()),
    }

@app.get("/api/models/results")
def model_results():
    if not STATE["results"]:
        raise HTTPException(status_code=404, detail="No model evaluation results are available")
    return {"results": STATE["results"]}

@app.post("/api/predict")
def predict(payload: PredictionRequest):
    if payload.model not in STATE["models"]:
        raise HTTPException(status_code=404, detail="Selected model is not trained")
    df = STATE["dataset"]
    if df is None:
        raise HTTPException(status_code=404, detail="No dataset is loaded")
    required = [c for c in df.columns if c != "Class"]
    missing = [c for c in required if c not in payload.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {', '.join(missing[:10])}")
    try:
        raw_row = pd.DataFrame([{c: payload.features[c] for c in required}], columns=required)
        if STATE["scaler"] is None:
            raise HTTPException(status_code=409, detail="Preprocessing artifacts are not available")
        row = pd.DataFrame(
            STATE["scaler"].transform(raw_row),
            columns=required,
        )
        model = STATE["models"][payload.model]
        if payload.model == "vqc":
            names = STATE["quantum_feature_names"]
            pca = STATE["pca"]
            if names is None or pca is None:
                raise HTTPException(status_code=409, detail="Quantum preprocessing artifacts are not available")
            row = pd.DataFrame(pca.transform(row[names]), columns=[f"PCA{i}" for i in range(4)])
            prediction = model.predict(row)[0]
            score = float(model.predict_proba(row)[0, 1]) if hasattr(model, "predict_proba") else None
            return {"prediction": int(prediction), "score": score, "experimental": True}
        prediction = model.predict(row)[0]
        score = None
        if hasattr(model, "predict_proba"):
            score = float(model.predict_proba(row)[0, 1])
        elif hasattr(model, "decision_function"):
            score = float(model.decision_function(row)[0])
        return {"prediction": int(prediction), "score": score, "experimental": True}
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}") from exc

@app.get("/api/quantum/info")
def quantum_info():
    if not STATE["quantum"]:
        return {
            "qubits": 4,
            "feature_map": "ZZFeatureMap",
            "ansatz": "RealAmplitudes",
            "optimizer": "COBYLA",
            "simulator": "Qiskit Aer Sampler",
            "status": "not_trained",
        }
    return STATE["quantum"]

@app.get("/api/quantum/circuit")
def quantum_circuit():
    try:
        from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
        fm = ZZFeatureMap(4, reps=1)
        ansatz = RealAmplitudes(4, reps=2)
        circuit = fm.compose(ansatz)
        return {"depth": circuit.depth(), "parameters": circuit.num_parameters, "description": str(circuit)}
    except Exception as exc:
        return {"status": "unavailable", "detail": str(exc)}
