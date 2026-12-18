# FastAPI backend

The backend owns the validated dataset, model-training job, fitted preprocessing, evaluation results, and prediction API.

## Local setup

From PowerShell:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API health is available at `http://127.0.0.1:8000/api/health`; interactive API documentation is at `http://127.0.0.1:8000/docs`.

## Dataset rules

Upload a CSV with `Time`, `V1` through `V28`, `Amount`, and binary `Class` labels (`0` legitimate, `1` fraud). Feature columns may contain missing values; they are imputed using medians fitted on the training split only. Non-numeric feature values, infinite values, missing labels, and datasets without both classes are rejected.

Duplicate rows are reported in the dataset summary and retained. The API does not silently delete transactions.

Uploads are size-limited, streamed to a temporary file, parsed and validated before replacing the current dataset. Invalid uploads leave the previous dataset unchanged.

The backend includes a 100-row synthetic demo CSV (`sample_data/sample_creditcard_100.csv`). When no uploaded dataset is present, the API loads this sample automatically so training can be tried without uploading first. It contains 90 legitimate and 10 synthetic fraud rows; it is not real transaction data and should only be used to test the workflow. A valid uploaded or persisted `data/creditcard.csv` takes precedence.

## Training and metrics

`POST /api/models/train` accepts a model list, optional VQC selection, quantum subset size, optimizer iteration limit, and test-set fraction. The API returns `202 Accepted`; poll `GET /api/models/status` for the current model and completion state. Training uses a stratified split with seed 42. Every model's metrics are calculated on the same held-out test rows. A failed model is reported separately without hiding successful model results.

Classical estimators use class weighting. VQC feature selection, PCA, and angle scaling are fitted only on its training data. Its configured sample is drawn reproducibly from both classes instead of taking the first rows of a CSV. The VQC uses Qiskit Aer `SamplerV2`, a transpilation pass manager, a four-qubit `ZZFeatureMap`, `RealAmplitudes`, and COBYLA.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Process and training status |
| GET | `/api/dataset/status` | Dataset dimensions and class distribution |
| POST | `/api/dataset/upload` | Validate and store a CSV |
| GET | `/api/dataset/summary` | Preview and descriptive statistics |
| POST | `/api/models/train` | Start a background training job |
| GET | `/api/models/status` | Current job and available models |
| GET | `/api/models/results` | Actual held-out evaluation results |
| POST | `/api/predict` | Predict from all 30 named features |
| GET | `/api/quantum/info` | VQC configuration and run status |
| GET | `/api/quantum/circuit` | Four-qubit circuit structure |

Prediction input must contain all 30 feature values. `Class` is the target and is rejected as an input. An SVM decision score is labeled as a decision function, not a probability.

## Storage and deployment

`DATA_DIR`, `ARTIFACT_DIR`, and `DATASET_PATH` are defined in `app/config.py`. The default local layout stores the CSV in the project `data/` directory and generated preprocessors/models/results under `artifacts/`. These are ignored by Git.

The repository includes a Render Blueprint in `render.yaml`. It creates a free Docker web service and sets the Vercel origin for CORS. Create a Blueprint Instance from the GitHub repository to deploy it. Render's Free plan has 512 MB RAM, spins down after 15 minutes idle, and has ephemeral storage. Uploaded datasets and trained models/results are lost on service restarts, spins down, and redeploys; if no upload remains, the bundled synthetic demo dataset becomes active. The free instance is for demonstrating API integration, not reliable dataset/model persistence. Re-upload your own CSV and retrain after a restart if you need your own data.

For ongoing dataset and artifact persistence, upgrade to a paid service and attach a persistent disk mounted at `/srv/project/data` and `/srv/project/artifacts`. Render disks are charged separately. The Dockerfile runs one Uvicorn worker. Do not scale this in-process background-job design across multiple workers or serverless instances. Use a queue (for example Redis plus Celery/RQ) and shared object storage for multi-instance production. The VQC and full Kaggle dataset are not suitable for Vercel functions.

Set `CORS_ORIGINS` to a comma-separated list of explicit frontend origins, for example:

```text
CORS_ORIGINS=https://credit-card-fraud-qml.vercel.app
```

Never store API keys or secrets in `NEXT_PUBLIC_*` variables. This backend currently needs no external API keys.

## Tests

```powershell
python -m pytest -q
```

Tests use small deterministic datasets and verify the bundled demo fallback; they do not require the Kaggle dataset. A tiny VQC test performs actual Qiskit Aer circuit simulation and model fitting.
