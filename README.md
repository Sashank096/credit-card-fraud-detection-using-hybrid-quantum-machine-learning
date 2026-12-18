# Credit Card Fraud Detection Using Hybrid Quantum Machine  Learning

A local full-stack research application comparing Logistic Regression, Random Forest, Support Vector Machine, and a genuine four-qubit Variational Quantum Classifier on the European Credit Card Fraud Detection dataset.
https://credit-card-fraud-qml.vercel.app/https://credit-card-fraud-qml.vercel.app/
## Problem statement

The dataset contains highly imbalanced transaction classes. The application therefore emphasizes fraud recall, fraud precision, F1-score, PR-AUC, and confusion matrices instead of accuracy alone.

## Objectives

- Validate and explore the Kaggle European credit-card fraud dataset.
- Train class-aware classical baselines.
- Run a genuine Qiskit Aer VQC experiment with configurable subsets.
- Compare metrics produced by unseen test predictions.
- Provide an accessible fintech-style dashboard.
- Leave deployment and Git operations under human control.

## Architecture

```text
frontend/  Next.js, React, TypeScript, Tailwind CSS, Recharts
backend/   FastAPI, Pydantic, Pandas, Scikit-learn, Qiskit
research/  Methodology and architecture notes
data/      Dataset instructions and local CSV
artifacts/ Generated fitted preprocessing and model objects
```

## Dataset setup

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), place it in `data/`, or upload it through the Dataset page. Required columns are `Time`, `V1` through `V28`, `Amount`, and `Class`. The backend also includes a 100-row synthetic demo dataset that it loads automatically when no uploaded dataset is available; this is only for testing the workflow, not real-world model evaluation.

## Local installation: Windows PowerShell

```powershell
cd c:\Users\sathi\.copilot\chats\89329ca3-978a-419d-a4b6-e94baaabef46

cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open a second terminal:

```powershell
cd c:\Users\sathi\.copilot\chats\89329ca3-978a-419d-a4b6-e94baaabef46\frontend
npm install
$env:NEXT_PUBLIC_API_BASE_URL="http://localhost:8000"
npm run dev
```

Open `http://localhost:3000`.

## API

- `GET /api/health`
- `GET /api/dataset/status`
- `POST /api/dataset/upload`
- `GET /api/dataset/summary`
- `POST /api/models/train`
- `GET /api/models/status`
- `GET /api/models/results`
- `POST /api/predict`
- `GET /api/quantum/info`
- `GET /api/quantum/circuit`

Training runs in a background thread and must not be started through an execution-limited synchronous serverless request.

The backend API contract, upload behavior, artifact persistence, deployment constraints, and additional setup steps are documented in [backend/README.md](./backend/README.md).

## Classical models

- Logistic Regression: balanced class weights and scaling.
- Random Forest: 200 trees, balanced subsampling, random seed 42.
- SVM: RBF kernel, balanced class weights, probability estimates.

## Quantum model

The VQC uses four mutual-information-selected features, followed by training-fitted PCA, four qubits, `ZZFeatureMap`, `RealAmplitudes`, COBYLA, and the Qiskit Aer sampler. The initial controlled subset is configurable. Aer performs a local simulation; it is not quantum hardware.

Four features/qubits limit circuit width and keep a reproducible research prototype practical on a simulator.

## Evaluation

The held-out test set is stratified. Results include accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrices, and timing. Fraud is class `1`. PR-AUC and recall are emphasized for this imbalanced problem. No metrics are fabricated or rendered without model predictions.

## Tests

```powershell
cd backend
.venv\Scripts\Activate.ps1
pytest -q

cd ..\frontend
npm run lint
npm run build
```

## Vercel deployment

1. Deploy `frontend/` as a Next.js project.
2. Set `NEXT_PUBLIC_API_BASE_URL` to the public FastAPI origin.
3. Do not place secrets in this public variable.
4. Configure CORS with the frontend origin.
5. Deploy heavy quantum workloads to a separate Python service such as Render or a dedicated VM.
6. Upload your real dataset or provision it only on the backend service; never commit it. The bundled synthetic dataset is for workflow testing only.
7. Run `npm run build` before deployment.

Vercel Python support and package limits change. Qiskit and the VQC workload must be tested against the selected runtime. A Next.js frontend plus a separately hosted FastAPI backend is the recommended default.

The repository includes a Render Blueprint for a free single-worker FastAPI backend. Configure `NEXT_PUBLIC_API_BASE_URL` in Vercel to the deployed Render API URL. Render Free has an ephemeral filesystem and sleeps when idle, so uploaded datasets and trained artifacts are lost after a restart; the bundled synthetic demo dataset is used if no uploaded dataset is available. Upgrade the backend and attach a persistent disk if uploaded data and trained artifacts need to survive restarts. See [backend/README.md](./backend/README.md).

## Git policy

This project leaves every change uncommitted. The human project owner must review and create commits or push changes.

## Limitations

- The real Kaggle dataset is not bundled or assumed present; the synthetic demo is only for workflow testing.
- VQC speed and metric quality depend on the selected training subset.
- Simulation does not demonstrate an advantage over classical models.
- Uploaded data is held in memory/process storage and is not durable without external storage.
- The experimental prediction interface must not be used as a bank authorization or risk decision system.
