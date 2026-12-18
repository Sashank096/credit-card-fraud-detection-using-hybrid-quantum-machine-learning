from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = BASE_DIR / "artifacts"
DATASET_PATH = DATA_DIR / "creditcard.csv"
SAMPLE_DATASET_PATH = BACKEND_DIR / "sample_data" / "sample_creditcard_100.csv"
MAX_UPLOAD_MB = 200
SEED = 42
