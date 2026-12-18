from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = BASE_DIR / "artifacts"
DATASET_PATH = DATA_DIR / "creditcard.csv"
MAX_UPLOAD_MB = 200
SEED = 42
