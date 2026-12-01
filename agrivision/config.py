from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
MODEL_PATH = Path(os.getenv("MODEL_PATH", ARTIFACTS_DIR / "best_model.keras"))
CLASS_NAMES_PATH = Path(os.getenv("CLASS_NAMES_PATH", ARTIFACTS_DIR / "class_names.json"))
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", ARTIFACTS_DIR / "predictions.db"))
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "224"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.60"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
for directory in (ARTIFACTS_DIR, REPORTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
